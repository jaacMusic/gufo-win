#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <stdexcept>

#include "qfn_mmq.h"
#include "src/models/qwen38_flash_next/draft_vocab.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/dflash2_kernels.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/executor.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/models/qwen38_flash_next/mtp_sampling.hpp"

namespace gufo::models::qwen38_flash_next::rocm {
namespace {

constexpr std::uint32_t kBatchSessions = 8;
constexpr std::uint32_t kDecodeRows = Executor::kDecodeRows;

bool Fail(std::string* error, const std::string& message) {
  if (error != nullptr) {
    *error = message;
  }
  return false;
}

bool Check(hipError_t status, std::string* error) {
  return status == hipSuccess || Fail(error, std::string("batched forward: ") +
                                                 hipGetErrorString(status));
}

// A cancelled row stops touching its private state. Shared projections retain
// their row layout so cancellation cannot change a peer's arithmetic/order.
template<class Item>
bool AnyActive(std::span<const Item> items) {
  bool active = false;
  for (const auto& item : items)
    active |= item.session->CheckCancellation(nullptr);
  return active;
}

WeightType EmbeddingType(core::GgmlType type) {
  switch (type) {
    case core::GgmlType::kBF16:
      return WeightType::kBF16;
    case core::GgmlType::kF16:
      return WeightType::kF16;
    case core::GgmlType::kQ8_0:
      return WeightType::kQ8_0;
    case core::GgmlType::kF32:
      return WeightType::kF32;
    default:
      throw std::logic_error("unsupported Flash-Next embedding format");
  }
}

}  // namespace

Executor::Scratch Executor::RowScratch(const Scratch& b,
                                       std::uint32_t offset) const {
  const Config& c = config();
  const std::size_t r = offset;
  auto s = b;
  s.tokens += r;
  s.res += r * c.HcDim();
  s.xn += r * c.HcDim();
  s.xn_half += r * (c.HcDim() + XnHalfPad(c));
  s.lo += r * c.hc_low_rank;
  s.hc_gate += r * c.HcDim();
  s.mixed += r * c.hidden_size;
  s.inject += r * c.hc_count * HcInjectParts(c.hidden_size);
  s.block_out += r * c.hidden_size;
  s.qkv += r * c.SsmConvChannels();
  s.z += r * c.SsmValueDim();
  s.qkvz += r * (c.SsmConvChannels() + c.SsmValueDim());
  s.alpha_beta += r * 2 * c.ssm_num_v_heads;
  s.qn += r * c.SsmKeyDim();
  s.kn += r * c.SsmKeyDim();
  s.gdn_raw += r * c.SsmValueDim();
  s.gdn_out += r * c.SsmValueDim();
  s.qg += r * (2 * c.AttentionQDim() + 2 * c.AttentionKvDim());
  s.q += r * c.AttentionQDim();
  s.attn_gate += r * c.AttentionQDim();
  s.k += r * c.AttentionKvDim();
  s.v += r * c.AttentionKvDim();
  s.iq += r * c.indexer_heads * c.indexer_head_dim;
  s.ik += r * c.indexer_head_dim;
  s.mask += r * mask_words_;
  s.ctx += r * c.AttentionQDim();
  if (c.ple_layer >= 0) {
    s.ple_emb += r * c.PleEmbeddingDim();
    s.ple_key += r * c.HcDim();
    s.ple_value += r * c.hidden_size;
    s.ple_query += r * c.HcDim();
    s.ple_gated += r * c.HcDim();
    s.ple_norm += r * c.HcDim();
    s.ple_conv += r * c.HcDim();
  }
  s.router += r * (c.num_experts + 1);
  s.ids += r * c.num_experts_used;
  s.weights += r * c.num_experts_used;
  s.gate_e += r * c.num_experts_used * c.expert_ff;
  s.up_e += r * c.num_experts_used * c.expert_ff;
  s.down_e += r * c.num_experts_used * c.hidden_size;
  s.shexp_gate += r * c.shared_expert_ff;
  s.shexp_up += r * c.shared_expert_ff;
  s.shexp_out += r * c.hidden_size;
  s.shexp_half += r * c.shared_expert_ff;
  if (b.loop_anchor != nullptr) {
    s.loop_anchor += r * c.HcDim();
    s.loop_m_prev += r * c.HcDim();
    s.loop_cat += r * 2 * c.HcDim();
    s.loop_delta += r * c.HcDim();
    s.loop_y += r * 128;
    s.lora_y += r * LoopAdapter::kLoraRank;
    s.lora_delta += r * (2 * c.AttentionQDim());
    if (s.loop_taps != nullptr) {
      s.loop_taps += r * c.HcDim();
    }
  }
  if (has_mtp()) {
    s.mtp_h += r * c.HcDim();
    s.mtp_embd += r * c.hidden_size;
    // This allocation aliases qkvz, but has a different row stride.
    s.mtp_eproj += r * c.hidden_size;
    s.mtp_res += r * c.HcDim();
  }
  // Activation staging, attention partials and convolution staging have
  // one consumer at a time on stream_. They remain at the allocation base.
  return s;
}

void Executor::UseScratch(const Scratch& scratch) const {
  s_ = scratch;
  q8t_src_ = nullptr;
  half_src_ = nullptr;
  xn_half_ = false;
  moe_pending_ = false;
}

bool Executor::AllocateBatch(std::string* error) const {
  return batch_logits_ != nullptr ||
         Check(hipMalloc(&batch_logits_,
                         static_cast<std::size_t>(kBatchSessions) *
                             std::min(kDecodeRows, options_.max_logit_rows) *
                             config().vocab_size * sizeof(float)),
               error);
}

/// A mixer's F32 inject weights, which its combine can apply (see Combine).
static const float* MixerInject(const DeviceMixer& m) {
  return !m.inject.empty() && m.inject.type == core::GgmlType::kF32
             ? m.inject.f32()
             : nullptr;
}

bool Executor::HcMixBatch(const DeviceMixer& m, const float* res, bool normed,
                          float* mixed, float* inject, std::uint32_t rows,
                          std::string* error) const {
  // Decode rows run the single-row mixer, so a request sees the same bits
  // whether it decodes alone or beside peers. Wider rows keep the shared
  // route below.
  if (rows <= kDecodeRows) {
    return HcMix(m, res, normed, mixed, inject, rows, error);
  }
  const auto& c = config();
  xn_half_ = false;
  DropReadyQ8();  // the batched route rewrites xn and mixed unfused
  if (!normed)
    RmsNormRows(res, m.norm.f32(), s_.xn, rows, c.HcDim(), c.hc_count,
                c.rms_eps, stream_);
  if (!DenseBatch(m.down, s_.xn, s_.lo, rows, error))
    return false;
  SiluScale(s_.lo, 1.0F / static_cast<float>(c.hc_count),
            std::size_t{rows} * c.hc_low_rank, stream_);
  if (!DenseBatch(m.up, s_.lo, s_.hc_gate, rows, error))
    return false;
  const bool fused_inject = inject != nullptr && !m.inject.empty() &&
                            m.inject.type == core::GgmlType::kF32;
  q8t_src_ = nullptr;
  half_src_ = nullptr;
  // Every request contains at most eight decode rows. Keep its scalar
  // epilogue/reduction even when the concatenated batch exceeds eight.
  // Decode-sized projections can consume the epilogue's exact Q8_1 rows;
  // wider batches retain their existing tiled/padded quantization route.
  const bool q8 = rows <= kDecodeRows && c.hidden_size % 32 == 0 &&
                  qfn_mmq_q8_1_bytes(1, static_cast<int>(c.hidden_size)) ==
                      c.hidden_size / 32 * 36;
  HcMixEpilogue(s_.xn, s_.hc_gate, fused_inject ? m.inject.f32() : nullptr,
                mixed, inject, rows, c.hidden_size, c.hc_count, stream_,
                q8 ? s_.mixed_q8_1 : nullptr);
  if (q8)
    mixed_q8_ready_ = {mixed, s_.mixed_q8_1, rows, c.hidden_size};
  inject_parts_ = fused_inject ? HcInjectParts(c.hidden_size) : 1;
  if (inject != nullptr && !m.inject.empty() && !fused_inject) {
    if (!DenseBatch(m.inject, s_.xn, inject, rows, error))
      return false;
  }
  return true;
}

void Executor::CombineBatch(float* res, const float* gamma, std::uint32_t rows,
                            const float* inject_w,
                            const DeviceMixer* next) const {
  // Decode rows take the single-row combine, including its deferral into a
  // fused mixer launch: one kernel sequence for every request count.
  if (rows <= kDecodeRows) {
    Combine(res, gamma, rows, inject_w, next);
    return;
  }
  const auto& c = config();
  DropReadyQ8();
  HcCombine(res, s_.block_out, s_.inject, inject_parts_, gamma, s_.xn, rows,
            c.hidden_size, c.hc_count, c.rms_eps, stream_, true);
}

bool Executor::MtpForwardBatch(std::span<const MtpBatchItem> items,
                               std::string* error) const {
  DropReadyQ8();
  if (!UsePrimaryStream(error)) {
    return false;
  }
  const Config& c = config();
  if (!has_mtp() || items.empty() || items.size() > kBatchSessions) {
    return Fail(error, "invalid MTP body batch");
  }
  std::array<std::uint32_t, kBatchSessions> offsets{};
  std::array<std::uint32_t, kBatchSessions> final_rows{};
  std::uint32_t rows = 0;
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    const auto n = item.tokens.size();
    if (item.session == nullptr || item.session->owner_ != this ||
        !item.session->mtp_enabled_ || n == 0 || n > kDecodeRows ||
        (item.hidden_row < 0 && (n != 1 || item.kv_only)) ||
        (item.hidden_row >= 0 &&
         static_cast<std::uint32_t>(item.hidden_row) + n >
             options_.max_speculative) ||
        item.session->mtp_.position + n > item.session->max_context_) {
      return Fail(error, "invalid MTP body request");
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (items[j].session == item.session)
        return Fail(error, "MTP body requests must be independent");
    }
    for (const auto token : item.tokens) {
      if (token < 0 || static_cast<std::uint32_t>(token) >= c.vocab_size)
        return Fail(error, "MTP token out of range");
    }
    offsets[i] = rows;
    rows += n;
    final_rows[i] = rows - 1;
  }
  if (rows > options_.max_batch)
    return Fail(error, "MTP body batch exceeds executor capacity");
  if (!AnyActive(items))
    return true;
  if (items.size() == 1) {
    const auto& item = items.front();
    return MtpForward(*item.session, item.tokens, item.hidden_row,
                      {.kv_only = item.kv_only}, error);
  }
  if (!AllocateBatch(error) ||
      (batch_controls_ == nullptr &&
       !Check(hipHostMalloc(&batch_controls_,
                            kBatchSessions * sizeof(Session::Control)),
              error))) {
    return false;
  }
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    const auto& session = *item.session;
    batch_controls_[i] = {session.position_, session.blocks_,
                          session.mtp_.position, item.hidden_row,
                          session.mtp_.blocks};
    std::copy(item.tokens.begin(), item.tokens.end(),
              tokens_host_ + offsets[i]);
  }
  const Scratch base = s_;
  const auto& l = model_->mtp();
  const bool cache_only =
      !l.attn_qkv.empty() &&
      std::all_of(items.begin(), items.end(),
                  [](const MtpBatchItem& item) { return item.kv_only; });
  const auto body = [&]() {
    if (!AnyActive(items))
      return true;
    if (!Check(hipMemcpyAsync(base.tokens, tokens_host_,
                              rows * sizeof(std::int32_t),
                              hipMemcpyHostToDevice, stream_),
               error))
      return false;
    EmbedTokens(model_->token_embd().data,
                EmbeddingType(model_->token_embd().type), base.tokens,
                base.mtp_embd, rows, c.hidden_size, 1, stream_);
    RmsNormRows(base.mtp_embd, l.nextn_enorm.f32(), base.mtp_embd, rows,
                c.hidden_size, 1, c.rms_eps, stream_);
    for (std::size_t i = 0; i < items.size(); ++i) {
      auto& session = *items[i].session;
      const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
      UseScratch(RowScratch(base, offsets[i]));
      if (!Check(hipMemcpyAsync(session.control_, batch_controls_ + i,
                                sizeof(Session::Control), hipMemcpyHostToDevice,
                                stream_),
                 error))
        return false;
      MtpHidden(session.mtp_.target_hidden, session.mtp_.h,
                &session.control_->hidden_row, s_.mtp_h, n, c.HcDim(), stream_);
    }
    RmsNormRows(base.mtp_h, l.nextn_hnorm.f32(), base.mtp_h, rows, c.HcDim(), 1,
                c.rms_eps, stream_);
    // Project each body the way a lone session does: the grouped route tiles
    // and pads its Q8 rows, whose sums reassociate, and the draft residual
    // that restore replays would then part from the session's own bits.
    for (std::size_t i = 0; i < items.size(); ++i) {
      const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
      UseScratch(RowScratch(base, offsets[i]));
      if (!Dense(l.nextn_fc_embedding, s_.mtp_embd, s_.mtp_eproj, n, error) ||
          !Dense(l.nextn_fc_hidden, s_.mtp_h, s_.mtp_res, n * c.hc_count,
                 error))
        return false;
      MtpAddEmbedding(s_.mtp_eproj, s_.mtp_res, n, c.hidden_size, c.hc_count,
                      stream_);
    }
    UseScratch(base);
    if (!HcMixBatch(l.hc_attn, base.mtp_res, false, base.mixed,
                    cache_only ? nullptr : base.inject, rows, error))
      return false;
    if (cache_only) {
      // A copy or ordinary target step needs only predictor KV. Batch the
      // same invariant projections, then stop before queries, attention,
      // the output projection and FFN whose residual would be discarded.
      auto kv = l.attn_qkv;
      kv.data = static_cast<std::uint8_t*>(kv.data) +
                std::size_t{2} * c.AttentionQDim() * RowBytes(kv.type, kv.cols);
      kv.rows = 2 * c.AttentionKvDim();
      if (!DenseBatch(kv, base.mixed, base.qg, rows, error) ||
          !DenseBatch(l.indexer_k, base.mixed, base.ik, rows, error))
        return false;
      for (std::size_t i = 0; i < items.size(); ++i) {
        auto& session = *items[i].session;
        if (!session.CheckCancellation(nullptr))
          continue;
        ++session.mutation_epoch_;
        const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
        const auto capacity = session.index_capacity_;
        if (!PrepareAttention(
                base.qg + std::size_t{offsets[i]} * kv.rows,
                static_cast<std::uint32_t>(kv.rows), nullptr,
                l.attn_k_norm.f32(), nullptr, nullptr, session.mtp_.k_cache,
                session.mtp_.v_cache, n, 0, c.num_kv_heads, c.head_dim,
                c.rotary_dim, &session.control_->mtp_position, c.rope_theta,
                c.rms_eps, stream_, session.vision_input_.rope())) {
          return Fail(error, "batched MTP cache projection failed");
        }
        StoreRows(base.ik + std::size_t{offsets[i]} * c.indexer_head_dim,
                  session.mtp_.index_k, n, c.indexer_head_dim,
                  &session.control_->mtp_position, capacity, stream_);
        if (session.mtp_.position + n > c.indexer_top_k) {
          const auto pool = (session.mtp_.position + n) / c.compress_ratio -
                            session.mtp_.blocks;
          PoolIndexerBlocks(session.mtp_.index_k, l.indexer_k_norm.f32(),
                            session.mtp_.block_k, &session.control_->mtp_blocks,
                            &session.control_->mtp_position, n, pool,
                            c.compress_ratio, c.indexer_head_dim, c.rotary_dim,
                            c.rope_theta, c.rms_eps, capacity, stream_,
                            session.vision_input_.rope());
        }
      }
      return true;
    }
    if (!l.attn_qkv.empty()) {
      if (!DenseBatch(l.attn_qkv, base.mixed, base.qg, rows, error))
        return false;
    } else if (!DenseBatch(l.attn_q, base.mixed, base.qg, rows, error) ||
               !DenseBatch(l.attn_k, base.mixed, base.k, rows, error) ||
               !DenseBatch(l.attn_v, base.mixed, base.v, rows, error)) {
      return false;
    }
    for (std::size_t i = 0; i < items.size(); ++i) {
      auto& session = *items[i].session;
      const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
      auto view = RowScratch(base, offsets[i]);
      if (l.attn_qkv.empty())
        view.qg = base.qg + std::size_t{offsets[i]} * 2 * c.AttentionQDim();
      UseScratch(view);
      if (!session.CheckCancellation(nullptr)) {
        if (!Check(hipMemsetAsync(
                       s_.ctx, 0,
                       std::size_t{n} * c.AttentionQDim() * sizeof(float),
                       stream_),
                   error))
          return false;
        continue;
      }
      ++session.mutation_epoch_;
      Session::AttentionState attention;
      attention.rope = session.vision_input_.rope();
      attention.k_cache = session.mtp_.k_cache;
      attention.v_cache = session.mtp_.v_cache;
      attention.index_k = session.mtp_.index_k;
      attention.block_k = session.mtp_.block_k;
      const bool sparse = session.mtp_.position + n > c.indexer_top_k;
      const auto complete = (session.mtp_.position + n) / c.compress_ratio;
      const auto pool = sparse ? complete - session.mtp_.blocks : 0;
      if (!Attention(l, attention, s_.mixed, s_.block_out, n,
                     &session.control_->mtp_position,
                     &session.control_->mtp_blocks, session.mtp_.position, pool,
                     session.max_context_, sparse, error, false, true, false))
        return false;
    }
    // Attention retains every catch-up KV row. Only each final residual
    // contributes to the next proposal, so compact those rows into idle
    // trunk scratch before the output projection and FFN. A one-row tail
    // in the original eight-row projection has different scalar rounding.
    const bool compact_tail = rows > kDecodeRows && rows % kDecodeRows != 1;
    Scratch tail = base;
    if (compact_tail) {
      tail.mtp_res = base.res;
      tail.ctx = base.qg;
      // Inject rows move down within their own buffer (rows only move to
      // lower indices, so the in-order copies never overwrite a pending
      // source). base.mtp_h aliases s_.xn, which the FFN combine writes
      // while its blocks still read the inject partials.
      tail.inject = base.inject;
      for (std::size_t i = 0; i < items.size(); ++i) {
        const auto r = final_rows[i];
        const auto copy = [&](float* dst, const float* src, std::size_t width) {
          if (dst + i * width == src + r * width)
            return true;  // the row is already in place
          return Check(hipMemcpyAsync(dst + i * width, src + r * width,
                                      width * sizeof(float),
                                      hipMemcpyDeviceToDevice, stream_),
                       error);
        };
        if (!copy(tail.mtp_res, base.mtp_res, c.HcDim()) ||
            !copy(tail.ctx, base.ctx, c.AttentionQDim()) ||
            !copy(tail.inject, base.inject, c.hc_count * inject_parts_))
          return false;
      }
    }
    const auto tail_rows =
        compact_tail ? static_cast<std::uint32_t>(items.size()) : rows;
    UseScratch(tail);
    if (!DenseBatch(l.attn_out, tail.ctx, tail.block_out, tail_rows, error))
      return false;
    // The MTP head's combine keeps its injection unfolded, like a lone
    // session's: folding it here reassociates the residual, and that residual
    // is the draft carry the session's snapshot then stores.
    CombineBatch(tail.mtp_res, l.hc_ffn.norm.f32(), tail_rows, nullptr,
                 &l.hc_ffn);
    if (!HcMixBatch(l.hc_ffn, tail.mtp_res, true, tail.mixed, tail.inject,
                    tail_rows, error))
      return false;
    if (!AnyActive(items))
      return true;
    if (!MoeBatch(l, tail.mixed, tail.block_out, tail_rows, error))
      return false;
    CombineBatch(tail.mtp_res, nullptr, tail_rows);
    for (std::size_t i = 0; i < items.size(); ++i) {
      if (!items[i].session->CheckCancellation(nullptr) || items[i].kv_only)
        continue;
      if (!Check(
              hipMemcpyAsync(
                  items[i].session->mtp_.h,
                  tail.mtp_res + (compact_tail ? i : final_rows[i]) * c.HcDim(),
                  c.HcDim() * sizeof(float), hipMemcpyDeviceToDevice, stream_),
              error))
        return false;
    }
    return true;
  };
  bool ok = false;
  try {
    ok = body();
  } catch (...) {
    (void)hipStreamSynchronize(stream_);
    UseScratch(base);
    throw;
  }
  const auto status = hipStreamSynchronize(stream_);
  UseScratch(base);
  if (!ok || !Check(status, error))
    return false;
  for (const auto& item : items) {
    if (item.session->Cancelled())
      continue;
    item.session->mtp_.position += item.tokens.size();
    if (item.session->mtp_.position > c.indexer_top_k)
      item.session->mtp_.blocks =
          item.session->mtp_.position / c.compress_ratio;
  }
  return true;
}

bool Executor::MtpHeads(std::span<const MtpHeadItem> items,
                        std::string* error) const {
  if (!UsePrimaryStream(error)) {
    return false;
  }
  selected_logits_ = nullptr;
  if (!has_mtp() || items.empty() || items.size() > kBatchSessions ||
      items.size() > options_.max_batch) {
    return Fail(error, "invalid MTP head batch");
  }
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    if (item.session == nullptr || item.session->owner_ != this ||
        !item.session->mtp_enabled_ || item.session->mtp_.position == 0 ||
        item.output.trace != nullptr ||
        (item.output.token == nullptr && item.output.candidates == nullptr)) {
      return Fail(error, "invalid MTP head request");
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (items[j].session == item.session) {
        return Fail(error, "MTP head requests must be independent");
      }
    }
  }
  const auto& head = model_->mtp().nextn_head;
  if (!AnyActive(items))
    return true;
  if (items.size() == 1) {
    for (const auto& item : items) {
      if (!item.session->CheckCancellation(nullptr))
        continue;
      if (!MtpHead(head, item.session->mtp_.h, item.output.token != nullptr,
                   item.output.candidates != nullptr,
                   UseDraftSubset(*item.session, item.output.draft_subset)
                       ? item.session
                       : nullptr,
                   error) ||
          !Check(hipStreamSynchronize(stream_), error)) {
        return false;
      }
      if (item.output.token != nullptr) {
        *item.output.token = mtp_token_host_[0];
        if (item.output.confidence != nullptr)
          *item.output.confidence = std::bit_cast<float>(mtp_token_host_[1]);
      }
      if (item.output.candidates != nullptr)
        *item.output.candidates = *mtp_candidates_host_;
    }
    return true;
  }
  if (!AllocateBatch(error)) {
    return false;
  }
  if (batch_candidates_host_ == nullptr) {
    if (!Check(hipHostMalloc(&batch_candidates_host_,
                             kBatchSessions * sizeof(MtpCandidateLogits)),
               error))
      return false;
    for (std::uint32_t i = 0; i < kBatchSessions; ++i)
      std::construct_at(batch_candidates_host_ + i);
  }
  const auto n = static_cast<std::uint32_t>(items.size());
  // Each request keeps the head it chose. A request-table row scores through
  // its two-part head, whose logits are the prefix rows then its own table
  // rows, kSmall wide; any other row scores through the full head, or through
  // the 2-bit proxy screen when one is loaded. Slots only say where each
  // request's logits land: the tail packs the small-head rows, and a mixed
  // batch shares one full-vocab buffer.
  const auto& full_head = model_->output();
  const std::size_t vocab = full_head.rows;
  const std::size_t prefix = model_->draft_output().rows;
  const std::size_t kSmall = prefix + kMtpDraftExtraRows;
  std::array<std::uint32_t, kBatchSessions> slot{};
  std::uint32_t subset_rows = 0;
  for (std::uint32_t i = 0; i < n; ++i)
    subset_rows +=
        UseDraftSubset(*items[i].session, items[i].output.draft_subset);
  // The prefix projection lands in the buffer's tail, then moves to its rows.
  if (subset_rows != 0 &&
      subset_rows * (kSmall + prefix) + (n - subset_rows) * vocab >
          kBatchSessions * vocab)
    subset_rows = 0;
  const bool mixed = subset_rows != 0 && subset_rows != n;
  for (std::uint32_t i = 0, a = 0, b = subset_rows; i < n; ++i)
    slot[i] = subset_rows != 0 && UseDraftSubset(*items[i].session,
                                                 items[i].output.draft_subset)
                  ? a++
                  : b++;
  const auto rows_of = [&](std::uint32_t i) {
    return static_cast<std::uint32_t>(slot[i] < subset_rows ? kSmall : vocab);
  };
  const auto logits_of = [&](std::uint32_t i) {
    if (mixed)
      return batch_logits_ + slot[i] * vocab;
    return slot[i] < subset_rows ? batch_logits_ + slot[i] * kSmall
                                 : batch_logits_ + subset_rows * kSmall +
                                       (slot[i] - subset_rows) * vocab;
  };
  const Scratch base = s_;
  const auto body = [&]() {
    if (!AnyActive(items))
      return true;
    UseScratch(base);
    // Mirror the serial MtpHead order: each GEMV must run right after its own
    // mixer, while the shared Q8_1 epilogue rows that Quantize reuses
    // still hold that request's activation.
    for (std::uint32_t i = 0; i < n; ++i) {
      // The head reads s_.mixed, the shared scratch the mixer's Q8_1 epilogue
      // rows are cached against; write each request's row there, score it,
      // then move the logits to that request's slot.
      if (!HcMix(head, items[i].session->mtp_.h, false, s_.mixed, nullptr, 1,
                 error))
        return false;
      // Serial MtpHead scores each request through its own head shape: a
      // request table through its two-part head, anything else through the
      // proxy screen when present. A shared multi-row projection changes the
      // arithmetic, so the batch runs the same one-row calls per request.
      if (subset_rows != 0 && slot[i] < subset_rows) {
        if (!DraftLogits(*items[i].session, s_.mixed, logits_of(i), error))
          return false;
      } else if (draft_proxy_.empty()) {
        if (!Dense(full_head, s_.mixed, logits_of(i), 1, error))
          return false;
      } else if (!ScreenHead(full_head, s_.mixed,
                             static_cast<std::uint32_t>(vocab), error) ||
                 !Check(hipMemcpyAsync(logits_of(i), s_.logits,
                                       vocab * sizeof(float),
                                       hipMemcpyDeviceToDevice, stream_),
                        error)) {
        return false;
      }
    }
    if (!AnyActive(items))
      return true;
    for (std::uint32_t i = 0; i < n; ++i) {
      if (!items[i].session->CheckCancellation(nullptr))
        continue;
      const auto rows = rows_of(i);
      const std::int32_t* table =
          slot[i] < subset_rows ? items[i].session->mtp_.draft_ids : nullptr;
      const auto count = std::min<std::size_t>(rows, kMtpCandidates);
      if (items[i].output.candidates == nullptr) {
        // The token and its confidence (float bits) land in ids[0..1].
        Argmax(logits_of(i), s_.mtp_argmax, s_.mtp_token, 1, rows, stream_);
        ArgmaxConfidence(logits_of(i), s_.mtp_token, rows, stream_);
        if (table != nullptr)
          RemapDraftIds(reinterpret_cast<std::uint32_t*>(s_.mtp_token), 1,
                        static_cast<std::uint32_t>(prefix), table,
                        kMtpDraftExtraRows, stream_);
        if (!Check(hipMemcpyAsync(batch_candidates_host_[i].ids.data(),
                                  s_.mtp_token, 2 * sizeof(std::int32_t),
                                  hipMemcpyDeviceToHost, stream_),
                   error))
          return false;
        continue;
      }
      MtpTopCandidates(logits_of(i), s_.mtp_ids, s_.mtp_scratch_ids,
                       s_.mtp_scores, rows, stream_);
      if (table != nullptr)
        RemapDraftIds(s_.mtp_ids, static_cast<std::uint32_t>(count),
                      static_cast<std::uint32_t>(prefix), table,
                      kMtpDraftExtraRows, stream_);
      if (!Check(hipMemcpyAsync(batch_candidates_host_ + i, s_.mtp_ids,
                                offsetof(MtpCandidateLogits, logits) +
                                    count * sizeof(float),
                                hipMemcpyDeviceToHost, stream_),
                 error)) {
        return false;
      }
      batch_candidates_host_[i].size = count;
    }
    return true;
  };
  bool ok = false;
  try {
    ok = body();
  } catch (...) {
    (void)hipStreamSynchronize(stream_);
    UseScratch(base);
    throw;
  }
  const auto status = hipStreamSynchronize(stream_);
  UseScratch(base);
  if (!ok || !Check(status, error))
    return false;
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (items[i].session->Cancelled())
      continue;
    if (items[i].output.token != nullptr) {
      *items[i].output.token = batch_candidates_host_[i].ids[0];
      if (items[i].output.confidence != nullptr)
        std::memcpy(items[i].output.confidence,
                    batch_candidates_host_[i].ids.data() + 1, sizeof(float));
    }
    if (items[i].output.candidates != nullptr)
      *items[i].output.candidates = batch_candidates_host_[i];
  }
  return true;
}

bool Executor::QuantizeBatch(const float* x, std::uint32_t rows,
                             std::uint32_t cols, std::string* error) const {
  // Quantize once for all independent rows. The prefill staging allocation
  // is idle during batch decoding; borrow it without adding another buffer.
  const auto padded = (rows + kDecodeRows - 1) / kDecodeRows * kDecodeRows;
  const auto bytes = qfn_mmq_q8_1_bytes(padded, cols);
  if (bytes > Q8TiledBytes(options_.max_batch, model_->max_q8_cols()))
    return Fail(error, "batched projection exceeds activation scratch");
  void* quantized = s_.x_q8t;
  q8t_src_ = nullptr;
  if (padded != rows &&
      !Check(
          hipMemsetAsync(static_cast<std::uint8_t*>(quantized) +
                             qfn_mmq_q8_1_bytes(rows, cols),
                         0, qfn_mmq_q8_1_bytes(padded - rows, cols), stream_),
          error))
    return false;
  return qfn_mmq_quantize_q8_1(x, quantized, rows, cols, stream_) == 0 ||
         Fail(error, "batched activation quantization failed");
}

bool Executor::DenseBatch(const DeviceTensor& w, const float* x, float* out,
                          std::uint32_t rows, std::string* error) const {
  if (rows <= kDecodeRows)
    return Dense(w, x, out, rows, error);
  if (w.type != core::GgmlType::kQ8_0) {
    SmallGemm(w.data, EmbeddingType(w.type), x, out, rows, w.rows, w.cols,
              stream_);
    return true;
  }
  if (!QuantizeBatch(x, rows, w.cols, error))
    return false;
  // The <=8 decode route serves the Q4_1 decode copy (Dense -> Dense(Q8Input),
  // executor.cpp:1685-1697). Above eight rows the same weights must serve, or
  // the batch verifies against a different (lossy-requantized) projection than
  // the lone session. The q4_1 GEMV caps at eight tokens per launch
  // (mul_mat_vec_q4_1_dispatch, mmvq.hip.cpp:784), so a copy forces 8-row
  // chunks; without one the Q8_0 path is unchanged.
  const bool use_copy =
      w.decode_data != nullptr && w.decode_type == core::GgmlType::kQ4_1;
  const auto project = [&](std::uint32_t first, std::uint32_t count) {
    const auto* input = static_cast<const std::uint8_t*>(s_.x_q8t) +
                        qfn_mmq_q8_1_bytes(first, w.cols);
    const int status = use_copy
                           ? qfn_mmq_q4_1_dense_vec_preq(
                                 w.decode_data, nullptr, input,
                                 out + static_cast<std::size_t>(first) * w.rows,
                                 w.rows, count, w.cols, stream_)
                           : qfn_mmq_q8_0_dense_vec_preq(
                                 w.data, nullptr, input,
                                 out + static_cast<std::size_t>(first) * w.rows,
                                 w.rows, count, w.cols, stream_);
    return status == 0 || Fail(error, "batched Q8 projection failed");
  };
  if (w.rows == 320 && w.cols == 10240) {
    // A copy caps the span at eight rows (the q4_1 launch limit); the Q8_0
    // path keeps its exact-8 split plus remainder.
    const auto full = use_copy ? std::min(rows, kDecodeRows)
                               : rows / kDecodeRows * kDecodeRows;
    return project(0, full) && (full == rows || project(full, rows - full));
  }
  // Three matrix tiles help 33–48 rows; four tiles cost more than two
  // 32-row launches. Small outputs with long K sweeps stay at eight. A decode
  // copy forces eight-row chunks regardless (the q4_1 launch limit).
  const auto chunk = !use_copy && w.cols == 2560 && w.rows >= 8192
                         ? (rows > 32 && rows <= 48 ? 48U : 32U)
                         : kDecodeRows;
  for (std::uint32_t r = 0; r < rows; r += chunk) {
    if (!project(r, std::min(chunk, rows - r)))
      return false;
  }
  return true;
}

bool Executor::GatedDenseBatch(const DeviceTensor& up, const DeviceTensor& gate,
                               const float* x, float* out, std::uint32_t rows,
                               std::string* error) const {
  const Scratch base = s_;
  // Q4_1 decode copies take the per-chunk GatedDense route instead.
  const bool q8 =
      up.type == core::GgmlType::kQ8_0 && gate.type == core::GgmlType::kQ8_0 &&
      up.decode_data == nullptr && up.rows == gate.rows && up.cols == gate.cols;
  if (q8 && !QuantizeBatch(x, rows, up.cols, error))
    return false;
  for (std::uint32_t r = 0; r < rows; r += kDecodeRows) {
    const auto n = std::min(kDecodeRows, rows - r);
    if (q8) {
      const auto* input = static_cast<const std::uint8_t*>(base.x_q8t) +
                          qfn_mmq_q8_1_bytes(r, up.cols);
      if (qfn_mmq_q8_0_dense_vec_preq(up.data, gate.data, input,
                                      out + std::size_t{r} * up.rows, up.rows,
                                      n, up.cols, stream_) != 0)
        return Fail(error, "batched gated Q8 projection failed");
    } else {
      UseScratch(RowScratch(base, r));
      const bool ok =
          GatedDense(up, gate, x + std::size_t{r} * up.cols,
                     out + std::size_t{r} * up.rows, n, nullptr, error);
      UseScratch(base);
      if (!ok)
        return false;
    }
  }
  return true;
}

bool Executor::MoeBatch(const DeviceLayer& l, const float* x, float* out,
                        std::uint32_t rows, std::string* error) const {
  if (rows <= kDecodeRows)
    return Moe(l, x, out, rows, error);
  const auto& c = config();
  const Scratch base = s_;
  if (!DenseBatch(l.router, x, base.router, rows, error))
    return false;
  RouterTopK(base.router, c.num_experts + 1, base.ids, base.weights, rows,
             c.num_experts, c.num_experts_used, stream_);
  if (!GatedDenseBatch(l.shexp_up, l.shexp_gate, x, base.shexp_up, rows,
                       error) ||
      !DenseBatch(l.shexp_down, base.shexp_up, base.shexp_out, rows, error))
    return false;
  if (l.ffn_gate_exps.type == core::GgmlType::kQ4_K &&
      l.ffn_up_exps.type == core::GgmlType::kQ4_K) {
    // Share expert weights across request boundaries while retaining the
    // scalar Q8 activation quantization and dot-product reduction.
    if (qfn_mmq_moe_gated_vec(static_cast<int>(l.ffn_gate_exps.type),
                              l.ffn_gate_exps.data, l.ffn_up_exps.data, x,
                              base.ids, base.gate_e, c.expert_ff, c.hidden_size,
                              rows, c.num_experts, c.num_experts_used,
                              stream_) != 0 ||
        qfn_mmq_moe_vec(
            static_cast<int>(l.ffn_down_exps.type), l.ffn_down_exps.data,
            base.gate_e, base.ids, base.down_e, c.hidden_size, c.expert_ff,
            rows * c.num_experts_used, c.num_experts, 1, stream_) != 0)
      return Fail(error, "batched routed vector projection failed");
    MoeEpilogue(base.down_e, base.weights, base.shexp_out,
                base.router + c.num_experts, c.num_experts + 1, out, rows,
                c.num_experts_used, c.hidden_size, stream_);
    return true;
  }
  for (std::uint32_t r = 0; r < rows; r += kDecodeRows) {
    UseScratch(RowScratch(base, r));
    const bool ok = MoeExperts(l, x + std::size_t{r} * c.hidden_size,
                               out + std::size_t{r} * c.hidden_size,
                               std::min(kDecodeRows, rows - r), error);
    UseScratch(base);
    if (!ok)
      return false;
  }
  return true;
}

bool Executor::ForwardBatch(std::span<const BatchItem> items,
                            std::string* error) const {
  return ForwardBatchImpl(items, false, error);
}

bool Executor::ForwardBatchImpl(std::span<const BatchItem> items, bool wide,
                                std::string* error) const {
  // The looped core exists only in the single-session Forward path; a batched
  // pass would silently run the stock trunk instead.
  if (model_->loop() != nullptr) {
    return Fail(error, "batched decode does not support the loop adapter");
  }
  DropReadyQ8();
  if (!UsePrimaryStream(error)) {
    return false;
  }
  selected_logits_ = nullptr;
  wide_rows_ = 0;
  const Config& c = config();
  if (items.empty() || items.size() > kBatchSessions ||
      (wide && items.size() != 1)) {
    return Fail(error, "decode batch must contain 1..8 sessions");
  }
  std::array<std::uint32_t, kBatchSessions> offsets{};
  std::array<bool, kBatchSessions> sparse{};
  std::array<std::uint32_t, kBatchSessions> complete{};
  std::uint32_t rows = 0;
  std::uint32_t max_tokens = 0;
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    if (item.session == nullptr || item.session->owner_ != this ||
        item.tokens.empty() ||
        (wide ? item.tokens.size() > max_copy_rows() || !item.speculative ||
                    !item.session->mtp_enabled_
              : item.tokens.size() > kDecodeRows ||
                    item.tokens.size() > options_.max_logit_rows ||
                    (item.speculative &&
                     item.tokens.size() > options_.max_speculative)) ||
        item.session->position_ + item.tokens.size() >
            item.session->max_context_) {
      return Fail(error, "invalid session or chain in decode batch");
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (items[j].session == item.session) {
        return Fail(error, "decode batch contains a duplicate session");
      }
    }
    for (const auto token : item.tokens) {
      if (token < 0 || static_cast<std::uint32_t>(token) >= c.vocab_size) {
        return Fail(error, "token out of range");
      }
    }
    offsets[i] = rows;
    rows += static_cast<std::uint32_t>(item.tokens.size());
    max_tokens =
        std::max(max_tokens, static_cast<std::uint32_t>(item.tokens.size()));
    const auto end = item.session->position_ + item.tokens.size();
    sparse[i] = c.compress_ratio > 0 && end > c.indexer_top_k;
    complete[i] = c.compress_ratio > 0 ? end / c.compress_ratio : 0;
  }
  if (rows > options_.max_batch) {
    return Fail(error, "decode batch exceeds executor capacity");
  }
  if (!AnyActive(items))
    return true;
  for (const auto& item : items) {
    if (item.speculative &&
        !EnsureRollback(
            *item.session,
            static_cast<std::uint32_t>(
                std::min<std::size_t>(item.tokens.size(), kDecodeRows) - 1),
            error))
      return false;
  }
  // A wide chain's later segments roll back through executor-owned rows.
  const auto segment_count =
      wide ? (static_cast<std::uint32_t>(items[0].tokens.size()) + kDecodeRows -
              1) /
                 kDecodeRows
           : 1U;
  if (wide) {
    auto& session = *items[0].session;
    if (session.ngram_snapshots_.size() < items[0].tokens.size() - 1)
      session.ngram_snapshots_.resize(items[0].tokens.size() - 1);
    if (!EnsureWideSegments(segment_count - 1, error))
      return false;
  }
  // Segments of one item: the rows [offset, offset + count) start at
  // position `start` with `blocks` pooled indexer blocks, exactly as
  // consecutive verification passes of at most kDecodeRows would.
  struct Segment {
    std::uint32_t offset, count, start, blocks;
    bool sparse;
    std::uint32_t complete;
    const std::uint32_t* position;
    const std::uint32_t* first_block;
  };
  const auto segments_of = [&](std::size_t i) {
    std::vector<Segment> out;
    auto& session = *items[i].session;
    const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
    if (!wide) {
      out.push_back({offsets[i], n, session.position_, session.blocks_,
                     sparse[i], complete[i], &session.control_->position,
                     &session.control_->blocks});
      return out;
    }
    std::uint32_t blocks = session.blocks_;
    for (std::uint32_t first = 0, s = 0; first < n; first += kDecodeRows, ++s) {
      const auto count = std::min(kDecodeRows, n - first);
      const auto start = session.position_ + first;
      const auto end = start + count;
      const bool seg_sparse = c.compress_ratio > 0 && end > c.indexer_top_k;
      const auto seg_complete =
          c.compress_ratio > 0 ? end / c.compress_ratio : 0;
      auto* control = s == 0 ? session.control_ : wide_controls_ + s;
      out.push_back({offsets[i] + first, count, start, blocks, seg_sparse,
                     seg_complete, &control->position, &control->blocks});
      if (seg_sparse)
        blocks = seg_complete;
    }
    return out;
  };
  if (!AllocateBatch(error)) {
    return false;
  }
  if (batch_controls_ == nullptr &&
      !Check(hipHostMalloc(&batch_controls_,
                           kBatchSessions * sizeof(Session::Control)),
             error)) {
    return false;
  }
  const bool batch_gdn =
      items.size() > 1 && c.ssm_head_dim == 128 && c.ssm_conv_kernel == 4;
  if (batch_gdn) {
    const std::size_t bytes =
        std::size_t{c.num_layers} * kBatchSessions * sizeof(GdnBatchItem);
    if ((batch_gdn_host_ == nullptr &&
         !Check(hipHostMalloc(&batch_gdn_host_, bytes, hipHostMallocMapped),
                error)) ||
        (batch_gdn_ == nullptr &&
         !Check(hipHostGetDevicePointer(reinterpret_cast<void**>(&batch_gdn_),
                                        batch_gdn_host_, 0),
                error)))
      return false;
  }
  if (ple_pending_ && !WaitPle(error)) {
    return false;
  }
  FinishPrefetch();
  batch_rows_ = 0;
  ngram_owners_.clear();
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    auto& session = *item.session;
    ++session.mutation_epoch_;
    MaterializeGdn(session);
    session.spec_base_ = session.position_;
    session.spec_tokens_ = item.speculative ? item.tokens.size() : 0;
    batch_controls_[i] = {session.position_, session.blocks_,
                          session.mtp_.position, -1, session.mtp_.blocks};
    std::copy(item.tokens.begin(), item.tokens.end(),
              tokens_host_ + offsets[i]);
    if (c.ple_layer >= 0) {
      ngram_owners_.push_back(
          {item.tokens.size() * c.ple_heads, &session.ngram_counters_});
      for (std::size_t t = 0; t < item.tokens.size(); ++t) {
        HashNgramRows(
            c, session.ngram_, item.tokens.subspan(t, 1),
            std::span(host_rows_)
                .subspan((offsets[i] + t) * c.ple_heads, c.ple_heads));
        if (item.speculative && t + 1 < item.tokens.size()) {
          session.ngram_snapshots_[t] = session.ngram_;
        }
      }
    }
  }
  if (c.ple_layer >= 0) {
    if (ngram_ == nullptr ||
        !ngram_->StartRead(std::span(host_rows_).first(rows * c.ple_heads),
                           std::span(host_emb_, static_cast<std::size_t>(rows) *
                                                    c.PleEmbeddingDim()),
                           ngram_owners_)) {
      return Fail(error, "batched n-gram read could not start");
    }
    ple_pending_ = true;
  }

  const Scratch base = s_;
  // Every exit restores the ordinary single-session scratch view. Enqueued
  // work is drained before a caller can reuse its pinned staging buffers.
  const auto body = [&]() -> bool {
    if (!AnyActive(items))
      return true;
    for (std::size_t i = 0; i < items.size(); ++i) {
      if (!Check(hipMemcpyAsync(items[i].session->control_, batch_controls_ + i,
                                sizeof(Session::Control), hipMemcpyHostToDevice,
                                stream_),
                 error)) {
        return false;
      }
    }
    if (wide) {
      // Later segments read their own positions; their controls stage in
      // the batch slots a single-session pass leaves unused.
      const auto segs = segments_of(0);
      for (std::size_t s = 1; s < segs.size(); ++s) {
        batch_controls_[s] = batch_controls_[0];
        batch_controls_[s].position = segs[s].start;
        batch_controls_[s].blocks = segs[s].blocks;
        if (!Check(hipMemcpyAsync(wide_controls_ + s, batch_controls_ + s,
                                  sizeof(Session::Control),
                                  hipMemcpyHostToDevice, stream_),
                   error))
          return false;
      }
    }
    if (!Check(hipMemcpyAsync(base.tokens, tokens_host_,
                              rows * sizeof(std::int32_t),
                              hipMemcpyHostToDevice, stream_),
               error)) {
      return false;
    }
    EmbedTokens(model_->token_embd().data,
                EmbeddingType(model_->token_embd().type), base.tokens, base.res,
                rows, c.hidden_size, c.hc_count, stream_);
    for (std::size_t i = 0; i < items.size(); ++i) {
      items[i].session->vision_input_.Inject(
          base.res + std::size_t{offsets[i]} * c.HcDim(),
          items[i].session->position_, items[i].tokens.size(), c.hidden_size,
          c.hc_count, stream_);
    }
    const auto& layers = model_->layers();
    bool normed = false;
    for (std::uint32_t il = 0; il < c.num_layers; ++il) {
      if (!AnyActive(items))
        return true;
      const auto& l = layers[il];
      if (c.IsPleLayer(il) && !WaitPle(error)) {
        return false;
      }
      for (std::size_t i = 0; i < items.size(); ++i) {
        const auto& item = items[i];
        if (item.session->Cancelled() || !c.IsPleLayer(il))
          continue;
        auto& session = *item.session;
        const auto segs = segments_of(i);
        for (std::size_t s = 0; s < segs.size(); ++s) {
          UseScratch(RowScratch(base, segs[s].offset));
          bool ok = true;
          if (s == 0) {
            ok = Ple(l, session, segs[s].count, s_.res, item.speculative, error,
                     true);
          } else {
            // The segment starts from the history the previous one left;
            // keep it for a rollback to this segment's first row.
            auto& seg = wide_segments_[s - 1];
            if (!Check(hipMemcpyAsync(seg.ple_start, session.ple_history_,
                                      std::size_t{c.PleConvHistory()} *
                                          c.HcDim() * sizeof(float),
                                      hipMemcpyDeviceToDevice, stream_),
                       error))
              return false;
            std::swap(session.ple_snapshots_, seg.ple);
            ok = Ple(l, session, segs[s].count, s_.res, true, error, true);
            std::swap(session.ple_snapshots_, seg.ple);
          }
          if (!ok)
            return false;
        }
      }
      UseScratch(base);
      if (!HcMixBatch(l.hc_attn, base.res, normed, base.mixed, base.inject,
                      rows, error))
        return false;
      if (dflash2())
        CaptureDflash(il, base.res, base.mixed, rows, false);
      if (l.linear) {
        if ((!l.ssm_in.empty()
                 ? !DenseBatch(l.ssm_in, base.mixed, base.qkvz, rows, error)
                 : (!DenseBatch(l.ssm_qkv, base.mixed, base.qkv, rows, error) ||
                    !DenseBatch(l.ssm_gate, base.mixed, base.z, rows,
                                error))) ||
            !DenseBatch(l.ssm_alpha_beta, base.mixed, base.alpha_beta, rows,
                        error)) {
          return false;
        }
      } else if (!l.attn_qkv.empty()) {
        if (!DenseBatch(l.attn_qkv, base.mixed, base.qg, rows, error)) {
          return false;
        }
      } else {
        // Separate Q/gate has a shorter row stride than the stacked buffer.
        // This model normally stacks QKV; keep the separate shape explicit.
        if (!DenseBatch(l.attn_q, base.mixed, base.qg, rows, error) ||
            !DenseBatch(l.attn_k, base.mixed, base.k, rows, error) ||
            !DenseBatch(l.attn_v, base.mixed, base.v, rows, error)) {
          return false;
        }
      }
      std::uint32_t gdn_active = 0;
      for (std::size_t i = 0; i < items.size(); ++i) {
        const auto& item = items[i];
        auto& session = *item.session;
        const auto n = static_cast<std::uint32_t>(item.tokens.size());
        auto view = RowScratch(base, offsets[i]);
        if (!l.linear && l.attn_qkv.empty()) {
          view.qg = base.qg + static_cast<std::size_t>(offsets[i]) * 2 *
                                  c.AttentionQDim();
        }
        UseScratch(view);
        if (!session.CheckCancellation(nullptr)) {
          auto* output = l.linear ? s_.gdn_out : s_.ctx;
          const auto width = l.linear ? c.SsmValueDim() : c.AttentionQDim();
          if (!Check(hipMemsetAsync(output, 0,
                                    std::size_t{n} * width * sizeof(float),
                                    stream_),
                     error))
            return false;
          continue;
        }
        if (l.linear && wide) {
          const auto segs = segments_of(i);
          const std::size_t conv_bytes = std::size_t{c.ssm_conv_kernel - 1} *
                                         c.SsmConvChannels() * sizeof(float);
          const std::size_t state_bytes = std::size_t{c.ssm_num_v_heads} *
                                          c.ssm_head_dim * c.ssm_head_dim *
                                          sizeof(float);
          for (std::size_t s = 0; s < segs.size(); ++s) {
            UseScratch(RowScratch(base, segs[s].offset));
            auto state = session.linear_[il];
            if (s != 0) {
              // Keep the segment's starting state for a rollback that keeps
              // every row before it; its own rows snapshot the later ones.
              auto& seg = wide_segments_[s - 1];
              if (!Check(hipMemcpyAsync(seg.conv_start[il], state.conv_state,
                                        conv_bytes, hipMemcpyDeviceToDevice,
                                        stream_),
                         error) ||
                  !Check(hipMemcpyAsync(seg.state_start[il], state.state,
                                        state_bytes, hipMemcpyDeviceToDevice,
                                        stream_),
                         error))
                return false;
              state.conv_snapshots = seg.conv[il];
              state.state_snapshots = seg.state[il];
            }
            if (!LinearAttention(l, state, s_.mixed, s_.block_out,
                                 segs[s].count, true, error, true, false))
              return false;
          }
        } else if (l.linear) {
          if (batch_gdn) {
            const auto& state = session.linear_[il];
            batch_gdn_host_[il * kBatchSessions + i] = {
                l.ssm_in.empty() ? view.qkv : view.qkvz,
                l.ssm_in.empty() ? view.z : view.qkvz + c.SsmConvChannels(),
                view.alpha_beta, state.conv_state,
                // Short convolution saves history in registers, so each
                // request needs only its own token rows of staging.
                base.conv_scratch +
                    std::size_t{offsets[i]} * c.SsmConvChannels(),
                view.qn, view.kn, view.gdn_raw, state.state, view.gdn_out,
                item.speculative ? state.state_snapshots : RollbackRows{},
                item.speculative ? state.conv_snapshots : RollbackRows{}, n};
            gdn_active |= 1U << i;
          } else if (!LinearAttention(l, session.linear_[il], s_.mixed,
                                      s_.block_out, n, item.speculative, error,
                                      true, false)) {
            return false;
          }
        } else if (wide) {
          for (const auto& seg : segments_of(i)) {
            auto seg_view = RowScratch(base, seg.offset);
            if (l.attn_qkv.empty()) {
              seg_view.qg =
                  base.qg + std::size_t{seg.offset} * 2 * c.AttentionQDim();
            }
            UseScratch(seg_view);
            const auto pool = seg.sparse && seg.complete > seg.blocks
                                  ? seg.complete - seg.blocks
                                  : 0;
            if (!Attention(l, session.attention_[il], s_.mixed, s_.block_out,
                           seg.count, seg.position, seg.first_block, seg.start,
                           pool, session.max_context_, seg.sparse, error, false,
                           true, false)) {
              return false;
            }
          }
        } else {
          const auto pool = sparse[i] && complete[i] > session.blocks_
                                ? complete[i] - session.blocks_
                                : 0;
          if (!Attention(l, session.attention_[il], s_.mixed, s_.block_out, n,
                         &session.control_->position, &session.control_->blocks,
                         session.position_, pool, session.max_context_,
                         sparse[i], error, false, true, false)) {
            return false;
          }
        }
      }
      if (l.linear && batch_gdn && gdn_active != 0) {
        const auto offset = il * kBatchSessions;
        if (!GatedDeltaNetBatch(
                batch_gdn_ + offset, items.size(), max_tokens, gdn_active,
                l.ssm_in.empty() ? c.SsmConvChannels() : l.ssm_in.rows,
                l.ssm_in.empty() ? c.SsmValueDim() : l.ssm_in.rows,
                l.ssm_conv1d.f32(), l.ssm_a.f32(), l.ssm_dt.f32(),
                l.ssm_norm.f32(), c.ssm_num_k_heads, c.ssm_num_v_heads,
                c.rms_eps, stream_))
          return Fail(error, "batched GatedDeltaNet launch failed");
      }
      UseScratch(base);
      if (!DenseBatch(l.linear ? l.ssm_out : l.attn_out,
                      l.linear ? base.gdn_out : base.ctx, base.block_out, rows,
                      error)) {
        return false;
      }
      CombineBatch(base.res, l.hc_ffn.norm.f32(), rows, MixerInject(l.hc_ffn),
                   &l.hc_ffn);
      if (!HcMixBatch(l.hc_ffn, base.res, true, base.mixed, base.inject, rows,
                      error))
        return false;
      if (!MoeBatch(l, base.mixed, base.block_out, rows, error))
        return false;
      const float* next_norm =
          il + 1 < c.num_layers
              ? (c.IsPleLayer(il + 1) ? nullptr
                                      : layers[il + 1].hc_attn.norm.f32())
              : model_->hc_head().norm.f32();
      const DeviceMixer* next_mixer =
          next_norm != nullptr && il + 1 < c.num_layers
              ? &layers[il + 1].hc_attn
              : nullptr;
      UseScratch(base);
      CombineBatch(base.res, next_norm, rows,
                   next_mixer != nullptr ? MixerInject(*next_mixer) : nullptr,
                   next_mixer);
      normed = next_norm != nullptr;
    }
    for (std::size_t i = 0; i < items.size(); ++i) {
      const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
      UseScratch(RowScratch(base, offsets[i]));
      if (!items[i].session->Cancelled() && items[i].session->mtp_enabled_ &&
          !Check(hipMemcpyAsync(
                     items[i].session->mtp_.target_hidden, s_.res,
                     static_cast<std::size_t>(n) * c.HcDim() * sizeof(float),
                     hipMemcpyDeviceToDevice, stream_),
                 error)) {
        return false;
      }
    }
    UseScratch(base);
    return HcMixBatch(model_->hc_head(), base.res, false, base.mixed, nullptr,
                      rows, error) &&
           DenseBatch(model_->output(), base.mixed, batch_logits_, rows, error);
  };
  bool ok = false;
  try {
    ok = body();
  } catch (...) {
    (void)hipStreamSynchronize(stream_);
    UseScratch(base);
    throw;
  }
  const auto status = hipStreamSynchronize(stream_);
  UseScratch(base);
  if (!ok || !Check(status, error)) {
    return false;
  }
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (items[i].session->Cancelled())
      continue;
    items[i].session->position_ += items[i].tokens.size();
    if (sparse[i]) {
      items[i].session->blocks_ = complete[i];
    }
  }
  batch_rows_ = rows;
  wide_rows_ = wide ? rows : 0;
  return true;
}

bool Executor::SelectBatchLogits(std::uint32_t offset, std::uint32_t rows,
                                 float* logits, std::string* error) const {
  if (rows == 0 || rows > std::max(options_.max_logit_rows, wide_rows_) ||
      offset > batch_rows_ || rows > batch_rows_ - offset) {
    return Fail(error, "logit rows outside the completed decode batch");
  }
  const std::size_t vocab = config().vocab_size;
  const std::size_t count = rows * vocab;
  selected_logits_ = batch_logits_ + static_cast<std::size_t>(offset) * vocab;
  if (logits != nullptr) {
    if (!Check(hipMemcpyAsync(logits_host_, selected_logits_,
                              count * sizeof(float), hipMemcpyDeviceToHost,
                              stream_),
               error) ||
        !Check(hipStreamSynchronize(stream_), error)) {
      return false;
    }
    std::copy_n(logits_host_, count, logits);
  }
  return true;
}

}  // namespace gufo::models::qwen38_flash_next::rocm
