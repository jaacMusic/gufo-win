// gufo-win adapter: the libosmos GQA-16 WMMA attention core (attn_core_mg16.h,
// MIT, ported for the Muse-Glimmer F32 KV rows) behind the runtime's KAttn
// contract. Prefill-sized chunks only; decode/verify keep the scalar kernels.
#include "attn_core_mg16.h"

#include "src/models/muse_glimmer/kernels.hpp"

namespace gufo::models::muse_glimmer {

std::uint64_t KAttnWmmaScratchBytes(std::uint32_t max_tokens, std::uint32_t heads,
                                    std::uint32_t max_keys, std::uint32_t window) {
  return attn_mg16::scratch_bytes(max_tokens, heads, max_keys, window);
}

bool KAttnWmma(const float* q, const float* k_base, const float* v_base,
               const float* gate, float* att, int swa, std::uint32_t ring_rows,
               std::uint32_t window, std::uint32_t pos_base, std::uint32_t n,
               std::uint32_t heads, std::uint32_t kv_heads,
               std::uint32_t head_dim, float scale, void* scratch,
               std::uint64_t scratch_bytes, hipStream_t stream) {
  // The core pins this geometry (G == 16, HD == 128, per-value gate).
  if (head_dim != 128 || kv_heads == 0 || heads % kv_heads != 0 ||
      heads / kv_heads != 16 || scratch == nullptr || n == 0)
    return false;
  AttnCoreDesc desc{};
  desc.heads = heads;
  desc.kv_heads = kv_heads;
  desc.dk = head_dim;
  desc.dv = head_dim;
  desc.k_rows = ATTN_ROWS_F32;
  desc.v_rows = ATTN_ROWS_F32;
  desc.window = swa != 0 ? window : 0;
  desc.scaling = scale;
  desc.term = ATTN_TERM_NONE;
  desc.d_rel = 0;
  desc.extent = 0;
  desc.sink = ATTN_SINK_NONE;
  desc.gate = ATTN_GATE_VALUE;
  desc.block = ATTN_BLOCK_TOKENS;
  desc.ratio = 0;
  desc.unit = 0;
  desc.slots = swa != 0 ? ring_rows : 0;
  desc.apart = false;
  desc.s_rows = ATTN_ROWS_F32;
  desc.max_sel = 0;
  desc.max_tokens = n;
  desc.max_keys = pos_base + n;
  desc.page_size = 0;
  desc.causal = false;
  desc.df16 = false;

  AttnKeys keys{};
  keys.k = k_base;
  keys.v = v_base;
  keys.key0 = 0;
  keys.n_keys = 0;
  keys.block_table = nullptr;

  AttnStep step{};
  step.q = q;
  step.n_tok = n;
  step.pos0 = pos_base;
  step.keys = keys;
  step.gate = gate;
  step.out = att;
  step.x16 = nullptr;
  step.overflow = nullptr;
  step.x16_row0 = 0;
  step.read = false;
  return attn_mg16::run_many(desc, &step, 1, static_cast<float*>(scratch),
                             scratch_bytes, stream);
}

}  // namespace gufo::models::muse_glimmer