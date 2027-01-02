#include "src/models/qwen38_flash_next/ngram.hpp"

#include "src/models/qwen38_flash_next/ngram_remainder.hpp"

#if (defined(__clang__) || defined(__GNUC__)) && defined(__x86_64__)
#include <immintrin.h>
#endif

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstring>
#include <unordered_map>

#include "src/core/cpu_features.hpp"
#include "src/core/quant/ggml_dequant.hpp"

namespace gufo::models::qwen38_flash_next {
namespace {

constexpr std::size_t kPage = 4096;
// Next-chunk prefetch hides large gathers behind the current transformer
// pass. More readers increased CPU work without improving served prefill.
constexpr std::size_t kWorkers = 32;
// Plain-file microbenchmarks scale to ~209K random reads/s at 256 threads,
// but in-engine gathers are slower at 256 than at 128 (~57K vs ~105K rows/s
// measured on the served turn): the batched queue plus cache-manager faults
// convoy with more workers. Keep 128 until the gather model changes. Sharded
// per-reader queues and batched PrefetchVirtualMemory page-ins were measured
// on the served turn too: no change and a regression - the rate is a
// fault-service limit of the running pass, not a submission limit.
constexpr std::size_t kWindowsWorkers = 128;
constexpr std::size_t kReadBatch = 8;
constexpr std::size_t kBatchJobs = 1024;
constexpr std::size_t kCacheBytes = 8 * 1024 * 1024;

#if (defined(__clang__) || defined(__GNUC__)) && defined(__x86_64__)
// bf16 -> f32 is a 16-bit shift of the raw bits, so the widening needs no
// float conversions: zero-extend, shift, reinterpret each 16-lane group.
__attribute__((target("avx512f"))) void DecodeBf16Avx512(
    const std::uint8_t* src, float* dst, std::uint32_t dim) noexcept {
  std::uint32_t i = 0;
  for (; i + 16 <= dim; i += 16) {
    const __m512i bits = _mm512_cvtepu16_epi32(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 2 * i)));
    _mm512_storeu_ps(dst + i, _mm512_castsi512_ps(_mm512_slli_epi32(bits, 16)));
  }
  for (; i < dim; ++i) {
    std::uint16_t bits = 0;
    std::memcpy(&bits, src + 2 * i, 2);
    const std::uint32_t f = static_cast<std::uint32_t>(bits) << 16;
    std::memcpy(dst + i, &f, sizeof(float));
  }
}
#endif

}  // namespace

void HashNgramRows(const Config& c, NgramHistory& history,
                   std::span<const std::int32_t> tokens,
                   std::span<std::uint32_t> rows) {
  const std::uint32_t n = c.ple_ngram_size;
  const std::int64_t eos = c.ple_eos_token;
  std::array<std::uint64_t, Config::kMaxPleNgram> ctx{};
#if defined(__SIZEOF_INT128__)
  // Cache by divisor value, so mutation or address reuse of Config is safe.
  thread_local std::array<detail::HeadRemainder, Config::kMaxPleHeads>
      remainders;
  for (std::uint32_t h = 0; h < c.ple_heads; ++h)
    remainders[h].SetDivisor(c.ple_head_vocab[h]);
#endif
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    // The token's own EOS does not cut its context, only an older one does.
    ctx[0] = static_cast<std::uint64_t>(tokens[i]);
    bool cut = false;
    for (std::uint32_t s = 1; s < n; ++s) {
      const std::int32_t t = cut ? NgramHistory::kNone : history.prev[s - 1];
      cut = cut || t < 0 || t == eos;
      ctx[s] = static_cast<std::uint64_t>(cut ? eos : t);
    }
    std::uint32_t* out = rows.data() + i * c.ple_heads;
    // The mix for order k is order k-1's mix with one more term, so grow it
    // instead of re-summing every shorter order.
    std::uint64_t mixed = ctx[0] * c.ple_multipliers[0];
    for (std::uint32_t order = 2; order <= n; ++order) {
      mixed ^= ctx[order - 1] * c.ple_multipliers[order - 1];
      const std::uint32_t base = (order - 2) * c.ple_heads_per_ngram;
      for (std::uint32_t g = 0; g < c.ple_heads_per_ngram; ++g) {
        const std::uint32_t h = base + g;
#if defined(__SIZEOF_INT128__)
        out[h] = remainders[h](mixed) + c.ple_head_offsets[h];
#else
        out[h] = static_cast<std::uint32_t>(mixed % c.ple_head_vocab[h]) +
                 c.ple_head_offsets[h];
#endif
      }
    }
    for (std::size_t s = history.prev.size(); s-- > 1;) {
      history.prev[s] = history.prev[s - 1];
    }
    history.prev[0] = tokens[i];
  }
}

NgramTable::~NgramTable() {
  (void)WaitRead();
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
  }
  wake_.notify_all();
  for (auto& w : workers_) {
    w.join();
  }
  if (fd_ >= 0) {
    ::close(fd_);
  }
}

std::unique_ptr<NgramTable> NgramTable::Open(
    int file_descriptor, std::uint64_t file_offset, std::uint64_t rows,
    std::uint32_t row_dim, core::GgmlType type, std::string* error_msg) {
  std::unique_ptr<NgramTable> t(new NgramTable());
  // Unsloth swaps this table between BF16, Q8_0 and IQ4_NL (engram/ in the
  // UD repo); Q8_0 is also what UD-Q5_K_XL and UD-Q6_K_XL bundle. Other
  // converters emit Q4_0.
  const bool block32 = type == core::GgmlType::kIQ4_NL ||
                       type == core::GgmlType::kQ4_0 ||
                       type == core::GgmlType::kQ8_0;
  const std::size_t block = block32 ? 32 : 1;
  const std::size_t block_bytes =
      (type == core::GgmlType::kIQ4_NL || type == core::GgmlType::kQ4_0)
          ? 18
          : (block32 ? 34 : 2);
  if ((type != core::GgmlType::kIQ4_NL && type != core::GgmlType::kQ4_0 &&
       type != core::GgmlType::kQ8_0 && type != core::GgmlType::kBF16) ||
      row_dim == 0 || row_dim % block != 0) {
    if (error_msg != nullptr) {
      *error_msg = "unsupported n-gram table format";
    }
    return nullptr;
  }
  t->type_ = type;
  t->row_dim_ = row_dim;
  t->row_bytes_ = row_dim / block * block_bytes;
  t->cache_count_ = std::bit_floor(kCacheBytes / t->row_bytes_);
  t->cache_entries_ = std::make_unique<CacheEntry[]>(t->cache_count_);
  t->cache_rows_.resize(t->cache_count_ * t->row_bytes_);
  t->rows_ = rows;
  t->base_offset_ = file_offset;
  // Direct I/O bypasses the page cache; the mapping used for the rest of the
  // model must not be used here or every touched row would stay resident.
  const auto path = "/proc/self/fd/" + std::to_string(file_descriptor);
#ifdef _WIN32
  // NTFS serializes direct reads of a file that is also mapped (the rest of
  // the model is): 32 readers got ~5K rows/s. Cached overlapped reads keep
  // ~70K/s at 32 readers and ~128K/s at 128; the pages go to the standby
  // list, which Windows reclaims first, not to this process.
  t->fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_CONCURRENT_RANDOM);
  t->direct_ = false;
#else
  t->fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
  t->direct_ = t->fd_ >= 0;
#endif
  if (t->fd_ < 0) {
    t->fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  }
  if (t->fd_ < 0) {
    if (error_msg != nullptr) {
      *error_msg = std::string("cannot open bound n-gram table: ") +
                   std::strerror(errno);
    }
    return nullptr;
  }
#ifdef _WIN32
  // Readers block in the kernel, not on a core; the drive wants depth.
  const std::size_t workers = kWindowsWorkers;
#else
  const std::size_t workers = kWorkers;
#endif
  for (std::size_t i = 0; i < std::max<std::size_t>(1, workers); ++i) {
    t->workers_.emplace_back([raw = t.get()] { raw->Worker(); });
  }
  return t;
}

void NgramTable::DecodeRow(const std::uint8_t* src, float* dst) const {
  if (type_ == core::GgmlType::kIQ4_NL) {
    gufo::quant::DequantizeIQ4_NL(src, dst, row_dim_);
  } else if (type_ == core::GgmlType::kQ4_0) {
    gufo::quant::DequantizeQ4_0(src, dst, row_dim_);
  } else if (type_ == core::GgmlType::kQ8_0) {
    gufo::quant::DequantizeQ8_0(src, dst, row_dim_);
  } else {
#if (defined(__clang__) || defined(__GNUC__)) && defined(__x86_64__)
    static const bool has_avx512f = gufo::HasAvx512f();
    if (has_avx512f) {
      DecodeBf16Avx512(src, dst, row_dim_);
      return;
    }
#endif
    for (std::uint32_t i = 0; i < row_dim_; ++i) {
      std::uint16_t bits = 0;
      std::memcpy(&bits, src + 2 * i, 2);
      const std::uint32_t f = static_cast<std::uint32_t>(bits) << 16;
      std::memcpy(dst + i, &f, sizeof(float));
    }
  }
}

bool NgramTable::ReadCached(std::uint32_t row, float* dst) {
  if (cache_count_ == 0) {
    return false;
  }
  const std::size_t slot = (row * 2654435761U) & (cache_count_ - 1);
  CacheEntry& entry = cache_entries_[slot];
  if (entry.busy.test_and_set(std::memory_order_acquire)) {
    return false;
  }
  const bool hit = entry.valid && entry.row == row;
  if (hit) {
    DecodeRow(cache_rows_.data() + slot * row_bytes_, dst);
  }
  entry.busy.clear(std::memory_order_release);
  return hit;
}

bool NgramTable::ReadOne(std::uint32_t row, float* dst,
                         std::vector<std::uint8_t>& buf, NgramCounters* owner) {
  if (row >= rows_) {
    return false;
  }
  if (ReadCached(row, dst)) {
    if (owner != nullptr)
      owner->cache_hits_.fetch_add(1, std::memory_order_relaxed);
    return true;
  }
  const std::uint64_t offset = base_offset_ + row * row_bytes_;
  const std::uint64_t begin = direct_ ? offset & ~(kPage - 1) : offset;
  const std::uint64_t end =
      direct_ ? (offset + row_bytes_ + kPage - 1) & ~(kPage - 1)
              : offset + row_bytes_;
  const std::size_t length = end - begin;
  if (buf.size() < length + kPage) {
    buf.resize(length + kPage);
  }
  // O_DIRECT needs a page-aligned buffer; align inside the vector.
  auto* base =
      reinterpret_cast<std::uintptr_t>(buf.data()) % kPage == 0
          ? buf.data()
          : buf.data() +
                (kPage - reinterpret_cast<std::uintptr_t>(buf.data()) % kPage);
  // The aligned window may run past the end of the file: only the row's own
  // bytes have to arrive.
  const std::size_t needed = (offset - begin) + row_bytes_;
  const std::size_t slot =
      cache_count_ != 0 ? (row * 2654435761U) & (cache_count_ - 1) : 0;
  CacheEntry* entry = cache_count_ != 0 ? &cache_entries_[slot] : nullptr;
  std::uint8_t* cached =
      entry != nullptr ? cache_rows_.data() + slot * row_bytes_ : nullptr;
  std::size_t got = 0;
  while (got < needed) {
    const ssize_t n = ::pread(fd_, base + got, length - got, begin + got);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) {
        continue;
      }
      return false;
    }
    got += static_cast<std::size_t>(n);
  }
  if (owner != nullptr)
    owner->disk_reads_.fetch_add(1, std::memory_order_relaxed);
  // Cache only a complete row, still in its original quantized format.
  // A busy slot is skipped; readers never wait for another row's I/O.
  if (entry != nullptr &&
      !entry->busy.test_and_set(std::memory_order_acquire)) {
    std::memcpy(cached, base + (offset - begin), row_bytes_);
    entry->row = row;
    entry->valid = true;
    entry->busy.clear(std::memory_order_release);
  }
  DecodeRow(base + (offset - begin), dst);
  return true;
}

void NgramTable::Worker() {
  std::vector<std::uint8_t> buf;
  std::unique_lock<std::mutex> lock(mutex_);
  for (;;) {
    wake_.wait(lock,
               [&] { return stop_ || (active_ && next_job_ < jobs_.size()); });
    if (stop_) {
      return;
    }
    // Large gathers amortize the queue lock. Small gathers keep one read
    // per worker, so decode does not serialize its few rows into a batch.
    std::array<Job, kReadBatch> batch;
    const std::size_t count = std::min(
        jobs_.size() >= kBatchJobs ? kReadBatch : 1, jobs_.size() - next_job_);
    std::copy_n(jobs_.data() + next_job_, count, batch.data());
    next_job_ += count;
    lock.unlock();
    bool ok = true;
    for (std::size_t i = 0; i < count; ++i) {
      ok = ReadOne(batch[i].row, batch[i].dst, buf, batch[i].owner) && ok;
    }
    lock.lock();
    failed_ = failed_ || !ok;
    pending_ -= count;
    if (pending_ == 0) {
      done_.notify_all();
    }
  }
}

bool NgramTable::Read(std::span<const std::uint32_t> rows,
                      std::span<float> out) {
  return StartRead(rows, out) && WaitRead();
}

bool NgramTable::StartRead(std::span<const std::uint32_t> rows,
                           std::span<float> out,
                           std::span<const NgramGatherOwner> owners) {
  std::lock_guard<std::mutex> lock(mutex_);
  std::size_t owned = 0;
  for (const auto& owner : owners)
    owned += owner.rows;
  if (active_ || rows.size() > out.size() / row_dim_ ||
      rows.size() > std::numeric_limits<std::size_t>::max() / 4 ||
      (!owners.empty() && owned != rows.size()) ||
      std::any_of(rows.begin(), rows.end(),
                  [this](std::uint32_t row) { return row >= rows_; })) {
    return false;
  }
  for (const auto& owner : owners) {
    if (owner.counters != nullptr)
      owner.counters->rows_.fetch_add(owner.rows, std::memory_order_relaxed);
  }
  // A node-based map allocates on every gather. Those allocations can wait
  // behind background cache page registration before any GPU work is queued.
  // Keep a flat table at most half full and clear only this gather's size;
  // decode after a large prefill must not scan the whole retained capacity.
  constexpr auto empty = std::numeric_limits<std::size_t>::max();
  const auto capacity =
      std::bit_ceil(std::max<std::size_t>(2, rows.size() * 2));
  if (first_rows_.size() < capacity)
    first_rows_.resize(capacity);
  auto first = std::span(first_rows_).first(capacity);
  std::ranges::fill(first, empty);
  jobs_.clear();
  copies_.clear();
  jobs_.reserve(rows.size());
  copies_.reserve(rows.size());
  auto owner = owners.begin();
  std::size_t owner_end = owner != owners.end() ? owner->rows : rows.size();
  for (std::size_t i = 0; i < rows.size(); ++i) {
    while (i == owner_end) {
      ++owner;
      owner_end += owner->rows;
    }
    NgramCounters* const counters =
        owner != owners.end() ? owner->counters : nullptr;
    const auto hash = std::uint64_t{rows[i]} * 0x9e3779b97f4a7c15ULL;
    auto slot = static_cast<std::size_t>(hash ^ (hash >> 32)) & (capacity - 1);
    while (first[slot] != empty && rows[first[slot]] != rows[i])
      slot = (slot + 1) & (capacity - 1);
    if (first[slot] == empty) {
      first[slot] = i;
      jobs_.push_back({rows[i], out.data() + i * row_dim_, counters});
    } else {
      copies_.push_back(
          {out.data() + first[slot] * row_dim_, out.data() + i * row_dim_});
      if (counters != nullptr)
        counters->dedup_rows_.fetch_add(1, std::memory_order_relaxed);
    }
  }
  if (jobs_.size() >= kBatchJobs) {
    std::sort(jobs_.begin(), jobs_.end(),
              [](const Job& a, const Job& b) { return a.row < b.row; });
  } else {
    // Small cached gathers avoid waking the I/O pool for every decode
    // token. Large prefills still parallelize their row conversions.
    std::erase_if(jobs_, [this](const Job& job) {
      if (!ReadCached(job.row, job.dst))
        return false;
      if (job.owner != nullptr)
        job.owner->cache_hits_.fetch_add(1, std::memory_order_relaxed);
      return true;
    });
  }
  next_job_ = 0;
  pending_ = jobs_.size();
  failed_ = false;
  active_ = true;
  // A decode gather has a handful of reads: wake one reader per read, not
  // the whole pool. Readers keep taking jobs until the queue is empty.
  if (pending_ >= workers_.size()) {
    wake_.notify_all();
  } else {
    for (std::size_t i = 0; i < pending_; ++i)
      wake_.notify_one();
  }
  return true;
}

bool NgramTable::WaitRead() {
  std::unique_lock<std::mutex> lock(mutex_);
  if (!active_) {
    return false;
  }
  done_.wait(lock, [&] { return pending_ == 0; });
  if (!failed_) {
    for (const Copy& copy : copies_) {
      std::copy_n(copy.src, row_dim_, copy.dst);
    }
  }
  jobs_.clear();
  copies_.clear();
  active_ = false;
  return !failed_;
}

}  // namespace gufo::models::qwen38_flash_next
