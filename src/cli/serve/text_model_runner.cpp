#include "src/cli/serve/text_model_runner.hpp"

#include <unistd.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <future>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "src/cli/serve/continuation_disk_store.hpp"
#include "src/cli/serve/logging.hpp"
#include "src/core/ttft_probe.hpp"

namespace gufo::server {

/// An intermediate checkpoint must recover at least this much replay to be
/// worth the copy it costs during prefill.
constexpr std::size_t kMinGridTokens = 1024;

namespace {
std::atomic<std::uint64_t> snapshot_budget_gb{0};
/// Sampled once: capacity is asked for repeatedly while snapshots accumulate,
/// and a budget that shrank as the pool filled would evict itself into a loop.
std::atomic<std::size_t> automatic_budget_bytes{
    std::numeric_limits<std::size_t>::max()};
}  // namespace

/// The automatic budget grows the process until its footprint reaches 75% of
/// total RAM: with `available = total - used`, the pool may take
/// `available - 25% of total`, so current usage already counts against it;
/// operators can hard-set a different budget.
std::size_t SnapshotBudgetBytes(std::size_t available_bytes,
                                std::size_t total_bytes,
                                std::uint64_t requested_gb) {
  if (requested_gb == 0) {
    const std::size_t reserve = total_bytes / 4;
    return available_bytes > reserve ? available_bytes - reserve : 0;
  }
  constexpr std::uint64_t kBytesPerGiB = 1ULL << 30;
  const auto gigabytes = std::min<std::uint64_t>(
      requested_gb, std::numeric_limits<std::size_t>::max() / kBytesPerGiB);
  return std::min(available_bytes,
                  static_cast<std::size_t>(gigabytes * kBytesPerGiB));
}

/// What the process already holds, so the automatic cap bounds the whole
/// footprint and not just the one pool it sizes.
std::size_t CurrentResidentBytes() {
#ifdef _WIN32
  return static_cast<std::size_t>(gufo_resident_bytes());
#else
  std::ifstream status("/proc/self/status");
  for (std::string line; std::getline(status, line);) {
    if (line.starts_with("VmRSS:")) {
      std::istringstream fields(line.substr(6));
      std::uint64_t kib = 0;
      if (fields >> kib)
        return static_cast<std::size_t>(kib * 1024);
      break;
    }
  }
  return 0;
#endif
}

/// Ordinary host allocations use the host budget, not HIP's device capacity.
std::size_t HostSnapshotBudgetBytes() {
  const long pages = sysconf(_SC_AVPHYS_PAGES);
  const long page_size = sysconf(_SC_PAGESIZE);
  const long total_pages = sysconf(_SC_PHYS_PAGES);
  if (pages <= 0 || page_size <= 0 || total_pages <= 0)
    return 0;
  std::uint64_t available = std::uint64_t(pages) * page_size;
  std::uint64_t total = std::uint64_t(total_pages) * page_size;
  std::ifstream meminfo("/proc/meminfo");
  for (std::string line; std::getline(meminfo, line);) {
    if (line.starts_with("MemAvailable:")) {
      std::istringstream fields(line.substr(13));
      std::uint64_t kib = 0;
      if (fields >> kib)
        available = kib * 1024;
    } else if (line.starts_with("MemTotal:")) {
      std::istringstream fields(line.substr(9));
      std::uint64_t kib = 0;
      if (fields >> kib)
        total = kib * 1024;
      break;
    }
  }
  // A cgroup limit can be much smaller than the host's available memory.
  // Walk parents too: a child may say "max" beneath a limited ancestor.
  std::ifstream membership("/proc/self/cgroup");
  for (std::string line; std::getline(membership, line);) {
    if (!line.starts_with("0::/"))
      continue;
    const auto relative = std::filesystem::path(line.substr(4));
    if (std::ranges::any_of(relative,
                            [](const auto& part) { return part == ".."; }))
      continue;
    const std::filesystem::path root("/sys/fs/cgroup");
    for (auto path = root / relative;; path = path.parent_path()) {
      std::ifstream limit_file(path / "memory.max");
      std::ifstream used_file(path / "memory.current");
      std::uint64_t limit = 0, used = 0;
      if ((limit_file >> limit) && (used_file >> used)) {
        available = std::min(available, limit > used ? limit - used : 0);
        total = std::min(total, limit);
      }
      if (path == root)
        break;
    }
    break;
  }
  const auto available_size = static_cast<std::size_t>(std::min<std::uint64_t>(
      available, std::numeric_limits<std::size_t>::max()));
  const auto total_size = static_cast<std::size_t>(
      std::min<std::uint64_t>(total, std::numeric_limits<std::size_t>::max()));
  std::uint64_t requested_gb = snapshot_budget_gb;
  if (requested_gb == 0) {
    if (const char* text = std::getenv("GUFO_CACHE_RAM_GB")) {
      std::uint64_t gigabytes = 0;
      const std::string_view value(text);
      const auto parsed =
          std::from_chars(value.data(), value.data() + value.size(), gigabytes);
      if (parsed.ec == std::errc{} &&
          parsed.ptr == value.data() + value.size() && gigabytes != 0) {
        requested_gb = gigabytes;
      }
    }
  }
  // The automatic cap is a ceiling for the whole process, so a quarter of
  // total RAM on top of what the model already holds overruns it: at
  // load the weights alone can be several GiB. A hard-set budget is the pool
  // size the operator asked for, unchanged.
  if (requested_gb != 0)
    return SnapshotBudgetBytes(available_size, total_size, requested_gb);
  std::size_t cached = automatic_budget_bytes;
  if (cached == std::numeric_limits<std::size_t>::max()) {
    const auto cap = SnapshotBudgetBytes(available_size, total_size, 0);
    const auto resident = CurrentResidentBytes();
    cached = std::max<std::size_t>(1, cap > resident ? cap - resident : 0);
    automatic_budget_bytes = cached;
  }
  return cached;
}

std::uint64_t HostSnapshotBudgetGb() noexcept {
  return snapshot_budget_gb.load(std::memory_order_relaxed);
}

void SetHostSnapshotBudgetGb(std::uint64_t gigabytes) noexcept {
  snapshot_budget_gb.store(gigabytes, std::memory_order_relaxed);
}

namespace {

// Checkpoint records are snapshot payloads, not execution sessions; the
// retained-snapshot byte budget bounds them, so the count stays fixed.
constexpr std::size_t kSnapshotRecordCapacity = 128;

// Bounds the prefill stops a queued peer can request, on top of the boundary
// the prompt itself asks for and the learned divergence points.
constexpr std::size_t kMaxSharedBoundaries = 8;

struct ValidatedRunner {
  std::shared_ptr<TextModelRunner> runner;
  TextRunnerDescriptor descriptor;
  TextRunnerResourceClaim resources;
  std::vector<TextExecutionPlan> plans;
};

std::optional<std::size_t> PerStateReservationBytes(
    const TextRunnerResourceClaim& resources) {
  if (!resources.per_request_state_bytes.has_value() ||
      !resources.temporary_scratch_bytes.has_value()) {
    return std::nullopt;
  }
  if (*resources.per_request_state_bytes >
      std::numeric_limits<std::size_t>::max() -
          *resources.temporary_scratch_bytes) {
    throw std::invalid_argument("text runner resource claim overflows");
  }
  return *resources.per_request_state_bytes +
         *resources.temporary_scratch_bytes;
}

ValidatedRunner ValidateRunner(std::shared_ptr<TextModelRunner> runner,
                               std::size_t state_count) {
  if (runner == nullptr) {
    throw std::invalid_argument("text model runner must not be null");
  }
  if (state_count == 0) {
    throw std::invalid_argument("text runner state count must be at least one");
  }

  auto descriptor = runner->Descriptor();
  if (descriptor.model_id.empty()) {
    throw std::invalid_argument("text runner model ID must not be empty");
  }
  if (descriptor.state_abi.empty()) {
    throw std::invalid_argument("text runner state ABI must not be empty");
  }
  if (descriptor.max_context == 0) {
    throw std::invalid_argument(
        "text runner maximum context must be at least one token");
  }
  if (descriptor.capabilities.fork && !descriptor.capabilities.snapshot) {
    throw std::invalid_argument(
        "text runner fork capability requires snapshot support");
  }
  if (descriptor.persistence.has_value()) {
    if (!descriptor.capabilities.snapshot || !descriptor.capabilities.fork) {
      throw std::invalid_argument(
          "text runner persistence requires snapshot and fork support");
    }
    if (descriptor.persistence->compatibility_identity.empty()) {
      throw std::invalid_argument(
          "text runner persistence identity must not be empty");
    }
    if (descriptor.persistence->payload_version == 0) {
      throw std::invalid_argument(
          "text runner persistence payload version must be nonzero");
    }
  }

  auto resources = runner->ResourceClaim();
  const auto per_state_reservation = PerStateReservationBytes(resources);
  if (resources.state_capacity_bytes.has_value() &&
      per_state_reservation.has_value()) {
    const std::size_t per_request = *per_state_reservation;
    const std::size_t capacity = *resources.state_capacity_bytes;
    if (per_request != 0 && state_count > capacity / per_request) {
      std::ostringstream message;
      message << "text runner request-state claim exceeds state capacity: "
              << state_count << " sessions x " << per_request
              << " B/session need " << (state_count * per_request)
              << " B but only " << capacity
              << " B is free after weights; reduce --parallel or --context";
      throw std::invalid_argument(message.str());
    }
  }

  auto plans = runner->SupportedPlans();
  if (plans.empty()) {
    throw std::invalid_argument(
        "text runner must expose at least one execution plan");
  }
  bool supports_serial_single = false;
  for (std::size_t index = 0; index < plans.size(); ++index) {
    const auto& plan = plans[index];
    if (plan.physical_width == 0) {
      throw std::invalid_argument(
          "text runner execution plan width must be at least one");
    }
    if ((plan.kind == TextExecutionPlanKind::kSerial &&
         plan.physical_width != 1) ||
        (plan.kind == TextExecutionPlanKind::kBatched &&
         plan.physical_width < 2)) {
      throw std::invalid_argument(
          "text runner execution plan kind and width are inconsistent");
    }
    for (std::size_t previous = 0; previous < index; ++previous) {
      if (plans[previous] == plan) {
        throw std::invalid_argument(
            "text runner execution plans must be unique");
      }
    }
    supports_serial_single = supports_serial_single ||
                             (plan.kind == TextExecutionPlanKind::kSerial &&
                              plan.physical_width == 1);
  }
  if (!supports_serial_single) {
    throw std::invalid_argument(
        "text runner must support the serial single-request plan");
  }

  return {
      .runner = std::move(runner),
      .descriptor = std::move(descriptor),
      .resources = resources,
      .plans = std::move(plans),
  };
}

void ReconcileStateBytes(const TextRunnerResourceClaim& resources,
                         const TextRunnerState& state) {
  const auto measured = state.MeasuredResources();
  if (measured.per_request_state_bytes.has_value() &&
      resources.per_request_state_bytes.has_value() &&
      *measured.per_request_state_bytes > *resources.per_request_state_bytes) {
    throw std::runtime_error(
        "text runner measured state exceeds its resource claim");
  }
  if (measured.temporary_scratch_bytes.has_value() &&
      resources.temporary_scratch_bytes.has_value() &&
      *measured.temporary_scratch_bytes > *resources.temporary_scratch_bytes) {
    throw std::runtime_error(
        "text runner measured scratch exceeds its resource claim");
  }
}

std::string_view SnapshotEventActionName(SnapshotEventAction action) noexcept {
  switch (action) {
    case SnapshotEventAction::kRemoved:
      return "removed";
    case SnapshotEventAction::kSkipped:
      return "skipped";
  }
  return "unknown";
}

std::string_view SnapshotEventReasonName(SnapshotEventReason reason) noexcept {
  switch (reason) {
    case SnapshotEventReason::kByteCapacity:
      return "byte_capacity";
    case SnapshotEventReason::kEntryCapacity:
      return "entry_capacity";
    case SnapshotEventReason::kExactReplacement:
      return "exact_replacement";
    case SnapshotEventReason::kCaptureFailure:
      return "capture_failure";
    case SnapshotEventReason::kReservationMismatch:
      return "reservation_mismatch";
  }
  return "unknown";
}

void EmitSnapshotEvent(const SnapshotEvent& event) noexcept {
  // Replacing or evicting a retained prefix is routine; request summaries
  // already report whether reuse succeeded. Failed captures need attention.
  if (event.action == SnapshotEventAction::kRemoved)
    return;
  try {
    std::ostringstream line;
    line << "event=snapshot action=" << SnapshotEventActionName(event.action)
         << " reason=" << SnapshotEventReasonName(event.reason)
         << " bytes=" << event.snapshot_bytes << " tokens=" << event.token_count
         << " retained_bytes=" << event.retained_snapshot_bytes
         << " reserved_bytes=" << event.reserved_snapshot_bytes
         << " capacity_bytes=" << event.capacity_bytes;
    Logger::Warn("cache", line.str());
  } catch (...) {
    // Cache logging must not affect request execution.
  }
}

std::string_view DiskEventActionName(
    ContinuationDiskEventAction action) noexcept {
  switch (action) {
    case ContinuationDiskEventAction::kStored:
      return "stored";
    case ContinuationDiskEventAction::kRestored:
      return "restored";
    case ContinuationDiskEventAction::kMiss:
      return "miss";
    case ContinuationDiskEventAction::kRemoved:
      return "removed";
    case ContinuationDiskEventAction::kSkipped:
      return "skipped";
  }
  return "unknown";
}

std::string_view DiskEventReasonName(
    ContinuationDiskEventReason reason) noexcept {
  switch (reason) {
    case ContinuationDiskEventReason::kSaved:
      return "saved";
    case ContinuationDiskEventReason::kHit:
      return "hit";
    case ContinuationDiskEventReason::kNotFound:
      return "not_found";
    case ContinuationDiskEventReason::kUnsupported:
      return "unsupported";
    case ContinuationDiskEventReason::kByteCapacity:
      return "byte_capacity";
    case ContinuationDiskEventReason::kStagingCapacity:
      return "staging_capacity";
    case ContinuationDiskEventReason::kLru:
      return "lru";
    case ContinuationDiskEventReason::kMinStep:
      return "min_step";
    case ContinuationDiskEventReason::kExactReplacement:
      return "exact_replacement";
    case ContinuationDiskEventReason::kCorrupt:
      return "corrupt";
    case ContinuationDiskEventReason::kChecksumMismatch:
      return "checksum_mismatch";
    case ContinuationDiskEventReason::kUnsafeFile:
      return "unsafe_file";
    case ContinuationDiskEventReason::kIoFailure:
      return "io_failure";
    case ContinuationDiskEventReason::kSerializationFailure:
      return "serialization_failure";
    case ContinuationDiskEventReason::kRestoreFailure:
      return "restore_failure";
    case ContinuationDiskEventReason::kBusy:
      return "busy";
  }
  return "unknown";
}

void EmitDiskEvent(const ContinuationDiskEvent& event) noexcept {
  switch (event.reason) {
    case ContinuationDiskEventReason::kHit:
    case ContinuationDiskEventReason::kNotFound:
    case ContinuationDiskEventReason::kLru:
    case ContinuationDiskEventReason::kExactReplacement:
    case ContinuationDiskEventReason::kBusy:
      return;
    case ContinuationDiskEventReason::kByteCapacity:
      if (event.action == ContinuationDiskEventAction::kRemoved)
        return;
      break;
    default:
      break;
  }
  try {
    std::ostringstream line;
    line << "event=disk_cache action=" << DiskEventActionName(event.action)
         << " reason=" << DiskEventReasonName(event.reason)
         << " file_bytes=" << event.file_bytes
         << " payload_bytes=" << event.payload_bytes
         << " tokens=" << event.token_count
         << " retained_bytes=" << event.retained_bytes
         << " capacity_bytes=" << event.capacity_bytes
         << " staging_capacity_bytes=" << event.staging_capacity_bytes
         << " staging_used_bytes=" << event.staging_used_bytes;
    if (event.reason == ContinuationDiskEventReason::kSaved) {
      line << " write_ms=" << event.elapsed_ms;
      Logger::Info("cache", line.str());
    } else if (event.reason == ContinuationDiskEventReason::kLru ||
               event.reason == ContinuationDiskEventReason::kMinStep) {
      // Staying inside a configured budget or skipping a checkpoint that
      // barely advances is expected operation, but it has to be visible:
      // otherwise a run that evicts every other conversation looks identical
      // to one that never cached anything.
      Logger::Info("cache", line.str());
    } else {
      Logger::Warn("cache", line.str());
    }
  } catch (...) {
    // Cache logging must not affect request execution.
  }
}

ContinuationCache::SnapshotSupport MakeSnapshotSupport(
    ValidatedRunner* validated) {
  if (validated == nullptr || !validated->descriptor.capabilities.snapshot ||
      !validated->descriptor.capabilities.fork) {
    return {};
  }
  return {
      .restore =
          [validated](ContinuationState& state,
                      const ContinuationSnapshot& snapshot) {
            auto* text_snapshot =
                dynamic_cast<const TextRunnerSnapshot*>(&snapshot);
            if (text_snapshot == nullptr) {
              throw std::invalid_argument(
                  "continuation snapshot is not a text runner snapshot");
            }
            auto& text_state = dynamic_cast<TextRunnerState&>(state);
            validated->runner->RestoreOrFork(text_state, *text_snapshot);
            ReconcileStateBytes(validated->resources, text_state);
          },
      .capacity_bytes =
          [validated] {
            const auto resources = validated->runner->ResourceClaim();
            return resources.retained_snapshot_capacity_bytes.value_or(0);
          },
      .on_event = EmitSnapshotEvent,
  };
}

}  // namespace

void TextModelRunner::AdvanceBatch(
    std::span<const TextRunnerAdvance> advances) const {
  for (const auto& advance : advances) {
    try {
      Advance(advance.state.get(), advance.token);
    } catch (...) {
      if (!advance.failure)
        throw;
      *advance.failure = std::current_exception();
    }
  }
}

TextDecodeStep TextModelRunner::DecodeStep(
    TextRunnerState& state, std::size_t max_tokens,
    sampling::SamplerState& sampler) const {
  if (max_tokens == 0) {
    throw std::invalid_argument(
        "text runner decode step budget must be at least one token");
  }
  auto selection = SelectNext(state, sampler);
  if (selection.stop) {
    return {
        .selections = {},
        .draft_tokens = 0,
        .draft_accepted_tokens = 0,
        .stop = true,
    };
  }
  const TextRunnerToken token = selection.token;
  Advance(state, token);
  return {
      .selections = {std::move(selection)},
  };
}

std::vector<TextDecodeStep> TextModelRunner::DecodeBatch(
    std::span<const TextRunnerDecode> decodes) const {
  std::vector<TextDecodeStep> steps;
  steps.reserve(decodes.size());
  for (const auto& decode : decodes) {
    try {
      steps.push_back(DecodeStep(decode.state.get(), decode.max_tokens,
                                 decode.sampler.get()));
    } catch (...) {
      TextDecodeStep failed;
      failed.failure = std::current_exception();
      steps.push_back(std::move(failed));
    }
  }
  return steps;
}

std::unique_ptr<TextRunnerSnapshot> TextModelRunner::Snapshot(
    const TextRunnerState&) const {
  throw std::logic_error("text runner does not support snapshots");
}

std::unique_ptr<TextRunnerSnapshot> TextModelRunner::SnapshotSplit(
    const TextRunnerState& state, std::promise<void>* release) const {
  auto snapshot = Snapshot(state);
  if (release != nullptr) {
    try {
      release->set_value();
    } catch (const std::future_error&) {
    }
  }
  return snapshot;
}

std::size_t TextModelRunner::SnapshotPayloadBytes(
    const TextRunnerState&) const {
  throw std::logic_error("text runner does not support snapshot sizing");
}

void TextModelRunner::RestoreOrFork(TextRunnerState&,
                                    const TextRunnerSnapshot&) const {
  throw std::logic_error("text runner does not support snapshot restore/fork");
}

std::size_t TextModelRunner::PersistentSnapshotPayloadBytes(
    const TextRunnerSnapshot&) const {
  throw std::logic_error("text runner does not support persistent snapshots");
}

std::size_t TextModelRunner::SerializePersistentSnapshot(
    const TextRunnerSnapshot&, std::span<std::uint8_t>) const {
  throw std::logic_error("text runner does not support persistent snapshots");
}

void TextModelRunner::RestorePersistentSnapshot(
    TextRunnerState&, std::span<const std::uint8_t>) const {
  throw std::logic_error("text runner does not support persistent snapshots");
}

struct TextRunnerPool::Impl {
  Impl(std::shared_ptr<TextModelRunner> model_runner, std::size_t state_count,
       std::optional<TextRunnerDiskCacheOptions> disk_cache_options)
      : validated(ValidateRunner(std::move(model_runner), state_count)),
        cache(
            state_count,
            [this] {
              auto state = validated.runner->CreateState();
              if (state == nullptr) {
                throw std::runtime_error(
                    "text runner state factory returned null");
              }
              ReconcileStateBytes(validated.resources, *state);
              return state;
            },
            MakeSnapshotSupport(&validated), kSnapshotRecordCapacity) {
    if (disk_cache_options.has_value()) {
      if (!validated.descriptor.persistence.has_value()) {
        throw std::invalid_argument(
            "text runner does not support persistent snapshots");
      }
      disk_store = std::make_shared<ContinuationDiskStore>(
          ContinuationDiskStoreOptions{
              .directory = std::move(disk_cache_options->directory),
              .capacity_bytes = disk_cache_options->capacity_bytes,
              .staging_capacity_bytes =
                  disk_cache_options->staging_capacity_bytes,
              .min_checkpoint_step_tokens =
                  disk_cache_options->min_checkpoint_step_tokens,
          },
          EmitDiskEvent);
      Logger::Info("cache",
                   "event=disk_cache_configured capacity_bytes=" +
                       std::to_string(disk_store->capacity_bytes()) +
                       " staging_capacity_bytes=" +
                       std::to_string(disk_store->staging_capacity_bytes()));
      shared_prefix_min_tokens = disk_cache_options->shared_prefix_min_tokens;
      shared_prefix_max_boundaries =
          disk_cache_options->shared_prefix_max_boundaries;
    }
  }

  ValidatedRunner validated;
  ContinuationCache cache;
  // Publish a live checkpoint before another admission can fall back to the
  // older prompt snapshot. Decode/prefill work never holds this mutex.
  std::timed_mutex admission_mutex;
  std::shared_ptr<ContinuationDiskStore> disk_store;
  // Learn up to four divergence points per pass; each captured checkpoint can
  // serve every later conversation that shares that prefix.
  std::size_t shared_prefix_min_tokens{128};
  std::size_t shared_prefix_max_boundaries{4};
};

void TextModelRunner::StreamPersistentSnapshot(
    const TextRunnerSnapshot& snapshot, const SnapshotSink& sink) const {
  std::vector<std::uint8_t> payload(PersistentSnapshotPayloadBytes(snapshot));
  if (SerializePersistentSnapshot(snapshot, payload) != payload.size()) {
    throw std::runtime_error("persistent snapshot byte count mismatch");
  }
  sink(payload);
}

/// A shared-prefix boundary closer than this to the resume point or the prompt
/// end cannot repay the extra prefill pass it forces: every pass sweeps all
/// experts (about 130 ms) whatever its width.
constexpr std::size_t kMinBoundaryStep = 128;

struct TextRunnerPool::Request::Impl {
  Impl(std::shared_ptr<TextModelRunner> model_runner,
       std::shared_ptr<ContinuationDiskStore> persistent_store,
       ContinuationCache::Lease state_lease,
       std::vector<TextRunnerToken> prompt_tokens,
       std::vector<std::size_t> shared_prefix_boundaries,
       const sampling::SamplingConfig& sampling_config,
       std::shared_ptr<const TextPromptContext> prompt_context,
       std::size_t cache_prefix_tokens, std::size_t snapshot_capacity_bytes,
       std::size_t shared_prefix_reuse_tokens)
      : runner(std::move(model_runner)),
        disk_store(std::move(persistent_store)),
        lease(std::move(state_lease)),
        prompt(std::move(prompt_tokens)),
        boundaries(std::move(shared_prefix_boundaries)),
        prefill_offset(lease.cached_tokens()),
        decode_ready(prefill_offset == prompt.size()),
        sampler(sampling_config, prompt),
        context(std::move(prompt_context)),
        retain_fallback(cache_prefix_tokens != 0),
        snapshot_capacity(snapshot_capacity_bytes),
        shared_prefix_reuse(shared_prefix_reuse_tokens) {
    // Checkpoint at the stable boundary of this prompt even on a warm hit:
    // the previous frontier is already retained, and the new boundary is the
    // prefix the next turn can reuse.
    auto count = cache_prefix_tokens == 0 ? prompt.size() : cache_prefix_tokens;
    if (lease.restored_from_disk() && prefill_offset == prompt.size())
      count = prompt.size();
    // A stable boundary one short pass from the live frontier checkpoints
    // almost nothing here, yet splits the suffix into passes that each pay
    // the full expert sweep and serializes the capture into TTFT. The next
    // turn falls back to the full-prompt snapshot published after first token.
    if (count < prefill_offset + kMinBoundaryStep)
      count = prompt.size();
    snapshot_tokens.reserve(prompt.size());
    snapshot_tokens.assign(prompt.begin(), prompt.begin() + count);
    // A live continuation can already be beyond the desired snapshot point.
    // Keep its existing immutable checkpoint; never snapshot mismatched state.
    prompt_snapshot_attempted = prefill_offset > count;
    // A boundary one short pass away splits the suffix into passes that each
    // pay the full expert sweep, and checkpoints almost nothing.
    std::erase_if(boundaries, [&](std::size_t at) {
      return at < prefill_offset + kMinBoundaryStep ||
             at + kMinBoundaryStep > prompt.size();
    });
    auto& state = dynamic_cast<TextRunnerState&>(lease.state());
    if (lease.cache_hit()) {
      runner->PreparePrefixReuse(
          state,
          std::span<const TextRunnerToken>(prompt).first(prefill_offset));
    }
    ngram_baseline = runner->NgramRows(state);
    std::promise<void> ready;
    ready.set_value();
    release_future_ = ready.get_future();
  }

  ~Impl() {
    // The worker borrows this lease's state; join before any field is
    // destroyed.
    if (snapshot_future.valid())
      snapshot_future.wait();
  }

  void CapturePromptSnapshot(bool wait = true) noexcept {
    if (!prompt_snapshot_attempted)
      StartPromptSnapshot(wait);
    if (snapshot_future.valid()) {
      if (!wait && snapshot_future.wait_for(std::chrono::seconds(0)) !=
                       std::future_status::ready)
        return;
      FinishPromptSnapshot();
    }
    if (prompt_snapshot_attempted && prefill_offset == snapshot_tokens.size() &&
        snapshot_tokens.size() < prompt.size()) {
      // Keep both the branching fallback and the complete prompt. The latter
      // is captured after first-token publication, as for ordinary requests.
      // Admission may refuse it without discarding the fallback.
      if (prompt_snapshot && retain_snapshot) {
        try {
          snapshot_metrics.snapshot_bytes += lease.PublishSnapshot(
              snapshot_tokens, std::move(prompt_snapshot));
        } catch (...) {
          lease.SkipSnapshot(SnapshotEventReason::kCaptureFailure,
                             snapshot_bytes, snapshot_tokens.size());
        }
      }
      prompt_snapshot.reset();
      retain_snapshot = false;
      fallback_position = snapshot_tokens.size();
      snapshot_tokens = prompt;
      prompt_snapshot_attempted = false;
    }
  }

  void StartPromptSnapshot(bool wait) noexcept {
    if (prompt_snapshot_attempted || prefill_offset != snapshot_tokens.size()) {
      return;
    }
    prompt_snapshot_attempted = true;

    TextRunnerCapabilities capabilities;
    try {
      capabilities = runner->Descriptor().capabilities;
    } catch (...) {
      return;
    }
    if (!capabilities.prefix_reuse || !capabilities.snapshot ||
        !capabilities.fork) {
      return;
    }
    if (lease.cache_hit() && !lease.restored_from_disk() &&
        lease.cached_tokens() == snapshot_tokens.size() &&
        lease.HasSnapshotFor(snapshot_tokens)) {
      return;
    }

    const TextRunnerState* state = nullptr;
    try {
      state = &dynamic_cast<const TextRunnerState&>(lease.state());
    } catch (...) {
      return;
    }
    snapshot_bytes = 0;
    try {
      if (runner->CheckpointPosition(*state) != snapshot_tokens.size()) {
        lease.SkipSnapshot(SnapshotEventReason::kCaptureFailure, 0,
                           snapshot_tokens.size());
        return;
      }
      snapshot_bytes = runner->SnapshotPayloadBytes(*state);
    } catch (...) {
      lease.SkipSnapshot(SnapshotEventReason::kCaptureFailure, 0,
                         snapshot_tokens.size());
      return;
    }

    retain_snapshot = false;
    try {
      retain_snapshot = lease.TryReserveSnapshot(
          snapshot_bytes, snapshot_tokens.size(), retain_fallback);
    } catch (...) {
      return;
    }
    if (!retain_snapshot) {
      try {
        if (!disk_store)
          return;
        // Copying device state only for disk is costly on the request path.
        // Skip it when the disk store would discard the checkpoint anyway.
        if (disk_store->WithinCheckpointStep(
                *runner, snapshot_tokens,
                InputIdentity(snapshot_tokens.size())))
          return;
        disk_capture = disk_store->ReserveCapture(
            *runner, snapshot_tokens.size(), snapshot_bytes,
            InputIdentity(snapshot_tokens.size()));
        if (!disk_capture)
          return;
      } catch (...) {
        return;
      }
    }

    snapshot_start = std::chrono::steady_clock::now();
    try {
      // A warm prefill must await its fallback before mutating recurrent
      // state. Run that copy on this worker instead of starting a thread
      // only to join it. Post-token captures remain asynchronous.
      mutable_release_ = std::promise<void>();
      release_future_ = mutable_release_.get_future();
      snapshot_capture_active = true;
      snapshot_future = std::async(
          wait ? std::launch::deferred : std::launch::async,
          [this, owner = runner, state] {
            const double t0 = ttft_probe::NowMs();
            ttft_probe::Log("capture-run-begin", t0, 0);
            std::unique_ptr<TextRunnerSnapshot> snap;
            try {
              snap = owner->SnapshotSplit(*state, &mutable_release_);
            } catch (...) {
              try {
                mutable_release_.set_value();
              } catch (const std::future_error&) {
              }
              throw;
            }
            ttft_probe::Log("capture-run-end", t0, 0, ttft_probe::NowMs() - t0);
            return snap;
          });
    } catch (...) {
      snapshot_capture_active = false;
      try {
        mutable_release_.set_value();
      } catch (const std::future_error&) {
      }
      disk_capture.reset();
      if (retain_snapshot)
        lease.SkipSnapshot(SnapshotEventReason::kCaptureFailure, snapshot_bytes,
                           snapshot_tokens.size());
    }
  }

  /// Waits only for the capture's mutable regions: the request may continue
  /// while the append-only caches finish copying on the capture worker.
  void ReleasePromptSnapshot() noexcept {
    if (!snapshot_capture_active)
      return;
    const double t_release = ttft_probe::NowMs();
    try {
      if (release_future_.valid())
        release_future_.wait();
    } catch (...) {
    }
    ttft_probe::Log("prefill-release", t_release, 0,
                    ttft_probe::NowMs() - t_release);
  }

  void FinishPromptSnapshot() noexcept {
    if (!snapshot_capture_active)
      return;
    snapshot_capture_active = false;
    const double t_join = ttft_probe::NowMs();
    try {
      prompt_snapshot = snapshot_future.get();
    } catch (...) {
      prompt_snapshot.reset();
    }
    ttft_probe::Log("capture-join", t_join, 0, ttft_probe::NowMs() - t_join);
    snapshot_metrics.snapshot_ms +=
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - snapshot_start)
            .count();
    if (prompt_snapshot == nullptr) {
      disk_capture.reset();
      if (retain_snapshot) {
        lease.SkipSnapshot(SnapshotEventReason::kCaptureFailure, snapshot_bytes,
                           snapshot_tokens.size());
      }
      return;
    }

    if (retain_snapshot && prompt_snapshot->PayloadBytes() != snapshot_bytes) {
      lease.SkipSnapshot(SnapshotEventReason::kReservationMismatch,
                         prompt_snapshot->PayloadBytes(),
                         snapshot_tokens.size());
      retain_snapshot = false;
    }
    // Charge disk-only snapshots immediately. Holding them until commit would
    // let concurrent requests each pass the same queue-capacity preflight.
    const bool already_persisted =
        lease.restored_from_disk() &&
        lease.cached_tokens() == snapshot_tokens.size();
    if (disk_store && !already_persisted) {
      const auto started = std::chrono::steady_clock::now();
      try {
        const auto identity = InputIdentity(snapshot_tokens.size());
        snapshot_metrics.disk_queued_bytes += disk_store->SaveAsync(
            runner, snapshot_tokens, prompt_snapshot,
            {identity.begin(), identity.end()}, std::move(disk_capture));
      } catch (...) {
        // Earlier checkpoints may already be queued.
      }
      snapshot_metrics.disk_enqueue_ms +=
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - started)
              .count();
    }
    disk_capture.reset();
    if (!retain_snapshot)
      prompt_snapshot.reset();
  }

  /// Captures the continuation at a shared-prefix boundary reached by prefill.
  ///
  /// The boundary was learned from retained states that agree with this prompt
  /// up to `position`, so the next conversation sharing that prefix restores it
  /// instead of prefilling it again. The snapshot is retained in RAM, and an
  /// optional disk tier persists it without blocking other requests.
  /// A queued peer shares this request's prefix: stop the prefill at that
  /// position and retain a checkpoint the peer can restore.
  void RequestSharedBoundary(std::size_t position) noexcept {
    try {
      if (decode_ready || position <= prefill_offset ||
          position >= prompt.size()) {
        return;
      }
      if (boundaries.size() >= kMaxSharedBoundaries) {
        return;
      }
      const auto at =
          std::lower_bound(boundaries.begin(), boundaries.end(), position);
      if (at != boundaries.end() && *at == position) {
        return;
      }
      boundaries.insert(at, position);
    } catch (...) {
      // Best effort: a missing boundary only costs the peer a re-prefill.
    }
  }

  void CaptureSharedPrefix(std::size_t position) noexcept {
    if (position == 0 || position >= prompt.size()) {
      return;
    }
    // This request's own stable-boundary snapshot already retains a prefix
    // within `shared_prefix_reuse` tokens of the divergence point: a peer
    // restores it and prefills the short remainder, so skip the second copy
    // of nearly the same prefix (see the warm-turn anatomy in BENCHMARKS.md).
    if (position >= snapshot_tokens.size() &&
        position - snapshot_tokens.size() <= shared_prefix_reuse &&
        (retain_snapshot || lease.HasSnapshotFor(snapshot_tokens))) {
      return;
    }
    const auto start = std::chrono::steady_clock::now();
    bool failed = false;
    try {
      const auto capabilities = runner->Descriptor().capabilities;
      if (!capabilities.prefix_reuse || !capabilities.snapshot ||
          !capabilities.fork) {
        return;
      }
      const auto& state = dynamic_cast<const TextRunnerState&>(lease.state());
      if (runner->CheckpointPosition(state) != position) {
        return;
      }
      const auto prefix =
          std::span<const TextRunnerToken>(prompt).first(position);
      const auto identity = InputIdentity(position);
      const auto bytes = runner->SnapshotPayloadBytes(state);
      // Another request may have stored this prefix meanwhile.
      const bool save_disk =
          disk_store != nullptr &&
          !disk_store->Touch(*runner, prefix, identity) &&
          disk_store->CanSave(*runner, position, bytes, identity);
      const bool save_ram = lease.TryReserveSnapshot(bytes, position);
      if (!save_disk && !save_ram) {
        return;
      }
      std::shared_ptr<const TextRunnerSnapshot> snapshot =
          runner->Snapshot(state);
      if (snapshot == nullptr) {
        if (save_ram) {
          lease.SkipSnapshot(SnapshotEventReason::kCaptureFailure, bytes,
                             position);
        }
        return;
      }
      bool captured = false;
      if (save_ram) {
        const auto retained =
            lease.PublishSnapshot({prefix.begin(), prefix.end()}, snapshot);
        if (retained != 0) {
          ++snapshot_metrics.shared_prefix_snapshots;
          snapshot_metrics.shared_prefix_bytes += retained;
          captured = true;
        }
      }
      if (save_disk) {
        const auto saved = disk_store->SaveAsync(
            runner, {prefix.begin(), prefix.end()}, std::move(snapshot),
            {identity.begin(), identity.end()}, {}, /*shared_prefix=*/true);
        if (saved != 0) {
          ++snapshot_metrics.shared_prefix_snapshots;
          snapshot_metrics.shared_prefix_bytes += saved;
          captured = true;
        }
      }
      if (captured) {
        std::ostringstream line;
        line << "event=shared_checkpoint tokens=" << position
             << " bytes=" << bytes << " tier=" << (save_ram ? "ram" : "")
             << (save_ram && save_disk ? "," : "") << (save_disk ? "disk" : "");
        Logger::Info("cache", line.str());
      }
    } catch (...) {
      // Best effort: the request itself is unaffected.
      failed = true;
    }
    snapshot_metrics.shared_prefix_ms +=
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start)
            .count();
    if (failed) {
      snapshot_metrics.shared_prefix_failures += 1;
    }
  }

  /// Chooses one intermediate checkpoint position from the growth of the
  /// snapshot payload. The stable boundary sits near the prompt end and can
  /// exceed the byte budget; a refused boundary does not evict the older
  /// checkpoint, so reuse would stay pinned to that older prefix. A grid only
  /// pays when nothing else keeps the prompt end: restoring the boundary from
  /// disk beats restoring a 90% grid and prefilling the gap.
  void PlanGridSnapshot() noexcept {
    if (grid_attempted || grid_unneeded || grid_position != 0 ||
        snapshot_capacity == 0 || prefill_offset == 0 ||
        prefill_offset >= snapshot_tokens.size())
      return;
    const std::size_t target = snapshot_capacity / 10 * 9;
    std::size_t bytes = 0;
    try {
      bytes = runner->SnapshotPayloadBytes(
          dynamic_cast<const TextRunnerState&>(lease.state()));
    } catch (...) {
      grid_unneeded = true;
      return;
    }
    if (grid_sample_position == 0 || prefill_offset <= grid_sample_position ||
        bytes <= grid_sample_bytes) {
      grid_sample_position = prefill_offset;
      grid_sample_bytes = bytes;
      return;
    }
    const double per_token =
        static_cast<double>(bytes - grid_sample_bytes) /
        static_cast<double>(prefill_offset - grid_sample_position);
    const auto remaining = snapshot_tokens.size() - prefill_offset;
    const std::size_t disk_limit =
        disk_store == nullptr ? 0
                              : std::min(disk_store->capacity_bytes(),
                                         disk_store->staging_capacity_bytes());
    constexpr std::size_t kFileOverheadBytes = 1U << 20;
    const auto boundary_bytes =
        static_cast<std::size_t>(static_cast<double>(bytes) +
                                 per_token * static_cast<double>(remaining));
    if (boundary_bytes != 0 && boundary_bytes <= disk_limit &&
        disk_limit - boundary_bytes >= kFileOverheadBytes) {
      grid_unneeded = true;
      return;
    }
    if (static_cast<double>(bytes) +
            per_token * static_cast<double>(remaining) <=
        static_cast<double>(target)) {
      // The boundary checkpoint itself fits and is the better checkpoint.
      grid_unneeded = true;
      return;
    }
    if (bytes >= target) {
      grid_unneeded = true;
      return;
    }
    const auto fitted =
        prefill_offset + static_cast<std::size_t>(
                             static_cast<double>(target - bytes) / per_token);
    if (fitted <= prefill_offset || fitted >= snapshot_tokens.size() ||
        fitted - prefill_offset < kMinGridTokens) {
      grid_unneeded = true;
      return;
    }
    grid_position = fitted;
  }

  /// Publishes the fitted checkpoint synchronously, then prefill continues to
  /// the stable boundary. Any later turn shares this prefix and restores it
  /// instead of replaying everything above the oldest checkpoint.
  void CaptureGridSnapshot() noexcept {
    grid_attempted = true;
    const std::size_t position = grid_position;
    grid_position = 0;
    std::size_t bytes = 0;
    bool reserved = false;
    try {
      const auto capabilities = runner->Descriptor().capabilities;
      if (!capabilities.prefix_reuse || !capabilities.snapshot ||
          !capabilities.fork)
        return;
      auto& state = dynamic_cast<TextRunnerState&>(lease.state());
      if (runner->CheckpointPosition(state) != position)
        return;
      bytes = runner->SnapshotPayloadBytes(state);
      if (bytes == 0)
        return;
      // Keep the old checkpoint when both fit; otherwise replace the oldest
      // so a session that already outgrew the budget can still grow.
      reserved = lease.TryReserveSnapshot(bytes, position, true) ||
                 lease.TryReserveSnapshot(bytes, position, false);
      if (!reserved)
        return;
      auto snapshot = runner->Snapshot(state);
      if (snapshot == nullptr || snapshot->PayloadBytes() != bytes) {
        lease.SkipSnapshot(SnapshotEventReason::kCaptureFailure, bytes,
                           position);
        reserved = false;
        return;
      }
      snapshot_metrics.snapshot_bytes += lease.PublishSnapshot(
          {prompt.begin(), prompt.begin() + position}, std::move(snapshot));
      reserved = false;
    } catch (...) {
      // Best effort: the boundary capture below still runs.
      if (reserved)
        lease.SkipSnapshot(SnapshotEventReason::kCaptureFailure, bytes,
                           position);
    }
  }

  std::shared_ptr<TextModelRunner> runner;
  std::shared_ptr<ContinuationDiskStore> disk_store;
  ContinuationCache::Lease lease;
  std::vector<TextRunnerToken> prompt;
  std::vector<TextRunnerToken> snapshot_tokens;
  /// Ascending prefill positions to persist, all inside (cached, prompt size).
  std::vector<std::size_t> boundaries;
  std::vector<TextRunnerToken> generated;
  std::size_t prefill_offset{0};
  bool decode_ready{false};
  /// The leased state's cumulative n-gram rows before this request ran.
  TextRunnerNgramRows ngram_baseline;
  // A throwing model call may have partially mutated device state. Never
  // publish that state as a live continuation, even if its position is stale.
  bool state_reusable{true};
  bool stopped{false};
  std::optional<TextDecodeSelection> pending_selection;
  sampling::SamplerState sampler;
  std::shared_ptr<const TextPromptContext> context;
  bool retain_fallback{false};
  std::size_t fallback_position{0};
  [[nodiscard]] std::span<const std::uint8_t> InputIdentity(
      std::size_t token_count) const {
    return context ? context->CacheIdentity(token_count)
                   : std::span<const std::uint8_t>{};
  }
  bool prompt_snapshot_attempted{false};
  std::shared_ptr<const TextRunnerSnapshot> prompt_snapshot;
  /// Split capture release: fulfilled once the capture worker has moved every
  /// mutable region of the frozen state to host memory. The next prefill pass
  /// may then overwrite them while the append-only caches keep copying.
  std::promise<void> mutable_release_;
  std::shared_future<void> release_future_;
  bool snapshot_capture_active{false};
  TextRunnerPool::Request::CommitMetrics snapshot_metrics;
  std::size_t snapshot_bytes{0};
  bool retain_snapshot{false};
  std::size_t snapshot_capacity{0};
  /// A shared boundary within this many tokens above the request's own
  /// stable-boundary snapshot reuses it instead of a second capture.
  std::size_t shared_prefix_reuse{128};
  std::size_t grid_position{0};
  std::size_t grid_sample_position{0};
  std::size_t grid_sample_bytes{0};
  bool grid_attempted{false};
  bool grid_unneeded{false};
  std::chrono::steady_clock::time_point snapshot_start;
  std::unique_ptr<ContinuationDiskStore::CaptureReservation> disk_capture;
  std::future<std::unique_ptr<TextRunnerSnapshot>> snapshot_future;
};

TextRunnerPool::Request::Request() = default;

TextRunnerPool::Request::Request(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

void TextRunnerPool::Request::CapturePromptSnapshot() {
  if (impl_)
    impl_->CapturePromptSnapshot();
}

bool TextRunnerPool::Request::PreparePromptSnapshot() {
  if (impl_)
    impl_->CapturePromptSnapshot(false);
  return !impl_ || !impl_->snapshot_future.valid();
}

bool TextRunnerPool::Request::SnapshotPending() const {
  if (!impl_)
    return false;
  // Split-phase capture: the next pass may start once the mutable regions
  // have reached host memory; the append-only tail keeps copying past that
  // point on its own stream and is joined before publication.
  if (impl_->snapshot_capture_active && impl_->release_future_.valid())
    return impl_->release_future_.wait_for(std::chrono::seconds(0)) !=
           std::future_status::ready;
  return impl_->snapshot_future.valid() &&
         impl_->snapshot_future.wait_for(std::chrono::seconds(0)) !=
             std::future_status::ready;
}

void TextRunnerPool::Request::WaitSnapshotReady() const noexcept {
  if (impl_ && impl_->snapshot_capture_active &&
      impl_->release_future_.valid()) {
    try {
      (void)impl_->release_future_.wait();
    } catch (const std::future_error&) {
    }
  }
}

std::optional<TextDecodeSelection>
TextRunnerPool::Request::PreviewFirstToken() {
  if (!impl_ || !impl_->decode_ready || !impl_->generated.empty() ||
      impl_->pending_selection || impl_->stopped)
    return std::nullopt;
  auto sampler = impl_->sampler;
  return impl_->runner->PreviewFirstToken(
      dynamic_cast<TextRunnerState&>(impl_->lease.state()), sampler);
}

TextRunnerPool::Request::~Request() = default;

TextRunnerPool::Request::Request(Request&&) noexcept = default;

TextRunnerPool::Request& TextRunnerPool::Request::operator=(
    Request&&) noexcept = default;

TextRunnerPool::Request::operator bool() const noexcept {
  return impl_ != nullptr && static_cast<bool>(impl_->lease);
}

bool TextRunnerPool::Request::cache_hit() const noexcept {
  return impl_ != nullptr && impl_->lease.cache_hit();
}

std::size_t TextRunnerPool::Request::cached_prompt_tokens() const noexcept {
  return impl_ != nullptr ? impl_->lease.cached_tokens() : 0;
}

std::size_t TextRunnerPool::Request::prefill_position() const noexcept {
  return impl_ != nullptr ? impl_->prefill_offset : 0;
}

TextRunnerNgramRows TextRunnerPool::Request::ngram_rows() const noexcept {
  if (impl_ == nullptr)
    return {};
  const auto now = impl_->runner->NgramRows(
      dynamic_cast<const TextRunnerState&>(impl_->lease.state()));
  const auto& base = impl_->ngram_baseline;
  return {now.rows - base.rows, now.dedup_rows - base.dedup_rows,
          now.cache_hits - base.cache_hits, now.disk_reads - base.disk_reads};
}

ContinuationLookup TextRunnerPool::Request::cache_lookup() const noexcept {
  return impl_ != nullptr ? impl_->lease.lookup() : ContinuationLookup{};
}

std::size_t TextRunnerPool::Request::cache_restore_bytes() const noexcept {
  return impl_ != nullptr ? impl_->lease.restored_snapshot_bytes() : 0;
}

double TextRunnerPool::Request::cache_restore_ms() const noexcept {
  return impl_ != nullptr ? impl_->lease.restore_ms() : 0.0;
}

bool TextRunnerPool::Request::cache_disk_hit() const noexcept {
  return impl_ != nullptr && impl_->lease.restored_from_disk();
}

std::size_t TextRunnerPool::Request::prompt_tokens() const noexcept {
  return impl_ != nullptr ? impl_->prompt.size() : 0;
}

std::span<const TextRunnerToken> TextRunnerPool::Request::prompt_span()
    const noexcept {
  if (impl_ == nullptr)
    return {};
  return impl_->prompt;
}

void TextRunnerPool::Request::RequestSharedBoundary(
    std::size_t position) noexcept {
  if (impl_ == nullptr)
    return;
  impl_->RequestSharedBoundary(position);
}

bool TextRunnerPool::Request::prefill_complete() const noexcept {
  return impl_ != nullptr && impl_->decode_ready;
}

void TextRunnerPool::Request::PrepareBatchExecution() {
  if (!*this) {
    throw std::logic_error("text runner request is empty");
  }
  impl_->runner->PrepareBatchExecution(
      dynamic_cast<TextRunnerState&>(impl_->lease.state()));
}

TextPrefillStep TextRunnerPool::Request::Prefill(std::size_t max_input_tokens,
                                                 std::size_t yield_slice_tokens,
                                                 std::function<void()> yield) {
  if (!*this) {
    throw std::logic_error("text runner request is empty");
  }
  if (impl_->pending_selection.has_value()) {
    throw std::logic_error(
        "text runner cannot prefill with a pending decode token");
  }
  if (impl_->stopped) {
    throw std::logic_error("text runner request already stopped");
  }
  if (impl_->decode_ready) {
    return {
        .consumed_tokens = 0,
        .decode_ready = true,
    };
  }
  if (max_input_tokens == 0) {
    throw std::invalid_argument(
        "text runner prefill budget must be at least one token");
  }

  // Stop exactly on the next shared-prefix boundary so it can be persisted.
  // Direct callers join any capture before mutating its borrowed state.
  const double t_entry = ttft_probe::NowMs();
  ttft_probe::Log("prefill-enter", t_entry, impl_->prefill_offset,
                  double(max_input_tokens));
  if (impl_->snapshot_capture_active)
    impl_->ReleasePromptSnapshot();
  else
    impl_->CapturePromptSnapshot();
  ttft_probe::Log("prefill-join", t_entry, 0, ttft_probe::NowMs() - t_entry);
  const auto snapshot_position = impl_->snapshot_tokens.size();
  if (impl_->prefill_offset < snapshot_position)
    max_input_tokens =
        std::min(max_input_tokens, snapshot_position - impl_->prefill_offset);
  impl_->PlanGridSnapshot();
  if (impl_->grid_position != 0 && impl_->prefill_offset < impl_->grid_position)
    max_input_tokens = std::min(max_input_tokens,
                                impl_->grid_position - impl_->prefill_offset);
  while (!impl_->boundaries.empty() &&
         impl_->boundaries.front() <= impl_->prefill_offset) {
    impl_->boundaries.erase(impl_->boundaries.begin());
  }
  if (!impl_->boundaries.empty()) {
    max_input_tokens = std::min(
        max_input_tokens, impl_->boundaries.front() - impl_->prefill_offset);
  }

  const std::size_t remaining = impl_->prompt.size() - impl_->prefill_offset;
  impl_->state_reusable = false;
  // Complete the model frontier at the cache boundary, including logits and
  // draft catch-up. Its snapshot can then be restored independently.
  const auto model_prompt = std::span<const TextRunnerToken>(impl_->prompt)
                                .first(impl_->prefill_offset < snapshot_position
                                           ? snapshot_position
                                           : impl_->prompt.size());
  // Keep reading n-gram rows one checkpoint ahead of the frontier so long
  // prefills overlap disk reads with compute.
  auto& lookahead_state = dynamic_cast<TextRunnerState&>(impl_->lease.state());
  const std::size_t frontier = impl_->prefill_offset;
  std::size_t lookahead_end = impl_->prompt.size();
  for (const auto point : impl_->boundaries) {
    if (point > frontier)
      lookahead_end = std::min(lookahead_end, point);
  }
  if (snapshot_position > frontier)
    lookahead_end = std::min(lookahead_end, snapshot_position);
  struct ClearLookahead {
    TextRunnerState& state;
    ~ClearLookahead() { state.SetPrefillLookahead({}); }
  } clear_lookahead{lookahead_state};
  lookahead_state.SetPrefillLookahead(
      std::span<const TextRunnerToken>(impl_->prompt)
          .subspan(frontier, lookahead_end - frontier));
  // Only this call may split the pass: a runner reads the slice and calls
  // YieldPrefill between layer groups while it is set.
  struct ClearYield {
    TextRunnerState& state;
    ~ClearYield() { state.SetPrefillYield(0, {}); }
  } clear_yield{lookahead_state};
  if (yield && yield_slice_tokens != 0)
    lookahead_state.SetPrefillYield(yield_slice_tokens, std::move(yield));
  const double t_pass = ttft_probe::NowMs();
  auto step = impl_->runner->Prefill(
      dynamic_cast<TextRunnerState&>(impl_->lease.state()), model_prompt,
      impl_->prefill_offset, max_input_tokens);
  ttft_probe::Log("prefill-pass", t_pass, step.consumed_tokens,
                  ttft_probe::NowMs() - t_pass);
  // Join and publish the boundary capture now that its frozen-state copies no
  // longer race the pass (split-phase release; see ReleasePromptSnapshot).
  if (impl_->snapshot_capture_active)
    impl_->CapturePromptSnapshot();
  const std::size_t maximum_consumed = std::min(remaining, max_input_tokens);
  if (step.consumed_tokens == 0 || step.consumed_tokens > maximum_consumed) {
    throw std::runtime_error(
        "text runner returned an invalid prefill token count");
  }

  impl_->prefill_offset += step.consumed_tokens;
  const bool reached_frontier = impl_->prefill_offset == impl_->prompt.size();
  if (step.decode_ready != (impl_->prefill_offset == model_prompt.size())) {
    throw std::runtime_error(
        "text runner returned an inconsistent prefill boundary");
  }
  impl_->decode_ready = reached_frontier;
  step.decode_ready = reached_frontier;
  impl_->state_reusable = true;
  if (impl_->grid_position != 0 &&
      impl_->prefill_offset == impl_->grid_position)
    impl_->CaptureGridSnapshot();
  if (!reached_frontier && impl_->prefill_offset == snapshot_position)
    impl_->CapturePromptSnapshot(false);
  if (!impl_->boundaries.empty() &&
      impl_->boundaries.front() == impl_->prefill_offset) {
    impl_->boundaries.erase(impl_->boundaries.begin());
    impl_->CaptureSharedPrefix(impl_->prefill_offset);
  }
  return step;
}

TextDecodeSelection TextRunnerPool::Request::SelectNext() {
  if (!*this) {
    throw std::logic_error("text runner request is empty");
  }
  if (!impl_->decode_ready) {
    throw std::logic_error(
        "text runner cannot decode before prefill completes");
  }
  if (impl_->pending_selection.has_value()) {
    throw std::logic_error(
        "text runner decode token must be advanced before selecting another");
  }
  if (impl_->stopped) {
    throw std::logic_error("text runner request already stopped");
  }

  impl_->state_reusable = false;
  const double t_sel = ttft_probe::NowMs();
  auto selection = impl_->runner->SelectNext(
      dynamic_cast<TextRunnerState&>(impl_->lease.state()), impl_->sampler);
  ttft_probe::Log("select-next", t_sel, impl_->generated.size(),
                  ttft_probe::NowMs() - t_sel);
  impl_->state_reusable = true;
  if (selection.stop) {
    impl_->stopped = true;
    return selection;
  }
  impl_->sampler.Accept(selection.token);
  impl_->generated.push_back(selection.token);
  impl_->pending_selection = selection;
  return selection;
}

void TextRunnerPool::Request::Advance() {
  if (!*this) {
    throw std::logic_error("text runner request is empty");
  }
  if (!impl_->pending_selection.has_value()) {
    throw std::logic_error(
        "text runner request has no selected token to advance");
  }
  impl_->CapturePromptSnapshot();
  impl_->state_reusable = false;
  impl_->runner->Advance(dynamic_cast<TextRunnerState&>(impl_->lease.state()),
                         impl_->pending_selection->token);
  impl_->pending_selection.reset();
  impl_->state_reusable = true;
}

TextDecodeStep TextRunnerPool::Request::DecodeStep(std::size_t max_tokens) {
  if (!*this) {
    throw std::logic_error("text runner request is empty");
  }
  if (!impl_->decode_ready) {
    throw std::logic_error(
        "text runner cannot decode before prefill completes");
  }
  if (impl_->pending_selection.has_value()) {
    throw std::logic_error(
        "text runner cannot decode a step with a pending token");
  }
  if (impl_->stopped) {
    throw std::logic_error("text runner request already stopped");
  }
  if (max_tokens == 0) {
    throw std::invalid_argument(
        "text runner decode step budget must be at least one token");
  }

  impl_->CapturePromptSnapshot();
  impl_->state_reusable = false;
  auto step = impl_->runner->DecodeStep(
      dynamic_cast<TextRunnerState&>(impl_->lease.state()), max_tokens,
      impl_->sampler);
  if (step.selections.size() > max_tokens ||
      (step.selections.empty() && !step.stop)) {
    throw std::runtime_error("text runner returned an invalid decode step");
  }
  for (const auto& selection : step.selections) {
    if (selection.stop) {
      throw std::runtime_error(
          "text runner decode step contains an embedded stop selection");
    }
    impl_->sampler.Accept(selection.token);
    impl_->generated.push_back(selection.token);
  }
  impl_->stopped = step.stop;
  impl_->state_reusable = true;
  return step;
}

TextRunnerPool::Request::CommitMetrics TextRunnerPool::Request::Commit() {
  if (!*this) {
    throw std::logic_error("text runner request is empty");
  }
  if (!impl_->decode_ready) {
    throw std::logic_error(
        "text runner cannot commit before prefill completes");
  }
  if (impl_->pending_selection.has_value()) {
    if (impl_->runner->Descriptor().capabilities.final_token_advance_required) {
      throw std::logic_error(
          "text runner cannot commit an unadvanced decode token");
    }
    impl_->pending_selection.reset();
  }

  impl_->CapturePromptSnapshot();
  auto& state = dynamic_cast<TextRunnerState&>(impl_->lease.state());
  state.SetCancellationCheck({});
  if (!impl_->runner->Descriptor().capabilities.prefix_reuse) {
    impl_->lease.Invalidate();
    impl_.reset();
    return {};
  }
  const auto capabilities = impl_->runner->Descriptor().capabilities;
  std::vector<ContinuationToken> checkpoint = impl_->prompt;
  checkpoint.insert(checkpoint.end(), impl_->generated.begin(),
                    impl_->generated.end());
  const std::size_t position = impl_->runner->CheckpointPosition(state);
  if (position < impl_->lease.cached_tokens() || position > checkpoint.size()) {
    throw std::runtime_error(
        "text runner checkpoint is outside executed token history");
  }
  checkpoint.resize(position);
  if (capabilities.snapshot && capabilities.fork) {
    CommitMetrics metrics = impl_->snapshot_metrics;
    metrics.snapshot_bytes += impl_->lease.Commit(
        std::move(impl_->snapshot_tokens), std::move(impl_->prompt_snapshot),
        std::move(checkpoint));
    impl_.reset();
    return metrics;
  }

  std::unique_ptr<TextRunnerSnapshot> snapshot;
  CommitMetrics metrics;
  metrics.snapshot_bytes =
      impl_->lease.Commit(std::move(checkpoint), std::move(snapshot));
  impl_.reset();
  return metrics;
}

TextRunnerPool::Request::CommitMetrics
TextRunnerPool::Request::Cancel() noexcept {
  if (!*this)
    return {};
  try {
    // Join only an existing capture; cancellation must not start a new copy
    // or execute the pending selected token merely to retain the session.
    if (impl_->snapshot_future.valid())
      impl_->FinishPromptSnapshot();
    auto& state = dynamic_cast<TextRunnerState&>(impl_->lease.state());
    state.SetCancellationCheck({});
    const auto capabilities = impl_->runner->Descriptor().capabilities;
    if (!capabilities.prefix_reuse) {
      Invalidate();
      return {};
    }
    std::vector<ContinuationToken> checkpoint;
    if (impl_->state_reusable &&
        (impl_->decode_ready ||
         impl_->prefill_offset == impl_->snapshot_tokens.size() ||
         impl_->prefill_offset == impl_->fallback_position)) {
      if (impl_->decode_ready)
        impl_->runner->PrepareCancellation(state);
      checkpoint.assign(impl_->prompt.begin(),
                        impl_->prompt.begin() + impl_->prefill_offset);
      if (impl_->decode_ready)
        checkpoint.insert(checkpoint.end(), impl_->generated.begin(),
                          impl_->generated.end());
      const auto position = impl_->runner->CheckpointPosition(state);
      if (position < impl_->lease.cached_tokens() ||
          position > checkpoint.size())
        throw std::runtime_error(
            "cancelled checkpoint is outside completed work");
      checkpoint.resize(position);
    } else {
      state.Invalidate();
    }
    CommitMetrics metrics = impl_->snapshot_metrics;
    if (capabilities.snapshot && capabilities.fork) {
      metrics.snapshot_bytes += impl_->lease.Commit(
          std::move(impl_->snapshot_tokens), std::move(impl_->prompt_snapshot),
          std::move(checkpoint));
    } else {
      metrics.snapshot_bytes = impl_->lease.Commit(std::move(checkpoint));
    }
    impl_.reset();
    return metrics;
  } catch (...) {
    Invalidate();
    return {};
  }
}

void TextRunnerPool::Request::Invalidate() noexcept {
  if (impl_ != nullptr) {
    if (impl_->snapshot_future.valid())
      impl_->snapshot_future.wait();
    dynamic_cast<TextRunnerState&>(impl_->lease.state())
        .SetCancellationCheck({});
    impl_->lease.Invalidate();
    impl_.reset();
  }
}

TextRunnerPool::TextRunnerPool(
    std::shared_ptr<TextModelRunner> runner, std::size_t state_count,
    std::optional<TextRunnerDiskCacheOptions> disk_cache)
    : impl_(std::make_unique<Impl>(std::move(runner), state_count,
                                   std::move(disk_cache))) {}

TextRunnerPool::~TextRunnerPool() = default;

const TextModelRunner& TextRunnerPool::runner() const noexcept {
  return *impl_->validated.runner;
}

std::size_t TextRunnerPool::capacity() const noexcept {
  return impl_->cache.capacity();
}

std::size_t TextRunnerPool::free_sessions() const noexcept {
  return impl_->cache.available_states();
}

std::optional<TextRunnerDiskCacheBudget> TextRunnerPool::disk_cache_budget()
    const {
  if (impl_->disk_store == nullptr) {
    return std::nullopt;
  }
  return TextRunnerDiskCacheBudget{
      .capacity_bytes = impl_->disk_store->capacity_bytes(),
      .staging_capacity_bytes = impl_->disk_store->staging_capacity_bytes(),
  };
}

bool TextRunnerPool::SetDiskCacheBudget(std::size_t capacity_bytes,
                                        std::size_t staging_capacity_bytes) {
  if (impl_->disk_store == nullptr) {
    return false;
  }
  impl_->disk_store->SetCapacities(capacity_bytes, staging_capacity_bytes);
  Logger::Info("cache", "event=disk_cache_resized capacity_bytes=" +
                            std::to_string(capacity_bytes) +
                            " staging_capacity_bytes=" +
                            std::to_string(staging_capacity_bytes));
  return true;
}

const TextRunnerResourceClaim& TextRunnerPool::resource_claim() const noexcept {
  return impl_->validated.resources;
}

TextExecutionPlan TextRunnerPool::SelectDecodePlan(
    std::size_t ready_requests) const {
  if (ready_requests == 0) {
    throw std::invalid_argument(
        "decode plan requires at least one ready request");
  }

  const auto serial =
      std::find_if(impl_->validated.plans.begin(), impl_->validated.plans.end(),
                   [](const TextExecutionPlan& plan) {
                     return plan.kind == TextExecutionPlanKind::kSerial &&
                            plan.physical_width == 1;
                   });
  if (ready_requests == 1) {
    return *serial;
  }

  const TextExecutionPlan* smallest_covering = nullptr;
  const TextExecutionPlan* widest_available = nullptr;
  for (const auto& plan : impl_->validated.plans) {
    if (plan.kind != TextExecutionPlanKind::kBatched) {
      continue;
    }
    if (widest_available == nullptr ||
        plan.physical_width > widest_available->physical_width) {
      widest_available = &plan;
    }
    if (plan.physical_width >= ready_requests &&
        (smallest_covering == nullptr ||
         plan.physical_width < smallest_covering->physical_width)) {
      smallest_covering = &plan;
    }
  }
  if (smallest_covering != nullptr) {
    return *smallest_covering;
  }
  if (widest_available != nullptr) {
    return *widest_available;
  }
  return *serial;
}

std::vector<std::exception_ptr> TextRunnerPool::AdvanceBatch(
    std::span<Request*> requests, const TextExecutionPlan& plan) {
  if (plan.kind != TextExecutionPlanKind::kBatched || requests.size() < 2 ||
      requests.size() > plan.physical_width) {
    throw std::invalid_argument("invalid batched text execution plan");
  }
  if (std::find(impl_->validated.plans.begin(), impl_->validated.plans.end(),
                plan) == impl_->validated.plans.end()) {
    throw std::invalid_argument(
        "text runner does not support the requested batched plan");
  }

  std::vector<std::exception_ptr> failures(requests.size());
  std::vector<TextRunnerAdvance> advances;
  advances.reserve(requests.size());
  for (std::size_t index = 0; index < requests.size(); ++index) {
    auto* request = requests[index];
    if (request == nullptr || !*request ||
        request->impl_->runner != impl_->validated.runner ||
        !request->impl_->pending_selection.has_value()) {
      throw std::logic_error("invalid request in batched text advance");
    }
    const auto previous_requests = requests.first(index);
    if (std::find(previous_requests.begin(), previous_requests.end(),
                  request) != previous_requests.end()) {
      throw std::invalid_argument(
          "batched text advance contains a duplicate request");
    }
    advances.push_back({
        .state = dynamic_cast<TextRunnerState&>(request->impl_->lease.state()),
        .token = request->impl_->pending_selection->token,
        .failure = &failures[index],
    });
  }

  for (auto* request : requests) {
    request->CapturePromptSnapshot();
    request->impl_->state_reusable = false;
  }
  impl_->validated.runner->AdvanceBatch(advances);
  for (std::size_t i = 0; i < requests.size(); ++i) {
    if (!failures[i]) {
      requests[i]->impl_->pending_selection.reset();
      requests[i]->impl_->state_reusable = true;
    }
  }
  return failures;
}

std::vector<TextDecodeStep> TextRunnerPool::DecodeBatch(
    std::span<Request*> requests, std::span<const std::size_t> max_tokens,
    const TextExecutionPlan& plan) {
  if (plan.kind != TextExecutionPlanKind::kBatched || requests.size() < 2 ||
      requests.size() > plan.physical_width ||
      max_tokens.size() != requests.size()) {
    throw std::invalid_argument("invalid batched text decode plan");
  }
  if (std::find(impl_->validated.plans.begin(), impl_->validated.plans.end(),
                plan) == impl_->validated.plans.end()) {
    throw std::invalid_argument(
        "text runner does not support the requested batched plan");
  }

  std::vector<TextRunnerDecode> decodes;
  decodes.reserve(requests.size());
  for (std::size_t index = 0; index < requests.size(); ++index) {
    auto* request = requests[index];
    if (request == nullptr || !*request ||
        request->impl_->runner != impl_->validated.runner ||
        !request->impl_->decode_ready || request->impl_->stopped ||
        request->impl_->pending_selection.has_value() ||
        max_tokens[index] == 0) {
      throw std::logic_error("invalid request in batched text decode");
    }
    const auto previous_requests = requests.first(index);
    if (std::find(previous_requests.begin(), previous_requests.end(),
                  request) != previous_requests.end()) {
      throw std::invalid_argument(
          "batched text decode contains a duplicate request");
    }
    decodes.push_back({
        .state = dynamic_cast<TextRunnerState&>(request->impl_->lease.state()),
        .max_tokens = max_tokens[index],
        .sampler = request->impl_->sampler,
    });
  }

  for (auto* request : requests) {
    request->CapturePromptSnapshot();
    request->impl_->state_reusable = false;
  }
  auto steps = impl_->validated.runner->DecodeBatch(decodes);
  if (steps.size() != requests.size()) {
    throw std::runtime_error(
        "text runner returned an invalid decode batch size");
  }
  for (std::size_t index = 0; index < requests.size(); ++index) {
    auto& step = steps[index];
    if (step.failure)
      continue;
    auto& request = *requests[index]->impl_;
    if (step.execution_plan.physical_width == 0 ||
        step.execution_plan.physical_width > requests.size() ||
        (step.execution_plan.kind == TextExecutionPlanKind::kSerial &&
         step.execution_plan.physical_width != 1)) {
      throw std::runtime_error(
          "text runner returned an invalid execution width");
    }
    if (step.selections.size() > max_tokens[index] ||
        (step.selections.empty() && !step.stop)) {
      throw std::runtime_error(
          "text runner returned an invalid batched decode step");
    }
    for (const auto& selection : step.selections) {
      if (selection.stop) {
        throw std::runtime_error(
            "text runner batched decode contains an embedded stop selection");
      }
      request.sampler.Accept(selection.token);
      request.generated.push_back(selection.token);
    }
    request.stopped = step.stop;
    request.state_reusable = true;
  }
  return steps;
}

TextRunnerPool::Request TextRunnerPool::Acquire(
    std::vector<TextRunnerToken> prompt,
    const sampling::SamplingConfig& sampling_config,
    const CancellationCheck& is_cancelled,
    std::shared_ptr<const TextPromptContext> context, bool reuse_prompt,
    std::size_t cache_prefix_tokens) {
  sampling_config.Validate();
  if (prompt.empty()) {
    throw std::invalid_argument("text runner prompt must not be empty");
  }
  if (prompt.size() > impl_->validated.descriptor.max_context) {
    throw std::length_error("text runner prompt exceeds model context");
  }
  if (cache_prefix_tokens > prompt.size())
    throw std::invalid_argument("cache prefix exceeds prompt length");

  std::unique_lock admission(impl_->admission_mutex, std::defer_lock);
  while (!admission.try_lock_for(std::chrono::milliseconds(10))) {
    if (is_cancelled && is_cancelled())
      return {};
  }

  const std::span<const std::uint8_t> identity =
      context ? std::span<const std::uint8_t>(context->cache_identity)
              : std::span<const std::uint8_t>{};
  const std::span<const ContinuationInputPrefix> input_prefixes =
      context
          ? std::span<const ContinuationInputPrefix>(context->cache_prefixes)
          : std::span<const ContinuationInputPrefix>{};
  // Reuse full checkpoints as well as branching fallbacks. Both cache tiers
  // ensure unmarked legacy entries leave room for the stable boundary.
  auto lease = impl_->cache.Acquire(
      prompt, is_cancelled, identity,
      [&](ContinuationState& state) {
        auto& text_state = dynamic_cast<TextRunnerState&>(state);
        text_state.SetCancellationCheck(is_cancelled);
        impl_->validated.runner->SetPromptContext(text_state, context);
      },
      reuse_prompt, cache_prefix_tokens, input_prefixes);
  if (!lease) {
    return {};
  }
  // A checkpoint the model cannot resume at its recorded position is poisoned,
  // not fatal: drop it and prefill this turn cold so the conversation recovers
  // without restarting the server or failing the request.
  if (lease.cache_hit()) {
    auto& state = dynamic_cast<TextRunnerState&>(lease.state());
    const auto position = impl_->validated.runner->CheckpointPosition(state);
    if (position != lease.cached_tokens()) {
      Logger::Warn("cache", "event=checkpoint_mismatch tokens=" +
                                std::to_string(lease.cached_tokens()) +
                                " position=" + std::to_string(position));
      lease.DiscardRestoredPrefix();
    }
  }
  // A live frontier can contain generated tokens beyond the prompt snapshot.
  // Freeze it before the first branch mutates it, so peers restore the same
  // decode history instead of feeding generated output through prefill.
  // C1 captures any required fallback immediately before prefill instead.
  if (impl_->cache.capacity() > 1 && lease.cache_hit() &&
      impl_->validated.descriptor.capabilities.snapshot &&
      impl_->validated.descriptor.capabilities.fork &&
      !(is_cancelled && is_cancelled())) {
    const auto prefix =
        std::span<const TextRunnerToken>(prompt).first(lease.cached_tokens());
    if (!lease.HasSnapshotFor(prefix)) {
      auto& runner = *impl_->validated.runner;
      auto& state = dynamic_cast<TextRunnerState&>(lease.state());
      std::size_t bytes = 0;
      std::shared_ptr<const TextRunnerSnapshot> snapshot;
      const auto started = std::chrono::steady_clock::now();
      try {
        if (runner.CheckpointPosition(state) != prefix.size())
          throw std::logic_error("live checkpoint position mismatch");
        bytes = runner.SnapshotPayloadBytes(state);
        if (lease.TryReserveSnapshot(bytes, prefix.size(), true)) {
          snapshot = runner.Snapshot(state);
          if (snapshot == nullptr)
            throw std::runtime_error("live checkpoint capture failed");
          if (lease.PublishSnapshot({prefix.begin(), prefix.end()}, snapshot) ==
              0)
            snapshot.reset();
        }
      } catch (...) {
        snapshot.reset();
        lease.SkipSnapshot(SnapshotEventReason::kCaptureFailure, bytes,
                           prefix.size());
      }
      if (snapshot) {
        if (impl_->disk_store) {
          try {
            const auto prefix_identity =
                PrefixInputIdentity(identity, input_prefixes, prefix.size());
            (void)impl_->disk_store->SaveAsync(
                impl_->validated.runner, {prefix.begin(), prefix.end()},
                snapshot, {prefix_identity.begin(), prefix_identity.end()});
          } catch (...) {
            // RAM branching does not depend on optional disk admission.
          }
        }
        std::ostringstream line;
        line << "event=live_checkpoint tokens=" << prefix.size()
             << " bytes=" << bytes << " capture_ms="
             << std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - started)
                    .count();
        Logger::Info("cache", line.str());
      }
    }
  }
  if (reuse_prompt && !lease.cache_hit() && impl_->disk_store != nullptr &&
      !(is_cancelled && is_cancelled())) {
    const auto restore_start = std::chrono::steady_clock::now();
    try {
      const auto restored = impl_->disk_store->RestoreLongestPrefix(
          *impl_->validated.runner,
          dynamic_cast<TextRunnerState&>(lease.state()), prompt, identity,
          cache_prefix_tokens, input_prefixes);
      if (restored.restored) {
        if (context)
          impl_->validated.runner->SetPromptContext(
              dynamic_cast<TextRunnerState&>(lease.state()), context);
        lease.AdoptRestoredPrefix(
            restored.token_count, restored.file_bytes,
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - restore_start)
                .count());
      } else {
        auto& state = dynamic_cast<TextRunnerState&>(lease.state());
        state.SetCancellationCheck(is_cancelled);
        impl_->validated.runner->SetPromptContext(state, context);
      }
    } catch (...) {
      lease.state().Invalidate();
      auto& state = dynamic_cast<TextRunnerState&>(lease.state());
      state.SetCancellationCheck(is_cancelled);
      impl_->validated.runner->SetPromptContext(state, context);
    }
  }
  std::vector<std::size_t> boundaries;
  if (reuse_prompt && impl_->disk_store != nullptr &&
      !(is_cancelled && is_cancelled())) {
    try {
      boundaries = impl_->disk_store->SharedPrefixBoundaries(
          *impl_->validated.runner, prompt, impl_->shared_prefix_min_tokens,
          impl_->shared_prefix_max_boundaries, identity, input_prefixes);
    } catch (...) {
      boundaries.clear();
    }
  }
  // Learn divergence points without the disk tier: a retained state that
  // agrees with this prompt up to `boundary` becomes restorable once this
  // pass captures a checkpoint there.
  if (reuse_prompt && impl_->shared_prefix_max_boundaries != 0 &&
      !(is_cancelled && is_cancelled())) {
    const auto capabilities = impl_->validated.descriptor.capabilities;
    if (capabilities.prefix_reuse && capabilities.snapshot &&
        capabilities.fork) {
      try {
        auto learned = impl_->cache.SharedPrefixBoundaries(
            prompt, impl_->shared_prefix_min_tokens,
            impl_->shared_prefix_max_boundaries);
        boundaries.insert(boundaries.end(), learned.begin(), learned.end());
      } catch (...) {
        // Learning is best effort; the request prefills in full.
      }
    }
  }
  if (!boundaries.empty()) {
    std::ranges::sort(boundaries);
    boundaries.erase(std::unique(boundaries.begin(), boundaries.end()),
                     boundaries.end());
    std::erase_if(boundaries, [&lease](std::size_t boundary) {
      return boundary <= lease.cached_tokens();
    });
  }
  return Request(std::make_unique<Request::Impl>(
      impl_->validated.runner, impl_->disk_store, std::move(lease),
      std::move(prompt), std::move(boundaries), sampling_config,
      std::move(context), cache_prefix_tokens,
      impl_->cache.snapshot_capacity_bytes(), impl_->shared_prefix_min_tokens));
}

TextRunnerPool::Request TextRunnerPool::Acquire(
    std::vector<TextRunnerToken> prompt,
    const CancellationCheck& is_cancelled) {
  return Acquire(std::move(prompt), sampling::SamplingConfig{}, is_cancelled);
}

}  // namespace gufo::server
