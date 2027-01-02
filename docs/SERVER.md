# OpenAI-Compatible Server

Status: implemented subset, 2026-09-25

## Purpose

The server exposes a focused OpenAI-compatible API while keeping inference,
scheduling, and device execution in the C++ process. Compatibility is a
versioned contract: supported fields behave as documented, and unsupported
fields return explicit errors.

Chat Completions is the main API, including streaming, images and tools.
Responses supports text with optional streaming; Anthropic Messages exposes a
synchronous text subset.
The reference protocols are:

- https://developers.openai.com/api/reference/resources/responses/methods/create/
- https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create/
- https://developers.openai.com/api/reference/resources/models/methods/list/
- https://platform.claude.com/docs/en/api/handling-stop-reasons
- https://developers.openai.com/api/docs/guides/streaming-responses

The local server does not need to reproduce OpenAI-hosted storage, billing,
organization, or account behavior.

The only supported production platform is Linux x86-64 on Strix Halo.

## Implementation

The C++20 runtime uses bounded HTTP/1.1 requests, one connection worker per
request, and a separate inference scheduler. Connections close after each
response. Chat Completions and Responses support Server-Sent Events; socket closure
propagates cancellation to the scheduler. JSON parsing rejects duplicate keys,
invalid numbers and nesting beyond 128 containers.

Python may be used for development tools and API conformance tests, but it must
not be required to serve requests.

## Single Executable and Model Configuration

The deployed product is one `gufo` executable. Supported model graphs,
tokenizers and HIP kernels are compiled into it.

The executable provides subcommands rather than separate inference binaries:

```text
gufo serve
gufo chat
gufo prompt
gufo video
gufo transcribe
```

`chat` and `prompt` are transport adapters over the same scheduler and may
either load the runtime directly or connect to a running server. `video`
executes the direct MiniMax H3 route used by the asynchronous video worker.
`transcribe` executes the native Qwen3-ASR-1.7B route used by the synchronous
audio transcription endpoint.
Their detailed contracts are defined in [Command-Line Interface](CLI.md) and
[MiniMax H3 upstream contract](models/minimax-h3/QUALITY.md).

### HIP execution

Qwen HTTP requests share one immutable `QwenGpuModel` containing the mapped
weights and tokenizer. Each request leases a preallocated `QwenGpuExecutor`
with independent KV, recurrent, graph, activation, and logit state.
`--sessions N` controls the bounded session pool. The scheduler serializes
model execution; the unit of parallelism is a batched decode plan that
advances one token per leased session, so more than one request only gains
when the pool is larger than one (at `--sessions 1` every concurrency level
runs serial plans). Prefill is per-request: concurrent prefills queue at
roughly the single-stream aggregate rate. The historical 1.98x figure (four
concurrent 2K prompts, 3210 ms vs 6371 ms sequential, Flash-Next `-j 2`) is
end-to-end wall time from batched decode interleaving, not batched prefill.
A warm turn whose stable chat-template boundary is within 128 tokens of the
restore frontier prefills its whole suffix in one pass (the `kMinBoundaryStep`
guard), avoiding a second expert sweep in TTFT; cold and rotated prompts still
split into main + tail passes by design.
Request state is capped in aggregate, so `-j 4 --context 262144` fails to
load while `-j 2 --context 131072` fits.

Measured on gfx1151 (2026-12-22, [docs/CONCURRENCY-REPORT-20261222.md](CONCURRENCY-REPORT-20261222.md)):
Qwen4-35B-A3B gains +15-22% aggregate output throughput at C>=2 with
`--sessions 4` at context 524288 — the capacity cap (16.8 GB of request state
per session) — with bit-identical greedy outputs and no single-stream change;
Flash-Next loses ~8% end-to-end at `--sessions 2` (its batched step costs more
than two serial steps) and two sessions do not fit at context 262144, so keep
`--sessions 1` there. Reproduce with
`python tools/serving/sessions-sweep.py`.

Text serving defaults match llama.cpp for context and generation length:

| Setting | Default |
| --- | --- |
| `--context` | `0`: native context from model metadata, per session |
| `--max-tokens` | `-1`: until EOS or remaining context is exhausted |
| `--sessions` | `1` |
| Thinking / reasoning effort | Model template defaults |

Qwen chat prompts are bounded by the session context, not a fixed size: the
rendered template may use up to 128 bytes per context token (at least 1 MiB).

Clients can set a positive `max_tokens` / `max_completion_tokens` (Chat
Completions) or `max_output_tokens` (Responses). These include reasoning tokens.
Omitting the field uses the server default. A response cannot exceed remaining
context; exhaustion reports `length` or `incomplete`, without discarding earlier
conversation tokens. Reduce `--context` or `--sessions` if their state exceeds
available memory.

Gufo retains greedy sampling by default. llama.cpp instead defaults to temperature
0.8, top-k 40, top-p 0.95 and min-p 0.05; set these explicitly to match its sampler.
Both leave repetition, frequency and presence penalties disabled.
Reference: [llama.cpp parameters](https://github.com/ggml-org/llama.cpp/blob/68d9053afd4f4d0752ced6187585f862355a40be/common/common.h)
and [server options](https://github.com/ggml-org/llama.cpp/blob/68d9053afd4f4d0752ced6187585f862355a40be/tools/server/README.md).

```sh
nix build

./result/bin/gufo serve \
  --host 127.0.0.1 \
  --port 8080 \
  --sessions 1 \
  llm \
  --model models/qwen.gguf \
  --context 4096
```

Cancellation preserves successfully executed state for continuation; failed
model operations invalidate mutable state. Model replacement is transactional,
so active requests retain their original model until their lease ends.
Generation responses include:

```text
Server-Timing: ttft;dur=<milliseconds>, inter_token;dur=<milliseconds>
```

TTFT and prefill speed count to the first non-empty visible text rather than a
hidden or control token; prefill speed excludes queue and cache-restore time.

When `stream_options.include_usage` is enabled, the terminal Chat Completions
usage chunk also includes a namespaced `usage.gufo` object. It reports
privacy-safe scheduler and stage metrics used by
`tools/serving/gufo-serving-bench.py`: queue, prefill, decode, TTFT and ITL timing;
actual prefill work; cache use; logical concurrency; physical execution width;
and the executed plan. Prompts, generated text, local paths, request IDs, and
token IDs are excluded.

DeepSeek V4 Flash batches up to eight active requests. Each request owns its
attention caches, compressor state, position, and sampling state. Dense and
expert projections share weight reads across the batch; one request uses the
single-session path.

With `--dspark-model <support.gguf>`, DSpark is selected automatically unless
`--speculative off` is explicit. Greedy and sampled requests keep independent
samplers, cache state and draft policies. C1 uses point-mass proposals and
retains seeded AR token identity; filtered sampled C>1 can use compact
probabilistic proposals with exact p/q acceptance and residual correction.
That route preserves the target distribution with its own seeded trace.
Request decoding leaves EOS and later speculative tokens out of the reusable
checkpoint. Fixed-length benchmarks may continue through EOS.
See the [DS4 benchmark and quality contract](models/deepseek-v4-flash/BENCHMARKS.md).

Qwen3.8-Flash-Next uses the same scheduler, with independent recurrent, KV,
indexer, sampling and MTP state per session. Prefix snapshots retain complete
state; `--cache-disk` adds restart-safe reuse. MTP draft length adapts within the
configured ceiling. Sampled MTP proposals use p/q acceptance and residual
correction; greedy verification follows target argmax. Draft and verification
work can batch across ready requests. See the
[Flash-Next benchmark and quality contract](models/qwen3.8-flash-next/BENCHMARKS.md).

Each model chooses its prefill chunk; `--prefill-batch` overrides the
Flash-Next chunk of 8192 prompt tokens per prefill pass. Beside active
decoders, prompts are split by layers instead (`--prefill-chunk` is
deprecated and ignored).

Qwen image requests reuse decoded and resized RGB pixels using a fast lookup
hash and exact encoded-byte comparison under the preprocessing version. Each
loaded Qwen runner retains up to 128 MiB of encoded bytes and resized pixel
vectors combined, evicting least-recently-used images; entry metadata is also
bounded. `cache_prompt: false` bypasses this reuse as well as continuation reuse.
Requests share immutable buffers, so eviction does not invalidate an in-flight
request. This CPU cache is separate from any snapshot budget and is not
written to disk. A resized 1920×1080 screenshot takes about 6 MiB of RGB storage,
plus its encoded bytes. Warm history still pays for prompt rendering,
tokenization and the existing pixel/position identity hash; a new screenshot
still needs vision encoding and prefill. Debug logs expose `event=image_cache`
with whether reuse is enabled, entries, retained pixel/encoded bytes, hits,
misses and evictions.

Image reads are also budgeted per HTTP request, before any decoding: at most 64
images, 80 MiB of decoded PNG/JPEG bytes, and a deadline 60 seconds after
request parsing starts. Only user messages may carry `image_url`, and each
image stays capped at 20 MiB encoded and 32 megapixels decoded. The budget is
per request while clients resend conversation history, so one long session of
pasted screenshots eventually fails later text-only requests with `request
image count, byte or time budget exceeded` until those images leave the
context. The three numbers are compile-time constants in
[image.hpp](../src/core/image.hpp). `--max-request-bytes` bounds the whole HTTP
body and defaults to 8 MiB; base64 inflates images by a third, so a request
reaches that limit before the 80 MiB image budget unless it is raised at launch
or through `POST /admin/config`. The Windows launchers pass 128 MiB when vision
is enabled, enough for 64 images plus JSON overhead.

Prompt reuse is enabled by default. `cache_prompt: false` on
`/v1/chat/completions` bypasses both memory and disk lookup for that request;
the result can still populate the cache. DeepSeek and Qwen tool requests retain
a checkpoint before the assistant-generation suffix, including when a client
drops the interrupted assistant and appends `"."` after a tool result. DeepSeek
also accounts for tokenization changes where adjacent user/tool turns join.
Qwen requests retain this checkpoint with thinking enabled or disabled.
Warm continuations checkpoint the reused frontier and prefill the new suffix
together. A second full-prompt checkpoint enables exact retries without
prefill; both checkpoints share the existing snapshot-memory budget. Records are
independent of `--sessions`: the server retains 128 checkpoint records (more
when `--sessions` is higher), and the same byte budget bounds them. Extra
records hold payloads only, not execution state.
Exact live continuations reuse generated tokens. The server reports cached
and newly processed tokens separately; resuming from the checkpoint processes
the short suffix. System instructions, tool definitions and image identities
must match the retained prefix.

A restore into the session that wrote the checkpoint copies only the mutable
recurrent state, about 240 MB, and keeps the resident K/V rows in place; any
other session copies the full payload, because rows decoded through another
batch shape are not bit-identical. The model gates that choice on session
identity, an epoch that changes on reset or on a copying restore, and a
matching token prefix (`Executor::SnapshotInfo::reused_rows`). The gain is
measured in [BENCHMARKS.md](models/qwen3.8-flash-next/BENCHMARKS.md).

Qwen image identity is checked only for images consumed before each checkpoint.
Appending an image reuses the preceding text/image state in RAM or on disk;
changing, removing or moving an earlier image invalidates checkpoints after it.
New images get a checkpoint before assistant framing so later turns do not
encode or prefill them again.
With `preserve_thinking=false`, a new user turn removes reasoning from the
preceding tool cycle. Gufo retains the state before that cycle and processes
its changed suffix again.

`SIGINT` and `SIGTERM` cancel active requests and drain accepted disk writes
before exiting. `--cache-disk DIR` defaults to 8 GiB retained on disk.
`--cache-disk-staging-bytes 0` (the default) selects the smallest of 1 GiB, a
quarter of the retained snapshot budget, and the disk budget. This bounds queued
captures/writes and each disk read separately; it allocates nothing upfront.
Live model state and retained RAM snapshots have separate budgets.

The retained snapshot budget defaults to the room below 75% of total host
RAM, measured when loading finished (including cgroup limits): current usage
by other processes and what the loaded process already holds both count, so
the engine's whole host footprint stays inside 75% of total RAM. Set
`GUFO_CACHE_RAM_GB=<gigabytes>` before starting the server, or pass
`--cache-ram-gb <gigabytes>`, to hard-set a different budget; the option wins
over the environment. An explicit value is still bounded by that available
memory, and `0` keeps the automatic 75%.
When the stable boundary cannot fit, prefill retains one intermediate checkpoint
at the largest prefix below 90% of the budget, so a long session moves its reuse
point forward instead of pinning the oldest checkpoint. A disk store that can
stage the boundary makes that grid unnecessary: restoring the full boundary from
disk is cheaper than restoring a partial grid and prefilling the gap, so no grid
is captured then. It also keeps the boundary reachable in a live process, since a
snapshot hit short-circuits the disk lookup. At 120,859 prompt tokens with a
3 GiB tier and 3.5 GiB staging the boundary (3.2 GB) is restored from disk in
about 3.3 s at 0.70 GiB RSS; a second conversation in the same process restores
it too, in 3.25 s at 0.77 GiB, where v0.6.0 hit its grid first and took 14.10 s
at 3.54 GiB. The automatic 768 MiB staging limit refuses that boundary and
retains a 2.9 GB grid at 101,227 tokens: 3.54 GiB RSS and 13.7 s.
Snapshot boundaries larger than the budget are skipped without evicting the
retained prefix. The automatic staging limit still derives from the budget but stays
capped at 1 GiB; set `--cache-disk-staging-bytes` explicitly to stage a larger
checkpoint.

Sibling conversations that share a prefix learn it in RAM with no flag: when the
incoming prompt diverges from a retained conversation after 128 or more tokens,
prefill stops once at that divergence point and retains a checkpoint there
(`event=shared_checkpoint tier=ram`), so the third conversation with the same
system prompt restores it instead of prefilling it again. At most the four
longest divergence points are captured per request, and the disk tier persists
the same positions when `--cache-disk` is enabled. Each captured checkpoint
follows the snapshot accounting above, so refusals leave the request unaffected.

Snapshots that exceed either limit are skipped with their required size and
available budget logged; live conversation reuse remains available. Existing
files that exceed the current staging limit are preserved subject to disk LRU
eviction and can be reused after restarting with sufficient staging.
For Flash-Next/MTP at full 262K context, explicitly set
`--cache-disk-staging-bytes 8589934592` (8 GiB) if RAM permits.
Qwen27B at full context needs larger staging and `--cache-disk-bytes` limits;
use the required size reported in the skip log.

For a focused cancellation check, run
`python3 tools/serving/check-continuation.py --output /tmp/cache-check.json`
against a private server named `cache-test` on port 5815.
It checks interruption during reasoning and visible output, with and without
reasoning replay, greedy/seeded sampling, and explicit cache bypass. Use
`--tools --discard-assistant` to exercise interrupted agent tool turns; add
`--prefix-repetitions 5500` for a roughly 50K-token prefix.
For persistence, enable `--cache-disk` before the check, restart the same server,
and add `--restore /tmp/cache-check.json`.
Use `--image /path/to/image.png` for Qwen image conversations.
Add `--append-image` to introduce the image after a cached text turn, and
`--reasoning-effort high` to check a specific thinking effort.

`python3 tools/serving/agent-session.py --url http://127.0.0.1:5815` replays a
ten-turn tool-calling session instead, echoing each generated tool call back
like a coding client, and prints per-turn cached versus re-read prompt tokens,
first-token time and decode rate. Use it to check prompt reuse across turns;
see [the agent-session comparison](AGENT-SESSION.md).

For sustained concurrent load, `python3 tools/serving/serve-soak.py
http://127.0.0.1:5815 topics --secs 300 --streams 4` holds streaming
conversations and reports steady-state total tokens/s, and `... soak --secs
1800 --out soak.jsonl [--images]` adds random traffic with mid-stream
cancels, near-limit and over-long prompts and optional images while sampling
memory and flagging stuck streams. It exits 1 on any unexpected request
outcome. It reads per-session context from `/props`; `OPENAI_API_KEY` is sent
as the bearer when a server requires one. Adapted from basalt's
`tools/serve_soak.py` (MIT).
Each case continues for a third turn; repeat `--case NAME` to select only the
cases needed for a change.
The check requires exact snapshot and matched-history replay. It separately
reports equality to a fresh full prefill, whose different matrix shapes and
prefill/decode history can change rounding; that comparison is not silently
counted as an exact cache replay.

### Reasoning controls

`--think auto` uses the model's default. Qwen27B and Flash-Next match the
official Jinja: thinking enabled, `xhigh` effort, prior reasoning preserved.
Use `--think off` or `chat_template_kwargs.enable_thinking=false` for direct
answers. DeepSeek retains its chat-mode default. Quality comparisons must use
the same reasoning mode and effort.

`POST /v1/chat/completions` accepts top-level `reasoning_effort` (`off`,
`minimal`, `low`, `medium`, `high`, `xhigh`, or `max`) and Pi/llama.cpp-style
`chat_template_kwargs`:

```json
{
  "reasoning_effort": "high",
  "chat_template_kwargs": {
    "enable_thinking": true,
    "reasoning_effort": "high",
    "preserve_thinking": false
  }
}
```

Pi's native DeepSeek request shape is also accepted:

```json
{
  "thinking": {"type": "enabled"},
  "reasoning_effort": "high"
}
```

`thinking.type` accepts `enabled` or `disabled`. DeepSeek also accepts
`thinking_mode` (`thinking`, `chat`, or `auto`) in `chat_template_kwargs`.
Conflicting controls return `invalid_reasoning`. In template kwargs,
`enable_thinking=false` suppresses the configured effort, matching Qwen's
Jinja; a non-off top-level `reasoning_effort` explicitly enables reasoning.
Generated reasoning is returned as `reasoning_content` in ordinary and
streaming Chat Completions responses. Per-model effort mappings and history
policies are documented in the model cards under `docs/models/`.

The server uses compiled model-specific formatters and validates recognized
artifact template hashes during model loading. It does not accept custom Jinja
or claim to enforce a reasoning-token budget.

Diagnostic telemetry is limited to status, token counts, timing, and
cancellation state. It must not contain prompt text, model paths, machine
identity, request IDs, or token IDs.

Pass the supported GGUF or safetensors directory through `--model`, with the
matching projector or speculative sidecar where needed. Loaders validate
tensor inventory, dimensions, quantization and tokenizer metadata. Model
artifacts supply weights and metadata; executable kernels and templates are
compiled into Gufo. See [model cards](models/README.md) for concrete paths
and supported modes.

## Process and State Ownership

HTTP workers submit requests through `TextGenerationBackend`. The text
scheduler owns request state and serializes model execution. Model runners own
weights, tokenization, prefill/decode, speculative verification and complete
cache snapshots. HTTP handlers do not implement model kernels.

## Endpoint Set

### Text endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/v1/models` | List loaded model aliases and capabilities |
| `POST` | `/v1/responses` | Text, optional SSE streaming |
| `POST` | `/v1/chat/completions` | Main chat, streaming, image and tool API |
| `POST` | `/v1/chat/completions/input_tokens` | Count Chat Completions prompt tokens without generating |
| `POST` | `/v1/responses/input_tokens` | Count Responses prompt tokens without generating |
| `POST` | `/v1/messages/count_tokens` | Count Messages prompt tokens without generating |
| `POST` | `/v1/completions` | Optional legacy text completion adapter |
| `GET` | `/health` | Process liveness (aliases: `/v1/health`, `/healthz`) |
| `GET` | `/ready` | Model and backend readiness (aliases: `/v1/ready`, `/readyz`) |
| `GET` | `/metrics` | Prometheus-format operational metrics (text LLM serving only) |

### Other model services

| Method | Path | Condition |
| --- | --- | --- |
| `POST` | `/v1/embeddings` | Not implemented (501) |
| `POST` | `/v1/audio/transcriptions` | An STT implementation is compiled and loaded |
| `POST` | `/v1/audio/speech` | A TTS implementation is compiled and loaded |
| `POST` | `/v1/images/generations` | Qwen-Image-2.1 image serving is configured |
| `POST` | `/v1/images/edits` | Qwen-Image-2.1 image serving is configured |
| `POST` | `/v1/videos` | A validated operator-supplied MiniMax H3 checkpoint is configured |
| `GET` | `/v1/videos/{id}` | MiniMax H3 video serving is configured |
| `GET` | `/v1/videos/{id}/content` | The requested MiniMax H3 job completed |
| `DELETE` | `/v1/videos/{id}` | MiniMax H3 video serving is configured |

Use `gufo serve image --model SNAPSHOT_DIR` for
[Qwen-Image-2.1](models/qwen-image-2.1/README.md). Generation accepts JSON;
editing accepts multipart PNG/JPEG references. Both return base64 PNG data
and work through llama-swap's image routes.

Qwen3-TTS serving is enabled with a dedicated model process. All three 12Hz
1.7B variants are supported; the variant is detected from the checkpoint's
`tts_model_type` and determines both the advertised model id and the request
fields that are required:

```sh
./result/bin/gufo serve --port 8080 tts \
  --model /persist/models/audio/Qwen3-TTS-12Hz-1.7B-CustomVoice
```

Start ASR separately with `gufo serve asr --model DIR`. Both speech
commands accept `--model`, `--context`, and `--served-model-name`, plus the
shared HTTP options. Context defaults are 4096 for TTS and 1024 per chunk
for ASR. Route separate model processes through llama-swap when one public
API URL should offer both synthesis and transcription.

| Variant | Model id | Voices | Additional required fields |
| --- | --- | --- | --- |
| CustomVoice | `qwen3-tts-12hz-1.7b-customvoice` | `talker_config.spk_id` names | `voice` |
| VoiceDesign | `qwen3-tts-12hz-1.7b-voice-design` | `voice-design` | `instructions` |
| Base | `qwen3-tts-12hz-1.7b-base` | `voice-clone` | `reference_audio`, plus `reference_text` unless `voice_clone_mode` is `speaker_embedding_only` |

`GET /v1/audio/voices` lists the advertised voices. CustomVoice exposes the
speaker names in `talker_config.spk_id`, while VoiceDesign and Base expose a
single placeholder name because their timbre comes from `instructions` or
`reference_audio` per request.

A Base checkpoint can additionally advertise operator-registered named voices,
so clients select a speaker by name instead of uploading a reference clip on
every request:

```sh
./result/bin/gufo serve tts \
  --model /persist/models/audio/Qwen3-TTS-12Hz-1.7B-Base \
  --voice narrator_eng=/persist/models/audio/clear-english-voice.wav \
  --voice narrator_ita=/persist/models/audio/clear-italian-voice.wav
```

`--voice NAME=PATH` is repeatable. The reference transcript comes from
`--voice-text NAME=<transcript or path>`, which is also repeatable and may
appear before or after its matching `--voice`:

```sh
./result/bin/gufo serve tts \
  --model /persist/models/audio/Qwen3-TTS-12Hz-1.7B-Base \
  --voice narrator_ita=/persist/models/audio/clear-italian-voice.wav \
  --voice-text "narrator_ita=Questo racconto e' cresciuto..." \
  --voice narrator_eng=/persist/models/audio/clear-english-voice.wav \
  --voice-text narrator_eng=/persist/models/audio/clear-english-voice.txt
```

A `--voice-text` value that names an existing file is read for its contents;
anything else is used as the transcript itself. Resolution order is
`--voice-text`, then a `.txt` sidecar beside the WAV
(`clear-english-voice.txt` for the example above), and with neither the preset
falls back to `speaker_embedding_only` cloning, which needs no transcript.

`--voice-lang NAME=LANGUAGE` binds a language to a voice. It supplies the
default when a request omits `language`, so a caller naming an Italian voice
does not have to repeat it -- without this the request would fall back to the
global `english` default and synthesize the voice in the wrong language. An
explicit request `language` still wins, so a voice can be driven in another
language deliberately.

A transcript that does not match its reference audio is worse than no
transcript: synthesis runs to the `max_new_tokens` cap, so a short input can
return several minutes of unusable audio. Preset names join
`voice-clone` in `/v1/audio/voices`, and a request naming a preset must not
also send `reference_audio`, `reference_text`, or `voice_clone_mode` --- the
preset already supplies them. Presets require a Base checkpoint; CustomVoice
selects a trained embedding and VoiceDesign is driven by `instructions`, so
neither has anything to apply them to.

`POST /v1/audio/speech` accepts `model`, `input`, `voice`, `response_format`,
`speed`, `language`, `instructions`, `seed`, `max_new_tokens`, `greedy`,
`stream_format`, talker `temperature`/`top_k`/`top_p`/`repetition_penalty`, and
predictor `subtalker_dosample`/`subtalker_temperature`/`subtalker_top_k`/`subtalker_top_p`.
Base additionally accepts `reference_audio`, `reference_text`, `voice_clone_mode`.
Unknown fields are rejected. `response_format` supports buffered `wav` and
streaming `pcm`; `stream_format: "sse"` emits OpenAI audio events with base64
PCM. `speed` supports `1.0` only; input is capped at 16384 UTF-8 bytes and
`max_new_tokens` at 8192 (default 3000). Output is 24 kHz mono 16-bit PCM.

`GET /v1/audio/speech/stream` upgrades to the vLLM-Omni incremental-text
WebSocket protocol. [TTS streaming examples](models/qwen3-tts/README.md#sampling-and-streaming)
cover per-session configuration, audio events and optional sentence/clause
segmentation. Output streaming does not change model prompt construction.
HTTP/1.1 streams use chunked transfer encoding; failed generation omits the
terminal chunk so clients can detect truncated audio. SSE also reports an error
event, while WebSocket speech reports an error without `audio.done`.

Qwen3-ASR serving uses its own model process:

```sh
./result/bin/gufo serve asr \
  --model /var/llms/huggingface/hub/models--Qwen--Qwen3-ASR-1.7B/snapshots/<revision>
```

`POST /v1/audio/transcriptions` accepts OpenAI-compatible multipart fields
`file`, `model`, `language`, `prompt`, `response_format`, `temperature`, and
`max_tokens`, and `stream`. The native route is deterministic (`temperature=0`)
and supports `json`, `text`, and `verbose_json`. `stream=true` with JSON emits
OpenAI transcript delta/done events. Long uploads are split within model
capacity; `max_tokens` applies per chunk. Timestamp requests are rejected.

`GET /v1/realtime?intent=transcription` upgrades to OpenAI's manual-commit
transcription WebSocket interface. [ASR streaming examples](models/qwen3-asr/README.md#streaming)
describe PCM format, append/commit/clear, event IDs and limits. WebSockets use
the same bearer authentication and connection limits as HTTP. Messages are
bounded to 4 MiB, queued input to 8 MiB/128 messages, and unconsumed output to
a five-second socket timeout. Native generation observes close/disconnect;
no per-server streaming flag or extra model is required.

The MiniMax H3 subset follows the asynchronous OpenAI-style video resource
shape and is versioned independently as `gufo.video-api.v1`. Its supported
fields, frozen presets, queue behavior, and deliberate conditioning
omissions are documented in the [H3 upstream contract](models/minimax-h3/QUALITY.md).
Create requests accept both `application/json` and OpenAI-client-compatible
`multipart/form-data`; duplicate form fields, malformed boundaries, unsupported
media types, and reference-image parts fail explicitly.
H3 accepts `seconds` as a JSON number or string (including multipart), at
`512x512` or `1344x768`. Durations from 5 seconds are converted to 24-fps frames
and rounded up to the official VAE grid (`17n + 5`), within upstream's
15-second ceiling: 5 → 124 frames, 10 → 243, 14 → 345. The maximum is
`14.375` seconds (345 frames); `15` would round to 362 frames and is rejected,
as upstream does. An explicit `gufo.frames` must match the aligned duration.
The one-second/22-frame diagnostic extension remains available.
The encoder accepts at most 4,096 tokens after tokenization and normalization.
There is no 4,096-byte prompt limit. HTTP request bodies remain bounded by
`--max-request-bytes`; token-limit violations fail the asynchronous job before
prompt-encoder weights or activations are allocated.
The bounded worker retains prompt text only in volatile queued or active
request memory, persists only its SHA-256 digest, and wipes both source and
active string storage after transfer and completion. Completed MP4s are probed
for H.264/AAC codec, geometry, rates, duration, and A/V synchronization before
atomic publication.

## Internal Request Model

Text endpoints use `ChatRequest` and `SamplingConfig` at the
[backend boundary](../src/cli/serve/text_generation_backend.hpp).
Chat messages retain roles, reasoning, tool calls and image content until the
model's tokenizer and template turn them into model input. The scheduler owns
request limits, cancellation, cache accounting and completion state.

## Responses API Subset

`POST /v1/responses` accepts `model`, `input` as text or text-message arrays,
`instructions`, `max_output_tokens`, `stream`, and the shared sampling controls.
Clients supply the complete conversation, including prior Gufo `output` items
when retaining reasoning. `store` and `background` must be false
when present. Images, tools, structured output, server-side conversations and
`previous_response_id` are rejected on this route. Use Chat Completions for images
and tools.

Responses report `incomplete` with reason `max_output_tokens` when generation
hits its limit. Otherwise they report `completed`. `stream: true` sends typed
SSE events with consecutive `sequence_number` values: lifecycle, output items,
text/reasoning deltas and terminal status. Local reasoning is exposed as
`reasoning` items with `summary_text`; visible answers use `output_text`.
Disconnects cancel generation through the same scheduler as Chat Completions.

The official [OpenAI Python SDK](https://github.com/openai/openai-python) is
included in `nix develop`. Use the model name from `/v1/models`
(for example, `qwen` with `--served-model-name qwen`):

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
for event in client.responses.create(
    model="qwen", input="Hello", store=False, stream=True
):
    if event.type == "response.output_text.delta":
        print(event.delta, end="", flush=True)
    elif event.type == "response.failed":
        raise RuntimeError(event.response.error.message)
```

The other compatibility routes are deliberately limited:

| Route | Supported request | Output limit |
| --- | --- | --- |
| `/v1/completions` | One prompt string, one non-streaming completion | `max_tokens` |
| `/v1/messages` | Text messages and optional text system instructions | `max_tokens` |
| `/completion` | One prompt string, non-streaming completion | `n_predict` |

All four routes validate the loaded model, positive integer limits and shared
sampling controls. The three routes above reject streaming; all reject multiple
candidates. Responses and Messages honor the server's thinking defaults.
Native Messages rejects tools, `thinking`, and `output_config`; use Chat
Completions for tool/reasoning controls. Completions routes accept `stop`;
Messages accepts `stop_sequences`. Responses has no stop-sequence field.
The token-count routes accept the same request body, template, tools, images
and model selection as their generation endpoints, and return the complete
prompt token count without scheduling inference or updating caches, metrics or
generation state. They may count prompts larger than the execution context.
Chat Completions and Responses accept `stream: true` and still return JSON
`{"object":"response.input_tokens","input_tokens":N}`; Messages returns
`{"input_tokens":N}`. `/infill` returns 501: suffix-conditioned infill is not
implemented.

## Chat Completions Adapter

`POST /v1/chat/completions` accepts the common compatibility subset:

- `model`
- `messages`
- `max_tokens` or `max_completion_tokens`
- `temperature`
- `top_p`
- `seed`
- `stop`: null, one string, or an array of up to four strings
- `stream`
- `stream_options.include_usage`
- `tools` and `tool_choice` when supported. Function tools accept the nested
  Chat Completions shape and the flat Responses-style `{type,name,parameters}`
  shape. Missing or null `parameters` become `{}`. `parametersJsonSchema` is
  accepted as an alias for `parameters`. Flat definitions retain all function
  fields, including `strict`. A function name holds 1-64 printable ASCII
  characters and may use any of them except a space, `<`, `>`, `"` and `\`,
  which frame a rendered call; dotted and namespaced names such as
  `github.create_issue` are accepted. OpenAI itself documents a narrower set
  for this field, so a name outside `[A-Za-z0-9_-]` is portable to gufo but not
  to every OpenAI-compatible service. The same name rule applies to an
  assistant `tool_calls` entry that replays a call. Unsupported tool types,
  malformed entries, unrenderable declared names and non-object parameters
  return 400 `invalid_tools` before generation; because messages parse first,
  an unrenderable name in a replayed call returns 400 `invalid_messages`.
- shared top-k, min-p, repeat, frequency and presence sampling controls

Streaming objects use `chat.completion.chunk` and end with the compatibility
sentinel expected by common clients.

The adapter must not implement a second inference path. It converts messages
into the same prompt and sampling structures used by `/v1/responses`.

Frequency and presence penalties count every committed token generated in the
current request, excluding its prompt. Repetition penalties use `repeat_last_n`
and may include prompt tokens. Setting that window to zero disables only the
repetition penalty. Speculative rejection discards tentative counts; seeded
sampling replay retains independent request histories.

API ranges: temperature `[0, 2]`, top-p/min-p `[0, 1]`, frequency/presence
penalties `[-2, 2]`. Top-p zero keeps the highest-probability token (or
`min_keep` tokens). Setting temperature to zero retains configured penalties;
omitted controls keep their model/CLI defaults.

Tool calls are emitted only for declared functions when `tool_choice` allows
calling tools. An unmet `required` choice returns `tool_choice_unsatisfied`
(HTTP 502, or an SSE error after streaming starts), unless a requested stop
sequence interrupted generation first.

Stop sequences match accepted output bytes, including reasoning and tool
markup, before streaming or response parsing. Partial prefixes are buffered;
matched sequences and subsequent text are excluded. OpenAI reports
`finish_reason: "stop"`; Messages reports `stop_reason: "stop_sequence"` and
the matched `stop_sequence`. EOS and length limits flush unmatched prefixes.
Interrupted tool calls are omitted; complete preceding calls are retained.
Usage includes the token completing the match. Each request has independent
matching state, including speculative batches; caches retain only correctly
labelled executed model state. Stops must be nonempty, at most 4 KiB each and
16 KiB combined. Messages allows up to 64 sequences.

Nullable Chat Completions defaults retain server settings, including sampling
and token limits. `logprobs: false`, empty `logit_bias`,
`response_format: {"type":"text"}` and `modalities: ["text"]` are accepted.
Actual log probabilities, token biases, structured outputs and audio output
remain unsupported and return explicit errors.

Admission groups text requests by the socket peer's IP address across chat and
compatibility endpoints. Caller-provided identity headers do not affect quotas;
clients behind the same proxy or NAT share a peer quota.

## Model Discovery

`GET /v1/models` lists the configured text model and ready audio/video
services. Entries provide `id`, `object`, `created` and `owned_by`; audio/video
entries also describe their capability. Send the returned model ID in requests.
Text requests naming another model return 404.

## Errors

Return an OpenAI-style error object:

```json
{
  "error": {
    "message": "Unsupported field: logprobs",
    "type": "invalid_request_error",
    "param": "logprobs",
    "code": "unsupported_parameter"
  }
}
```

Use appropriate HTTP status codes:

- `400` invalid request or unsupported field
- `401` missing or invalid configured bearer token
- `404` unknown model or endpoint object
- `409` incompatible session state
- `413` request or prompt too large
- `429` admission queue full or rate limit exceeded
- `499` internally recorded client cancellation
- `500` internal failure
- `503` model or backend unavailable

Generation stops at the request budget or context capacity and reports a
length finish reason when either limit is reached.

## Authentication and Exposure

The server binds to `127.0.0.1` by default. Set `--api-key` to require:

```text
Authorization: Bearer <local-token>
```

Authentication covers every route, including health, metrics, audio, and video.
CORS preflight (`OPTIONS`) does not require credentials. Select the listen
address with `--host`; it must be an IPv4 address. TLS termination belongs in
a reverse proxy.

Request bodies, prompts, generated text and credentials are not logged.

Tool definitions and generated tool calls are treated as data. `gufo`
never executes tools, shell commands, URLs, or generated code.

The HTTP transport currently uses a wildcard CORS origin and the same listener
and API key for inference and metrics.

`gufo eval` and `tools/serving/gufo-serving-bench.py` send `OPENAI_API_KEY`
as the bearer credential when it is set.

## Lifecycle and limits

The HTTP transport bounds connection count and request-body size. The scheduler
bounds admission and output buffering and propagates client cancellation to
model runners. An in-flight GPU operation may finish before its request retires:
cancellation is polled at the top of each model layer, so a streaming request
whose socket closes retires in about 8 ms mid-decode and 137 ms mid-prefill
(measured on gfx1151). A client that stops reading but keeps the socket open has
not cancelled anything - that request runs to `max_tokens`. The request log
distinguishes them: `finish=cancelled` marks a cancelled turn and
`outcome=disconnected` the socket whose peer went away.
See [CLI.md](CLI.md) for supported configuration flags.

Cancellation retains the last successfully executed conversation frontier and
the immutable prompt snapshot. It does not execute a selected but unfinished
token to populate the cache. A failed model operation invalidates its mutable
state; the prompt snapshot remains available for safe replay. Image identity,
positions and speculative state participate in restoration and cache isolation.

`GET /health` reports process liveness. `GET /ready` returns 503 until a model
service is ready, then reports `status` and the active model. It does not expose
a GPU health matrix. Model replacement and persistent Responses conversations
are not implemented; flags a running server can change are listed under
[Runtime configuration](#runtime-configuration).

## Runtime configuration

`GET /admin/config` reports the flags the running server can change without a
restart. `POST /admin/config` takes a JSON object of flag names to values and
answers `{"applied": [...], "rejected": [{"flag": ..., "reason": ...}]}`. A
rejected flag keeps its value; every other member of the same request still
applies.

Runtime flags: `served-model-name`, `max-tokens`, the sampling defaults
(`temperature`, `top-k`, `top-p`, `min-p`, `min-keep`, `seed`,
`repeat-penalty`, `repeat-last-n`, `frequency-penalty`, `presence-penalty`),
the reasoning defaults (`think`, `reasoning-effort`, `preserve-thinking`), the
scheduler limits (`max-pending`, `max-pending-per-client`, `max-output-bytes`,
`max-buffered-output-bytes`, `max-buffered-output-total`,
`request-timeout-ms`), `cache-ram-gb` (0 restores the automatic budget),
`cache-disk-bytes` and `cache-disk-staging-bytes` (only with `--cache-disk`),
`max-connections`, `max-request-bytes`, and `api-key`. The key is write-only;
reads report whether one is set.

`cache-ram-gb` is re-read at every snapshot admission, so it works on a running
server with snapshots already retained: a lower value evicts the oldest
checkpoints until the pool fits, a higher one admits bigger captures, and the
reclaim lands as traffic continues rather than at the instant of the POST. The
value is still bounded by the host memory available at that moment, so it can
shrink the pool but never promise more than the box has.

Everything else is bound at load time: model artifacts, `--context`,
`--sessions`, speculative decoding, `--prefill-batch`, `--host`, `--port`, and
the `--cache-disk` directory. Posting one of those is rejected so the client
restarts the process. Weights are memory-mapped and the page cache stays warm,
so the relaunch does not read the model from disk again.

Limits apply to requests submitted after the update; queued requests keep what
they were admitted with. Lowering a disk budget evicts snapshots immediately.

## Metrics

`/metrics` exposes total prompt/generated tokens and the latest prompt/decode
speeds. `Server-Timing`, generation `timings`, and Chat Completions
`usage.gufo` provide request-level measurements. The legacy KV-utilization
metric and `/slots` metadata are placeholders; do not use them for
capacity or admission decisions.

`GET /props` reports what a text server runs, in llama-server's shape, so
llama-server tooling can record which model, build and settings answered it.
`?model=` is accepted and not required. `model_alias` is the served model
name, `model_path` is `--model`, `build_info`
the version and revision `gufo --version` prints, `total_slots` the
`--sessions` count, `default_generation_settings.n_ctx` the per-session context
and `default_generation_settings.params` the sampling a request without
sampling fields gets, with `n_predict` and `max_tokens` -1 when no default
limit is set. `modalities.vision` is true only when a vision encoder
loaded. Fields the server cannot report are omitted rather than sent as zero.

Streaming terminal chunks always include llama.cpp-compatible `timings`, even
without `stream_options.include_usage`. `prompt_n` counts newly processed
tokens; `cache_n` counts reused tokens. llama-swap uses these fields on every
turn. Gufo-specific details stay in `usage.gufo`.

TODO: real slot/KV metrics, drain-before-exit administration, and automatic
recovery after device reset or suspend/resume.

## Troubleshooting logs

Server lifecycle and request logs go to stderr. Each request gets an
`X-Request-ID` response header matching its `request=rN` log entries. Inference
requests log receipt and completion; streaming completion is logged after the
stream ends. Successful health/metrics and video-status polls are quiet.

Text completion logs include stop/length/cancellation, queue and first-token
latency, prefill/decode speed, execution width, memory/disk cache hits and reused
tokens, plus accepted/proposed drafts and acceptance percentage. These metrics
are logged even when a streaming client does not request a usage chunk.
Errors include a stable error code; disconnects and stream failures are marked.
On a cache miss, `cache_miss_reason` distinguishes a missing checkpoint, changed
token prefix, changed image input, and explicit cache bypass. Common-prefix and
nearest-checkpoint token counts report token agreement even when image
identity differs; matching image-placeholder tokens do not imply matching
pixels. Prompt text is not logged. Adding tools or editing system/developer
instructions near the beginning invalidates the later state: keep those inputs
stable during an agent conversation. A disconnected SSE stream may never
deliver its terminal usage chunk; proxy counters can then show zero despite
generated tokens.
The server's cancellation log retains the actual token counts.

Routine cache replacement is quiet; failed captures, disk corruption and cache
capacity refusals produce warnings. Cache capacity is a budget, not allocated
memory.

Loading logs report elapsed time, model, context and session capacity,
speculative mode and memory. `rss_mib` is process resident memory;
`host_available_mib` is available system memory. At load completion,
`gpu_device_used_mib` is device-wide HIP usage. These overlap on unified memory
and must not be added together.
With disk caching enabled, `phase=artifact_identity` identifies full-file
SHA-256 work. Digests are cached against the open file's identity, size and
modification/change timestamps; unchanged artifacts avoid another scan.
Startup qualification measures process launch through first prefill and first
token, including work deferred until the first request.

Audio summaries include model, duration and generation/transcription timings.
Video requests log a job ID linking queue, start, throttled phase progress and
completion/failure events. Video startup validates inventory; weights load
lazily in the worker. Control characters are escaped in log lines.

## Focused checks

- `json_test`: number precision, Unicode escapes, malformed input and depth limits.
- `http_server_test`: transport framing, authentication, compatibility validation,
  sampling forwarding, request logs and streaming failures without loading a model.
- `openai_chat_test`: chat parsing, streaming, images, tools and sampling controls.
- `serve_cli_test`: executable help, argument wiring and rejected configurations.
- Per-model serving tests: greedy/sampled decoding, batching, cache reuse and
  cancellation. Use the affected model's benchmark README for commands and limits.

For session-boundary changes, also run a six-turn conversation: remember a fact,
force one token-limit stop, recall the fact, update it and recall the update.
Compare greedy AR/speculative token traces and repeat each sampled mode with the
same seed. Mix EOS and token-limit stops rather than testing only fixed-length
generation. This is a session/replay check, not a capability or distribution test.

2026-09-19: six-turn greedy AR/speculative traces matched for DS4/DSpark,
Flash-Next/MTP and Qwen27B Q4/Q8 with the Q4 DFlash2 draft. Speculative runs
repeated exactly at temperature 0.6, seed 7, with a 32-token turn limit.
Two simultaneous Qwen27B Q4/DFlash2 HTTP conversations also retained independent
facts through six turns, with streaming and memory-cache reuse.

DSpark's short boundary check is available without the complete serving suite:

```sh
# Set GUFO_DEEPSEEK_V4_FLASH_MODEL and GUFO_DEEPSEEK_V4_FLASH_DSPARK_MODEL first.
nix develop -c build/gpu-test/tests/models/deepseek_v4_flash/ds4_serving_test --dspark-eos
```
