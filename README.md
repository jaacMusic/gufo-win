# Gufo-win: the Strix Halo inference engine

<p align="center">
  <img src="assets/gufo-logo.jpg" alt="Gufo logo" width="180">
</p>

Gufo-win is jaacMusic's Windows port of
[Gufo](https://github.com/gufo-org/gufo), a local inference engine built for
AMD Strix Halo: Ryzen AI MAX+ 395 with Radeon 8060S (`gfx1151`) and up to
128 GiB of unified memory. It builds and runs natively on Windows 11 x64
against AMD's TheRock ROCm — no WSL, no containers — and ships as a prebuilt
zip you unpack and run. Port details live in
[docs/WINDOWS.md](docs/WINDOWS.md).

**Three models are confirmed and measured on this hardware:**
Qwen3.8-Flash-Next (text and images), Qwen4-35B-A3B (text) and
Muse-Glimmer-1.5-30B (text). Flash-Next and Qwen4 run adaptive MTP
speculative decoding; Muse-Glimmer runs DFlash2. The launcher also serves
Qwen3.8-27B, Qwen3.6-35B-A3B and Agnes-3.1-Flash (text and images). Everything
else is documented under [docs/models](docs/models/README.md) but not
validated here.

## Headline results

Every number below comes from this machine: Windows 11, AMD Strix Halo
`gfx1151`, 128 GB unified memory with a 96 GB dedicated carve, greedy, direct
`gufo bench` unless noted.

### Qwen4 35B-A3B

Retained baseline (2026-12-27, release binary, `-p 2048 -n 128 -r 2`, greedy,
two-shard `UD-Q4_K_XL` with the `Q5_K` MTP sidecar):

| Arm | Prefill 2048 (tok/s) | Decode 128 (tok/s) | Load |
| --- | ---: | ---: | ---: |
| MTP | 2,969.6 ± 7.0 | 94.9 ± 0.5 | 10.7 s |
| AR | 3,073.7 ± 5.2 | 63.1 ± 0.3 | 10.5 s |

MTP decode gained +19% in the December frontier round. Drafters also route at
runtime (v0.11.0): with MTP and DFlash2 both resident, `--speculative timed`
times the two on real traffic, locks the cheaper one per text and re-measures
when the locked side slips. Greedy bench on the release binary:

| | MTP | DFlash2 | timed |
| ---: | ---: | ---: | ---: |
| depth 0 | 96.7 ± 0.5 | 96.1 ± 0.5 | 96.5 |
| depth 4096 | 174.2 | 190.9 | **186.3** |

DFlash2 leads MTP by 8.5–9.6% at depth and the timed router captures it
(+7.0% over MTP at 4096). Under sampled console serving it reaches 84.8 tok/s
on a 4,718-token prose prompt against MTP-only's 54.2 (+56%), and its
arbitration watchdog recovers a stale lock from 46.4 to 57.9 tok/s (+27.6%)
with greedy output token-identical. Caveat: repeated-filler depth inflates
absolute speculative acceptance (the filler, not the model), so only
cross-arm comparisons are decision-grade. AR decode across context depth
(`UD-Q4_K_M`, December 2026): 61.6 → 58.6 → 54.8 tok/s at 0 / 8,192 /
32,768, prefill 2,743 → 1,809.

### Qwen3.8 Flash-Next

Long-context sweep, 8K to 256K (November 8, 2026) — the last one taken on this
model, and not re-run on the current binary:

| Context | Prefill (tok/s) | AR decode (tok/s) | MTP decode (tok/s) | MTP accepted |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 1,695 | 32.6 | 51.6 | 66% |
| 32,768 | 1,642 | 32.2 | 99.4 | 100% |
| 131,072 | 1,579 | 29.5 | 94.6 | 100% |
| 262,144 | 1,508 | 27.4 | 89.4 | 100% |

256K keeps the ~89 GiB model and state inside the 96 GB carve, so it decodes
at full speed. The MTP column is an upper bound: the bench prompt repeats a
20-token pattern and from 32K the model repeats it verbatim. Realistic
mixed-prompt MTP decode at depth is **28–35 tok/s**, and the AR column is the
no-speculation reference. Error bars and settings:
[context sweep](docs/models/qwen3.8-flash-next/bench-context.html).

December work is measured separately: warm follow-up turns fell from
291–320 ms to 131–157 ms, and the draft head now screens through a resident
Q2_K proxy ([release notes](release-0.8.0-notes.md)).

### Against the stock upstream release

Same files and the same `gufo bench` calls as the stock `gufo` 0.24.0 release
binary, greedy, 32-token budget, three repetitions, one process per mode, NPU
off (October 27, 2026; AR cells remeasured October 31):

| Depth | Mode | Gufo-win pp | upstream pp | Gufo-win tg | upstream tg | Gain tg |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | AR | 1,669.74 | 1,663.39 | 35.54 | 27.55 | **+29.0%** |
| 16,384 | AR | 1,500.88 | 1,451.50 | 31.86 | 27.90 | **+14.2%** |
| 32,768 | AR | 1,457.91 | 1,431.52 | 32.28 | 27.79 | **+16.2%** |
| 0 | MTP | 1,655.92 | 1,618.86 | 51.48 | 30.67 | **+67.9%** |
| 16,384 | MTP | 1,466.45 | 1,406.66 | 87.29 | 85.01 | **+2.7%** |
| 32,768 | MTP | 1,437.28 | 1,380.76 | 85.70 | 85.12 | **+0.7%** |

Prefill runs 0.4–3.4% ahead and model loading stays within 1%. Decode gains
14–29% without speculation and 68% at depth 0 with MTP; from 16K both
binaries copy the repeated prompt at 85–87 tok/s, so those two MTP cells
measure copy speed rather than drafting. The short budget keeps both binaries
on the same greedy prefix.

## Models

### Qwen3.8 Flash-Next

| Model | Inference modes | Hugging Face weights |
| --- | --- | --- |
| Qwen3.8 Flash-Next | Q4, images, AR, MTP | Unsloth [Q4_K_XL](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/d96201194f103c906994f283f504209dc8d2a10c/UD-Q4_K_XL) · [MTP Q8_0](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/blob/d96201194f103c906994f283f504209dc8d2a10c/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf) |

A hybrid recurrent/QSA mixture-of-experts text and image model. Point the
server at the first `UD-Q4_K_XL` shard and the loader discovers the rest; the
MTP sidecar enables adaptive speculative decoding (default on, up to 7 draft
tokens) and `mmproj-BF16.gguf` adds image input. Native context is 262,144
(YaRN extension unsupported); `start.cmd` serves 131,072 by default and sizes
the context to your carve. The server is ready when the log shows
`event=load_completed`.

The 103.7 GiB checkpoint keeps ~76.9 GiB resident and streams its ~26.8 GiB
n-gram table from disk: about 30 s to load with a 96 GB carve. A 64 GB carve
works but loads roughly 10× slower and reads weights beyond the carve 6–22%
slower. Windows decode is bit-identical to the Linux path at all 4,418 logged
positions and a little faster on every prompt class measured (prose 34.5 vs
32.0, code 37.2 vs 34.3, reasoning 48.3 vs 44.1 tok/s).

`start.cmd` enables the three decoding options that pay for themselves —
`--mtp-policy survival`, `--mtp-draft-vocab latin` and `--prompt-lookup`
(+4.9%, +8.7% and +10%/+23% measured). Served rates differ from the direct
numbers above because `start.cmd` also samples at temperature 1.0, which
`gufo bench` cannot set; measure those over HTTP with
`tools/serving/gufo-serving-bench.py`.

Reproduce the sweep yourself (one benchmark process at a time; the 96 GB
carve fits a single Q4 instance):

```powershell
powershell -ExecutionPolicy Bypass -File tools\windows\bench-flash-next-context.ps1
```

Guides: [model](docs/models/qwen3.8-flash-next/README.md) ·
[benchmarks](docs/models/qwen3.8-flash-next/BENCHMARKS.md) ·
[quality](docs/models/qwen3.8-flash-next/QUALITY.md).

### Qwen4 35B-A3B

| Model | Inference modes | Hugging Face weights |
| --- | --- | --- |
| Qwen4 35B-A3B | Q4, AR, MTP, DFlash2, timed | Unsloth [UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_XL) (two shards) · [MTP Q5_K](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/MTP) · DFlash2 [Q4_K_M / Q8_0](https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF) |

A hybrid recurrent (GDN) / QSA mixture-of-experts text model on the same
`qwen4exp` executor as Flash-Next: 40 trunk layers (30 linear, 10 full
attention), 256 experts with 8 active, 34.1 GiB across the two `UD-Q4_K_XL`
shards plus the MTP sidecar and an optional DFlash2 drafter. Point the server
at the first shard. The GGUF advertises a 1,048,576-token context; 262,144 is
the verified launch and longer contexts were not tested. One-shot fetchers
live at the repo root: `fetch-qwen4-35b-ud-q4_k_xl.ps1` and
`fetch-qwen4-35b-dflash2.ps1`.

NPU prefill stays off for this model: its K=2048 rows pad to the pinned 2560
kernel, so even two slices do not beat the GPU. Looped recurrent depth is
available through `--loop-adapter` and `--loop-passes`
([docs/LOOP-ADAPTER.md](docs/LOOP-ADAPTER.md),
[docs/LOOP4-HC.md](docs/LOOP4-HC.md)). Not validated here: long-context and
1M-token stress, an independent logit or quality comparison, and tool calling.

Guides: [model](docs/models/qwen4-35b-a3b/README.md) ·
[benchmarks](docs/models/qwen4-35b-a3b/BENCHMARKS.md).

### Agnes-3.1-Flash

| Model | Inference modes | Hugging Face weights |
| --- | --- | --- |
| Agnes-3.1-Flash | Q4, images, AR | Preyazz [Q4_K_M + mmproj](https://huggingface.co/Preyazz/Agnes-3.1-Flash-GGUF) |

A hybrid recurrent/QSA mixture-of-experts text and image model on the same
`qwen4exp` executor as Qwen4-35B-A3B, with 48 trunk layers and a single-file
Q4_K_M checkpoint plus an optional BF16 vision projector. It has no separate
MTP sidecar, so it decodes autoregressively. Guide:
[docs/models/agnes-3.1-flash/README.md](docs/models/agnes-3.1-flash/README.md).

### Muse-Glimmer-1.5-30B

| Model | Inference modes | Hugging Face weights |
| --- | --- | --- |
| Muse-Glimmer-1.5-30B | Q4, AR, DFlash2 | [INT4 Q4_K trunk + DFlash-2 sidecar](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) |

A dense 30B (52 layers, gated attention, QK-norm), not a mixture of experts.
The 14.61 GiB INT4 Q4_K trunk with its DFlash-2 INT4 sidecar (15 drafts) is
the measured config, and DFlash2 is the only speculative backend it serves.
Medians of three exclusive rounds, greedy output SHA-gated 4/4:

| Cell | Decode (tok/s) |
| --- | ---: |
| decode-greedy 256 | 24.0 |
| effort-low 512 | 45.5 |
| effort-xhigh 512 | 38.4 |

Cold prefill is ~400–412 tok/s and unchanged by the decode work; the
continuation cache makes a warm turn's TTFT 28–39 ms against 397 ms cold
(~14×). Quality note: the INT4 pair reproduces 96.59% of QAT-exact greedy
tokens; the `UD-Q4_K_XL` + Q8_0 drafter pair is the quality alternative
(99.90%) and measured slower in every cell.

Guides: [benchmarks](docs/models/muse-glimmer/BENCHMARKS.md) ·
[quality](docs/models/muse-glimmer/QUALITY.md).

### Not validated on Windows

Runs in the codebase but is untested or unqualified here:

- DeepSeek V4 Flash and the ASR / TTS / video / image-generation pipelines
  ([docs/models](docs/models/README.md)).
- The `UD-IQ4_XS` quantization: it loads, but its expert paths are unqualified
  (known small re-rounding of the Q6_K heads).
- Upstream unquantized-model and GGUF-conversion parity.

Every Flash-Next operator suite passes and 86/92 CPU-labelled tests pass;
Linux-only Python dev tools are not ported, and newer TheRock clang versions
can round fused kernels differently
([docs/WINDOWS.md](docs/WINDOWS.md): port internals, memory and test notes).

## Quickstart

1. **Reserve dedicated GPU memory** (AMD Software > Performance > Tuning >
   Variable Graphics Memory): **96 GB** runs Qwen3.8-Flash-Next at the full
   256K context and decode speed.
2. **Download and unpack** the newest `gufo-windows-v<version>.zip` from
   [Releases](https://github.com/jaacMusic/gufo-win/releases). `gufo.exe`
   carries its ROCm, vcpkg and VC++ runtimes; it needs only a Strix Halo
   machine, a current AMD driver and the models. Its `README.txt` lists the
   downloads. Prefer building yourself? See
   [Build from source](#build-from-source).
3. **Download the qualified Flash-Next files** with the Hugging Face CLI
   (`pip install -U huggingface_hub`) and start the server:

   ```powershell
   hf download unsloth/Qwen3.8-Flash-Next-GGUF --include "UD-Q4_K_XL/*" "MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf" "mmproj-BF16.gguf"
   run start.cmd
   ```

   `start.cmd` lists the servable models it finds — Flash-Next, Qwen3.8-27B,
   Qwen3.6-35B-A3B, Qwen4-35B-A3B or Muse-Glimmer, depending on what is on
   disk — with their draft and vision sidecars, number keys toggle features
   (speculative decoding, prompt lookup, survival stopping, the Latin draft
   vocabulary, images, thinking, context, network access) and Enter starts
   the server on `http://127.0.0.1:8888/v1`. It serves OpenAI-compatible Chat
   Completions (text, images, tools, streaming) and Responses (text,
   streaming), and sizes the context to your dedicated carve — 131,072 by
   default on a 96 GB carve. The scriptable form is
   `tools\windows\run-flash-next.ps1`, with the common variations `-Think
   off`, `-Draft mtp3|off`, `-Context N` and `-Mode bench` (pp/tg at depths
   0..128K).

4. **Ask it something** from another terminal:

   ```powershell
   curl.exe http://127.0.0.1:8888/v1/models   # the model id to use below
   curl.exe http://127.0.0.1:8888/v1/chat/completions `
     -H "Content-Type: application/json" `
     -d '{\"model\": \"<id from /v1/models>\", \"messages\": [{\"role\": \"user\", \"content\": \"Say something\"}]}'
   ```

   For Open WebUI, VS Code and OpenAI SDK clients, set the API base URL to
   `http://127.0.0.1:8888/v1`. See the [API contract](docs/SERVER.md). A
   direct `gufo serve llm --model ...` uses the model's native context unless
   you pass `--context N`, and generates until EOS or the context is full;
   `--max-tokens N` sets a default response limit that clients can override,
   and reasoning tokens count toward it.

## Commands

`gufo help <COMMAND>` and `<COMMAND> --help` print every flag and the exact
default the parser applies; [docs/CLI.md](docs/CLI.md) explains what the
options do.

| Command | What it does |
| --- | --- |
| `gufo serve llm -m MODEL.gguf` | OpenAI-compatible text server: chat, completions, responses, streaming, images, tools |
| `gufo serve image -m DIR` | Qwen-Image-2.1 generation and editing |
| `gufo serve tts -m DIR` | Qwen3-TTS speech synthesis |
| `gufo serve asr -m DIR` | Qwen3-ASR transcription |
| `gufo serve video -m DIR` | MiniMax H3 text-to-video |
| `gufo prompt -m MODEL.gguf -p "..."` | One-shot prompt, then exit |
| `gufo chat -m MODEL.gguf` | Interactive terminal conversation |
| `gufo bench -m MODEL.gguf -p 2048 -n 128 -d 0,32768` | Prefill and decode benchmark at context depths |
| `gufo eval --base-url URL` | Evaluate a running server against the pinned cases |
| `gufo video -m DIR` | One-shot MiniMax H3 text-to-video |
| `gufo transcribe -m DIR -f audio.wav` | Transcribe a WAV with Qwen3-ASR |
| `gufo diagnose` | Inspect hardware, memory and drivers |

Every `serve` subcommand also takes `-i/--host`, `-p/--port`, `-j/--sessions`,
`--max-connections`, `--max-request-bytes`, `--api-key` and `-v/--verbose`.
The `serve llm` flags worth knowing:

- `--speculative mtp|dflash2|dspark|timed` with `--mtp-model`,
  `--dflash-model` or `--dspark-model` — speculative decoding; off on the CLI
  by default, on in `start.cmd`. `timed` (Qwen4-35B-A3B) keeps MTP and
  DFlash2 resident and routes solo decode cycles between them by measured
  cost; it is gated and default off.
- `--spec-mode target` — keep the MTP state resident without drafting.
- `--mtp-head-proxy on|off` — screen the draft head through a resident Q2_K
  copy and rescore the near-best rows exactly (default on).
- `--prompt-lookup`, `--mtp-policy survival`, `--mtp-draft-vocab latin` — the
  three measured decoding options above.
- `--lptune-model PATH`, `--lptune-strength N` — LPTune adapter for
  Qwen4-35B-A3B; measured null on short local prompts, the benefit regime is
  long agentic runs.
- `--loop-adapter PATH`, `--loop-passes N`, `--loop-prompt-split` — looped
  recurrent depth.
- `--context N`, `--max-tokens N`, `--cache-disk DIR` — context capacity,
  default response limit, and the opt-in restart-safe continuation cache.

Flags that can change on a running server are listed in
[docs/SERVER.md](docs/SERVER.md#runtime-configuration).

## Build from source

Windows 11 x64 on AMD Strix Halo (`gfx1151`), with test statuses, memory notes
and port internals in [docs/WINDOWS.md](docs/WINDOWS.md).

| Piece | Default location | Notes |
| --- | --- | --- |
| TheRock ROCm 10.0.0 (Windows, gfx1151) | `C:\TheRock\build` | [`therock-dist-windows-gfx1151-10.0.0.tar.gz`](https://stable.repo.amd.com/rocm/core/tarball/therock-dist-windows-gfx1151-10.0.0.tar.gz); extract so that `C:\TheRock\build\bin` exists. Its clang compiles C, C++ and HIP |
| vcpkg | `C:\vcpkg` | `vcpkg install icu curl openssl libpng libjpeg-turbo --triplet x64-windows` |
| Visual Studio Build Tools | any | "Desktop development with C++": MSVC STL + Windows SDK only |
| CMake 3.21+ and Ninja | `PATH` | |

```powershell
powershell -ExecutionPolicy Bypass -File tools\windows\check.ps1          # what is missing, what fits, how to fix it
powershell -ExecutionPolicy Bypass -File tools\windows\build.ps1          # release -> build\release\gufo.exe
powershell -ExecutionPolicy Bypass -File tools\windows\rebuild-verify.ps1 # stop engine, rebuild, diagnose + bench, restart serve
```

`build.ps1` imports the MSVC environment, configures with TheRock clang and
the vcpkg toolchain, builds, and copies the ROCm and vcpkg runtime DLLs plus
the hipBLASLt/rocBLAS kernel libraries next to `gufo.exe`, so `build\release`
runs as it is. `check.ps1` covers the whole setup: the toolchain, the build,
memory, every model it finds with a fit estimate, and runtime traps.

## Goals

- **Native Windows on Strix Halo.** Build and run Gufo-win directly on Windows
  11 against AMD's TheRock ROCm — no WSL, no containers — and publish
  prebuilt release zips so a working server is unpack-and-run from a fresh
  Strix Halo machine.
- **Stay close to upstream.** Port upstream gufo's fixes and optimizations as
  they land, and keep the Windows path behaviorally identical to it:
  bit-exact logit checks and seeded-decode byte-identity are the gate for
  accepting any Windows-specific change.
- **Only publish what is measured.** Anything in these docs carries numbers
  from this machine, on the exact weights named; everything not confirmed here
  is marked unvalidated instead of inherited from upstream.
- **Depth over breadth.** Keep the model list short and the flagship model
  fully documented: benchmarks, quality notes, memory sizing, and the settings
  that reproduce them.
- **The one-stop shop stays the destination.** Text, audio, image and video
  models for Strix Halo, added as they can be validated on this hardware the
  same way — smaller memory configurations still work and keep their speed for
  what fits.

## License

Gufo's original code is [MIT licensed](LICENSE). Adapted code and dependencies
retain their own notices in [NOTICE](NOTICE),
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and `licenses/`.
Model weights are not bundled and retain their publishers' terms.

## Reference projects

The initial design is informed by the following open source projects:

- [llama.cpp](https://github.com/ggml-org/llama.cpp) for compact model serving, GGUF, and CPU/GPU correctness paths.
- [LaurentZuijdwijk/llama.cpp](https://github.com/LaurentZuijdwijk/llama.cpp), [Nathanw1014/strix-halo-llamacpp](https://github.com/Nathanw1014/strix-halo-llamacpp), and [gaetan-puleo/llama-cpp-strix-halo](https://github.com/gaetan-puleo/llama-cpp-strix-halo) for Strix Halo optimization inspiration.
- [vLLM](https://github.com/vllm-project/vllm) for continuous batching and paged request scheduling.
- [hipEngine](https://github.com/shisa-ai/hipEngine) for torch-free HIP execution, and native speculative-cycle work.
- [ds4](https://github.com/antirez/ds4) for DeepSeek V4 Flash, MoE scheduling, and DSpark.
- [audio.cpp](https://github.com/0xShug0/audio.cpp) for audio models for tts and asr tasks.
