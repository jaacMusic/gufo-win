# Muse-Glimmer-1.5-30B → gufo-win: staged port plan

Status: STAGE 0 DONE - scaffold compiles; gufo-muse loads + validates the trunk GGUF (positive +
negative tests green 2026-12-19). Stage 1 in progress: inkling2 tokenizer DONE (27/27); VRAM weight
binding + dense forward pass NOT written yet. See section 9 (checkpoint) for exact resume point.
Last updated 2026-12-19.
Synthesized from three read-only explorer reports (gufo-win model-add architecture,
libosmos muse-glimmer model/data-path, libosmos perf kernels + memory) + live GGUF
metadata dumps + live llama.cpp b13525 verification.

## 0. Goal, scope, current state

**Goal:** run `%USERPROFILE%\models\muse-glimmer-1.5-30b` (Muse-Glimmer-1.5-30B-UD-Q4_K_XL,
15.7 GB) natively in **gufo-win** (the hand-written Windows/Strix-Halo engine), informed by
the techniques in [libosmos](https://github.com/mrsirg97-rgb/libosmos) (cloned at
`C:\dev\llama\libosmos`), reaching for its perf envelope: ~99 tok/s greedy single
stream, 614 tok/s prefill @4K, 1M context all-resident in ~25 GiB.

**Current state:**
- gufo-win has **zero** muse-glimmer support (grep `muse|glimmer` in `src/` → 0 hits). This
  is a from-scratch model implementation, not a tweak.
- A working **reference runtime already exists on this box**: llama.cpp b13525
  (`C:\dev\llama\engine-muse\llama-server.exe`) loads the trunk + the local
  DFlash drafter and generates (verified live: `/health` 200, exact smoke-test output,
  drafter acceptance 0.461). Measured on this machine: **5.57 tok/s decode with drafter,
  4.66 without; prefill 44.8 tok/s.** That is the correctness oracle and the perf floor.
- The local drafter is `MTP\dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` (2.96 GB, GGUF arch
  **`dflash`** = llama.cpp key layout). libosmos pins a 1.88 GB **`dflash2`** B=16 drafter;
  libosmos carries a `dflash_llama.c` loader for exactly our `dflash.*` layout, and
  gufo-win's existing `dflash.cpp` metadata contract reads the same `dflash.*` namespace —
  so the local file is loadable by either convention. Reconcile at Stage 2.
- **No mmproj locally** → text-only is the first milestone; vision is Stage 3 (needs a
  1.66–3.85 GB download from HF).

**Non-goals for this port** (per libosmos dependency order): expert-streaming subsystem
(membrane/pool/fetchq/rowread — Muse is dense), NPU, CUDA backend.

## 1. Verified model facts (dumped from the local GGUFs)

Trunk `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (15,686,273,120 B, 731 tensors, file_type 14):
- `general.architecture = muse-glimmer`, name `Muse-Glimmer-1.5-30B`, size_label 28B.
- `block_count = 52`, `embedding_length = 6656`, `feed_forward_length = 19968`,
  `context_length = 1048576`.
- GQA: `head_count = 32`, `head_count_kv = 2` (ratio **16**), `key_length = value_length = 128`.
- `rope.freq_base = 500000` (HF card: applies to **local/SWA layers only**; global layers are NoPE).
- `attention.sliding_window = 2048`, `sliding_window_pattern = [T,T,T,F] × 13` → **39 SWA + 13 Global**.
- `final_logit_softcapping = 20.0`, `logit_scale = 0.1961161345243454`.
  (libosmos header says "softcap 30.0" for the family — **read from GGUF, not hardcoded**; ours is 20.0.)
- `layer_norm_rms_epsilon = 1e-5`.
- Tokenizer: `tokenizer.ggml.pre = inkling2`, `tokenizer.ggml.model = gpt2` (byte-level BPE),
  vocab **202,048**; `tokenizer.chat_template` present (jinja, `reasoning_effort` kwarg, default xhigh).
- Sampling defaults: temp 1.0, top_p 0.95, top_k 64. Reasoning: low/medium/high/xhigh (default xhigh).

Drafter `MTP\dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` (2,959,526,912 B, 81 tensors):
- `general.architecture = dflash`, name `Muse-Glimmer-1.5-30B-assistant`, 2.8B, apache-2.0.
- `dflash.*`: block_count 5, embedding_length 6656, feed_forward_length 19968,
  head_count 32, head_count_kv 8, key/value_length 128, **block_size 16**,
  conv_kernel_size 2, conv_group_size 16, selector_rank 256, selector_top_k 16,
  **target_layers [2,14,26,38,50]**, sliding_window 2048, causal False, eps 1e-5.

## 2. Source material & references

- **libosmos** `C:\dev\llama\libosmos` (MIT, C11 host + HIP kernels, Linux-only):
  - `src/mg/` — muse-glimmer model path (geo.c, weights.c, hip_mg_make/bufs/mat/layer/step/seq/state/draft*.c)
    + `include/osmos/mg/{forward,weights}.h`.
  - `src/run/hip_engine_mg.c` — engine wiring (arch string "muse-glimmer", registered in `src/run/hip_engine.c:19`).
  - `kernels/fq4.hip` (+`include/osmos/gpu/fq4.h`) — W4A8/FQ4 GEMM + `mg_qk_rope_kv_runs` + `mg_scale_softcap`.
  - `kernels/attn_core_mg16.h`, `kernels/attn_g16_common.h` — GQA-16 attention (F16/Q8_0/Q4_1, ring or paged).
  - `kernels/port.h` — instruction layer (`osmos_wmma_iu8` = `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32`,
    `osmos_sudot4` = `__builtin_amdgcn_sudot4` = `v_dot4_i32_iu4`, DPP row ops, `v_perm_b32`; CUDA mirror via `__dp4a`).
  - `src/mem/kv_pool.c` (+`hip_kv_pool.c`) — paged KV; `src/mem/ledger.h`/`hip_ledger.c` — OsmosLedger.
  - `src/dflash/` + `include/osmos/dflash/dflash_core.h` + `kernels/q4x_dflash.hip` + `include/osmos/run/draft.h` — DFlash-2.
  - `src/text/` — tokenizer: `pretok_o200k.c` (inkling/inkling2 → o200k split, hand-written branch
    matchers over `unicode_case.h`, **no regex engine**) + `bpe.c` (GPT-2 byte-level, llama.cpp-compatible)
    + `chat_muse.c` (Harmony/ATEM hand-coded; **no jinja**).
  - `kernels/vit.hip` — ViT-G/14 vision (Stage 3).
  - Build: GNU make; host gcc stdlib-only; `hip_*.c` via gcc with ROCm includes; kernels via
    `hipcc -O2 -ffp-contract=off --offload-arch=gfx1151`. Determinism lever = `-ffp-contract=off`
    + explicit `__fadd_rn/__fmul_rn` + fixed reduction orders + no summing atomics.
- **gufo-win** `<repo root>` — target engine (see §3).
- **Reference runtime**: `C:\dev\llama\engine-muse` (llama.cpp b13525 win-rocm-10.0).

## 3. gufo-win integration points (from the architecture report)

- **Arch dispatch**: `src/cli/serve/inference_backend.cpp` `load()` (~3005). Branches:
  `deepseek4` (~3038), `qwen4exp` (~3093), `qwen35moe`-A3B (~3187–3250, under `GUFO_WITH_A3B`),
  default (~3251) falls through to `QwenGpuModel` → `IsValidQwen` reject.
  **New branch goes between 3250 and 3251**, guarded by a new `GUFO_WITH_MUSE`.
- **Template model**: `src/models/qwen36_a3b/` (22 files: CMakeLists, engine.{hpp,cpp},
  text_runner.{hpp,cpp}, HIP kernels, dflash, state, checkpoint, prompt_lookup).
- **GGUF reading**: `src/core/gguf_reader` is **generic** (no arch whitelist), but
  `ExtractModelConfig`/`model_config.hpp` are **Qwen-specific**. Muse must **bypass**
  `ExtractModelConfig` and read `muse-glimmer.<key>` metadata directly, like A3B
  `engine.cpp:209-270` does.
- **Tokenizer**: no shared tokenizer; **o200k/GPT-4o/inkling2 support does NOT exist** (net-new).
  Serving types (`ChatMessage`, `TokenId = uint32`) live in `src/models/qwen/` but compile into
  `gufo_core` — reuse the types, replace the renderer.
- **DFlash2**: file format (`dflash.*` namespace, metadata contract `dflash.cpp:133-212`) is
  **model-agnostic**, but both runtimes (27B `qwen/hip/dflash` + A3B `dflash.cpp`) are
  target-coupled → re-implement against the muse engine; `dflash_kernels.hip` is the most portable piece.
- **Build**: no globs — explicit file lists; per-model static lib; gating pattern = root
  `CMakeLists.txt:985-989` (`GUFO_WITH_A3B` option → link + define). Mirror for `GUFO_WITH_MUSE`.
- **Reusable**: GGUF reader, sampling (`src/core/sampling` — but **logit SOFTCAP does not exist
  anywhere**, must add), scheduler/pool/continuation-cache/disk-store, HTTP+OpenAI server,
  `TextModelRunner` contract, image decode, vision plumbing (`Encoder` contract), mmq quant libs,
  core HIP helpers, `IDraftBackend`, DFlash file format, SWA ring reference (DeepSeek
  `rocm_graph.cpp`). **KV cache is PER-MODEL** (not shared).
- **Net-new, hardest-first**: (1) o200k/inkling2 pretokenizer, (2) SWA-2048 + global attention
  with **per-layer RoPE theta** (500k local only — no existing kernel does per-layer theta),
  (3) logit softcap + scale, (4) ViT-G/14 encoder, (5) DFlash2 runtime rebinding, (6) dense trunk (easy).
- **Recommended layout**: `src/models/muse_glimmer/` (mirrors qwen36_a3b).

## 4. libosmos design — what to port (the "ideas")

### 4.1 W4A8 / FQ4 (the headline perf technique)
- **Precondition: uniform Q4_K.** Muse's INT4-QAT weights have identical 6-bit `(sc,m)` across all
  8 sub-blocks of each 256-col Q4_K block. `fq4_check_q4k` verifies on-GPU per block; only uniform
  matrices repack, the rest stay Q4_K → W4A16 path. `--no-int8` → skip repack entirely.
- **FQ4 tiled layout** (16 rows × 256 cols = 2176 B, 128-B aligned):
  `[0..2047]` nibbles (low = even k, high = odd k), `[2048..2111]` `float d[16]` = `f16(d)*sc`
  (per-row scale), `[2112..2175]` `float dm[16]` = `f16(dmin)*m` (per-row offset).
  Dequant `w = d[r]*(float)q − dm[r]` is **0-ULP identical to the original Q4_K**.
- **Activation quant** (`Fq4Act`): per-**32**-element sub-group (= one wave32, no barriers) symmetric
  int8 `q∈[−127,127]`, `sx = amax/127` (shuffle max, `rintf` round) + per-**256** exact F32 group sum
  `xsum` (8 wave sums `__fadd_rn` shfl tree, fixed order 0..7).
- **GEMM identity** (per 256-block b): `y[t,r] = Σ_b ( d[r,b]·sx[t,b]·int32_dot(q_w,a) − dm[r,b]·xsum[t,b] )`.
  Integer dot is exact; FP correction = 2 FMAs/block in **fixed order** (`fq4_sub_accum` per 32-sub-block,
  `fq4_blk_finish` = `fmaf(−dm, xsum, fmaf(d, sb, acc))`, blocks ascending) → **M=1 (sudot4) and M≥2 (WMMA)
  produce 0-ULP-identical bits** across decode/verify/prefill/batch.
- **Kernels** (`kernels/fq4.hip`, dispatch `dispatch_fq4`):
  - n=1: `fq4_sudot4_kernel` — 4 waves/block, 1 wave = 16 output rows, `lane&15`=row, halves split 256
    cols into 2×128, `osmos_sudot4` (unsigned weight nibble × signed int8 act), combine `__shfl_xor(d,16)`.
  - n=2–16: `fq4_wmma_kernel<RM=1,RN=1>` — **zero LDS, zero barriers, 66 VGPRs**, weights streamed from
    VMEM as `uint4`, `osmos_wmma_iu8` per 32-col sub-block → i32 accumulator.
  - n>16: `fq4_wmma_blds_kernel<RN,GSTEP=4,SWIZ=8>` — 8 waves, **B (activations) double-buffered in LDS**
    (≤19 KB union), VMEM FIFO pipelined, `v_dual_fmac_f32`, CTA swizzle for L2; n≤512→RN=2 else RN=4.
- **Fused ops**: `fq4_mat_multi` (Q+K+V+gate share one activation read); `fq4_gate_up_swiglu`
  (gate+up+SwiGLU+re-quant in ONE kernel — split-wave: waves 0–3 gate, 4–7 up, 64 rows/CTA, claims
  39.2 TOPS prefill); `fq4_rms_quant`; `fq4_post_add_pre` (post-RMSNorm + residual + **drafter tap
  capture** + next pre-RMSNorm + quant + tiled f16 — one launch for the whole post-attn/pre-FFN boundary).
- **W4A16 fallback**: `mm_tokens` (WMMA-f16 prefill, MM_MAX_TOKENS 2048) for n>8, else `mv_strided` (decode).
- **Accuracy**: KLD **0.0124** vs W4A16 (weights bit-identical; cost is INT8 activation quant only);
  top-1 agreement 16/16. Measured by `tests/gpu/test_mg_parity_gpu.hip` + `tools/bench/kld.hip`.

### 4.2 Hybrid paged KV (makes 1M context resident)
- **Scope note**: `src/mem/` holds TWO subsystems — `kv_pool.*` (paged KV, portable) and
  membrane/pool/fetchq/reads/rowread/resident (expert-streaming for MoE — **Muse is dense, skip**).
  Shared piece = `OsmosLedger`.
- **Pages**: `KV_PAGE_TOKENS 512` (= 2×ATTN_UNIT(256), matches kernel chunk sizes). Host
  `KvPool {total_pages, free_stack (LIFO), live (double-free guard)}` — pure C, zero GPU deps.
  Per-seq `KvSeqPages {h_pages, d_pages, cap_pages, n_pages}`; physical row =
  `(d_pages[pos>>9] << 9) + (pos & 511)`.
- **Slabs**: per global layer `gkc[gi]/gvc[gi] = [total_pages][512][row_bytes]`, Q4_1
  `row_bytes = kv_dim/32 × 20`. Check: 13 layers × 2 × 1M × 160 B = **4.062 GiB** ✓ (kv_dim = 2 KV heads × 128 = 256).
- **Q4_1 KV** (ggml: 20 B / 32 values = f16 scale `d`, f16 min `m`, 16 B nibbles): quantize at store
  time (wave shuffle min/max, `sc=(mx−mn)/15`, `qi=floor((v−mn)/sc+0.5)` clamp 0..15); dequant in the
  attention kernel (`load8_f16<Q4_1>` → `__fmul_rn(sc,q)` + `__fadd_rn(·,mn)`).
- **Hybrid eviction**: 39 SWA-2048 layers = fixed per-seq **F16 ring** (`row = pos % swa_ring`,
  `swa_ring = window(2048) + max(max_tokens, MG_MAX_BACK=16)` — oversized so a prompt step can't
  overwrite live window data; rollback reach covers a full B=16 round). 13 Global-NoPE layers =
  **paged** (shared KvPool, NoPE cos=1/sin=0, `AttnKeys.block_table = d_pages`).
- `mg_qk_rope_kv_runs` batches ≤16 sequences/launch; `n_tok≥8` → fast kernel (1 CTA/token, cos/sin in
  LDS, 4.2×). Serve-level 4-tier KV backpressure (reclaim LRU → FIFO admission → preempt youngest
  READING → clean "pool full" on youngest ANSWERING; never FATAL).
- **OsmosLedger** (`ledger.h`/`hip_ledger.c`, ~280 ln, pure HIP+C): engine-lifetime byte counter;
  `room = fit_room(hipMemGetInfo free, ram_available, ram_kept)`; **every** allocation calls
  `ledger_reserve` BEFORE the allocator; refusal fail-closed with a `why` string; refusal final only
  after `room_settled` (10 ms naps until <64 MiB movement — GPU free-mem reads lag frees ~1.25 ms/GiB);
  pointer table (open addressing, Fibonacci hash) for exact release accounting. **Fully portable** —
  adapt `fit.c`'s `/proc/meminfo` → `GlobalMemoryStatusEx`.

### 4.3 DFlash-2 block drafter
- **Geometry** (`include/osmos/q4x/dflash.h`): MAX_LAYERS 8, HEAD_DIM 128, CONV 2, BLOCK_MAX 16,
  TOPK_MAX 16, WINDOW_MAX 8192. `Q4xDflashGeometry`: block (B=16), mask_token, n_taps/taps[]
  (from `dflash2.target_layers` / `dflash.target_layers` — Muse [2,14,26,38,50], validated
  ascending/in-range), conv_group (16, must divide n_embd), sel_rank (256, %32), sel_top_k (16),
  causal, softcap+softcap_after, from_anchor, confidence, sel_hidden.
- **Borrows the target's RAW `tok_embd` (no embd_norm) + RAW `output.weight` head (no
  logit_scale/softcap)** — "drafter trained on unscaled logits" (`src/mg/hip_mg_draft.c:18-49`).
- **Round flow** (`df_draft_lanes` → `dflash_heads`): (1) **seed** — context taps `[from..to)` →
  `fc` (D → n_taps·D) → hidden_norm → per-layer k/v proj + head RMSNorm + RoPE → per-seq `DfRings`
  (F16 when HD=128 & ring≥16, else F32); can run async. (2) **block** — anchor `y` + (B−1) mask tokens
  → target embed → `block_layer` ×n_layers (attention over ring context within window + block's own
  keys, transposed-WMMA `S^T=K·Q^T`, `O^T=V^T·P^T`, causal-mask option; grouped dynamic conv k=2;
  SwiGLU FFN; residual+norms). (3) **head** on draft rows (+optional softcap). (4) **selector** —
  `sel_proj` (D→256), top-k (16), greedy chain via `sel_pred`/`sel_succ` (+pairwise term when
  sel_hidden), optional post-softcap. (5) **confidence** — `p = top_prob × exp(v_pick − v_top1)`,
  kept while `draft_accept(p, conf_min, cum_min, &cum)`: `p∈[conf_min,1]` AND `cum·p ≥ cum_min`,
  NaN fails closed. (6) **verify** — drafts+anchor as one extend step; longest accepted prefix kept;
  rejected tail rolled back (`mg_seq_rollback`, reach MG_MAX_BACK 16).
- **Batching**: lane-major, one buffer set (`block_cap = lanes × block`), one head call, one wait;
  `MG_DRAFT_LANES 8`; `DfOvfTracker` invalidates poisoned rings without GPU syncs.
- **Policy** (`include/osmos/run/draft.h`, pure C, portable as-is): `draft_rank_alloc` (deterministic
  greedy across ≤64 lanes by cumulative confidence Πconf, ties → smaller depth then lane);
  `draft_lane_cum_min` (S=1 base/0.45 streamed; S≥2 0.30 resident / 0.55 S<4 / 0.70 S≥4 streamed);
  `DraftDepth` cost-table rule.
- **gufo-win note**: existing MTP/`--draft-tokens` is token-level MTP, a **different shape** (block
  diffusion + selector) → budget DFlash-2 as new machinery, not a retrofit.

### 4.4 Step (forward pass) — `src/mg/hip_mg_step.c`
embed → (vision-span memcpy) → **weightless embd_norm** → 52 layers → output norm → head →
`mg_scale_softcap` (`x = cap·tanh(x·scale/cap)`). Per layer: gated attention (attn_gate applied
INSIDE the attn kernel as `value*sigmoid(gate)`), QK-norm per-head, fused Q/K/V/gate projections
(`fq4_mat_multi`), RoPE theta 500k on **SWA layers only** (adjacent-pair 2d), **Global layers NoPE**
(cos=1,sin=0), SwiGLU FFN.

### 4.5 Tokenizer + chat
- **inkling2** → `pretok_split_o200k` (`src/text/pretok_o200k.c`): hand-written branch matchers over
  `unicode_case.h` tables, **no regex engine** + GPT-2 byte-level BPE (`src/text/bpe.c`, llama.cpp-compatible).
- **Chat**: NO jinja — Harmony/ATEM hand-coded (`src/text/chat_muse.c`): specials
  `<|begin_of_text|>/<|start|>/<|message|>/<|eom|>/<|eot|>/<|image_start|><|patch|><|image_end|>/<atem:*>`;
  Muse **always reasons**; effort_strength low=8 / med=32 / high=256 / xhigh=512 (default).
  (gufo-win may instead drive the GGUF's embedded jinja `tokenizer.chat_template` — decide at Stage 1;
  libosmos deliberately hand-codes Harmony.)

### 4.6 Vision (Stage 3)
mmproj arch `clip` + `clip.projector_type "muse-glimmer-1.5"`; ViT-G/14 = patch_embd [14,14,3,n_embd_v],
position_embd, 50 blk with SEPARATE Q/K/V (+biases), 2-D adjacent-pair RoPE (1-indexed), sparse 32×32
window attn except global = every 4th (`(i+1)%4==0`) + last, GELU_ERF, 2×2 pixel shuffle, 3-layer
projector MLP (mm.0/1/2, mm_mid 4096); host preprocess resize to multiples of 28px (patch×merge),
sp_perm, pos taps bilinear; `--vision-tokens` default **1024** (not 4096). gufo-win has an `Encoder`
contract + qwen38_flash_next/vision/ plumbing to lean on.

## 5. Staged plan

### Stage 0 — scaffold + toolchain proof (INCREMENT 1) — DONE 2026-12-19
1. **Toolchain proof** (dependency-order step 0): **DEFERRED to Stage 2** (W4A8 is its only
   consumer; the Stage 0/1 scaffold is W4A16-safe). Original plan: compile one TU using
   `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32` + `__builtin_amdgcn_sudot4` (+ DPP/perm intrinsics)
   for gfx1151 on gufo-win's Windows toolchain. gufo-win already ships v_wmma kernels → this is a
   builtin-name check, not an ISA gamble. Everything downstream assumes it.
2. **DONE** — `GUFO_WITH_MUSE` option in root `CMakeLists.txt` (mirrors `GUFO_WITH_A3B`: option →
   link + define; `add_subdirectory(src/models/muse_glimmer)`).
3. **DONE** — `src/models/muse_glimmer/` skeleton: `CMakeLists.txt`, `engine.{hpp,cpp}`,
   `text_runner.{hpp,cpp}` (follow qwen36_a3b) + `main.cpp` (gufo-muse diagnostics driver). The
   driver compiles `text_model_runner.cpp` + `continuation_cache.cpp` +
   `continuation_disk_store.cpp` per-target — they are NOT part of `gufo_core` (the `gufo` exe
   compiles them directly; a standalone driver must too).
4. **DONE** — arch-dispatch branch in `inference_backend.cpp` between the A3B arm and the default
   QwenGpuModel path, `GUFO_WITH_MUSE`-guarded (session_count==1 guard, DFlash-2-only speculative
   mapping, mirrors the A3B arm).
5. **DONE** — **GGUF metadata bind**: `engine.cpp` `LoadGeometry` reads the `muse-glimmer.*` keys
   directly (bypass `ExtractModelConfig`) into `Config` and validates: arch exact, non-zero dims,
   heads % kv_heads == 0, key_length == value_length, sliding_window <= context, pre-tokenizer
   must be inkling2; rope theta / softcap / logit_scale / epsilon bound. (sliding_window_pattern
   is a GGUF bool array the reader cannot expose yet — `GgufMetadataValue` has no bool-vector
   alternative; Stage 1 either extends the reader or validates the [T,T,T,F]×13 pattern against
   the layer count. The embd/ffn-multiple and GQA-ratio-16 hard checks land with the trunk.)
6. **DONE** — **Milestone: compiles + loads/validates the GGUF**: `gufo-muse.exe <trunk.gguf>` →
   `model: Muse-Glimmer-1.5-30B`, `state_abi: muse-glimmer-gfx1151-state-v1`, `max_context:
   131072`, exit 0; missing file → clean error, exit 1; no args → usage, exit 2. (Weight binding
   and the forward pass are Stage 1; generation entry points throw a clear Stage-1 error for
   now.)

### Stage 1 — text-only forward pass (correctness, W4A16)
- Tokenizer: **DONE** — inkling2/o200k split ported into `src/models/qwen/tokenizer.cpp`
  (`PreTokenizer::kInkling2` + `Inkling2PieceEnd`: number up-to-3, lower/upper word with optional
  lead, punct, whitespace branches; no NFC). Verified **27/27** exact token IDs vs llama.cpp b13525
  `/tokenize` on ASCII, contractions, numbers, punctuation, newlines, accents, CJK, Cyrillic, emoji
  and unicode whitespace. `gufo-muse --tokenize[-file]` is the test driver (argv mangles non-ASCII,
  hence the file variant).
- Chat: Harmony/ATEM (hand-coded). The GGUF's `tokenizer.chat_template` is captured above: roles
  `<|start|>user<|message|>…<|eot|>` / `assistant to=self` / `to=user|commentary|`, reasoning
  strength 8/32/256/512 for low/medium/high/xhigh (default xhigh, any other value is rejected),
  `<atem:function_calls>` tools, `<|…` escaped to `< |`.
- Dense trunk (W4A16 via gufo-win's existing Q4_K path): embed → weightless embd_norm → 52 layers
  (gated attention + QK-norm, SWA-2048 RoPE-500k local / global NoPE, SwiGLU FFN) → output norm →
  head → **softcap+scale** (add to `src/core/sampling` — does not exist yet).
- **Weights live in VRAM (hard constraint):** every tensor is uploaded to HIP device memory
  (`hipMalloc` + `hipMemcpy`/`hipMemcpy2D` from the mmap, as qwen38_flash_next's `device_model.cpp`
  already does); host staging is freed after upload — no host-RAM-resident weight copies for compute.
  Trunk is 14.61 GB on disk, well inside the ~96 GB GPU carve.
- Attention: SWA F16 ring + global F16 first (paged Q4_1 comes at Stage 2); per-layer RoPE theta.
- **Validate against llama.cpp b13525** (the on-box oracle): greedy completion parity on the same
  prompt/sampling, then the smoke tests already run there.

### Stage 2 — perf techniques (the "libosmos ideas")
Dependency order (from the perf report):
1. **OsmosLedger** (`ledger.h`/`hip_ledger.c` ~280 ln, pure HIP+C; `/proc/meminfo` → `GlobalMemoryStatusEx`).
   Every later allocation routes through it → keeps a 1M-context KV build from OOM-killing the box.
2. **FQ4 W4A8**: `fq4_check_q4k`/`fq4_repack_q4k` → `quant_group256_gs32` → `fq4_sudot4_kernel` →
   `fq4_wmma_kernel` → `fq4_wmma_blds_kernel` → `fq4_gate_up_swiglu_split`. W4A16 fallback is
   gufo-win's existing Q4_K path → additive. Validate: CPU int32 exact-match → M-invariance 0-ULP
   (M=1,2,7,16,17,64,128,256) → KLD A/B vs W4A16 (expect ~0.012 on Muse-class QAT weights).
3. **Paged KV**: `kv_pool.c` (trivial) → page table + all-or-nothing reserve → Q4_1 quantize-store +
   paged decode in the attention kernel → SWA ring + rollback (MG_MAX_BACK). Needs step 1 first (KV is
   the biggest allocation). 512-token page size is load-bearing for attention chunk boundaries.
4. **DFlash-2** (largest, most deferrable): geometry/loader → `DfBuf`/rings → seed + block forward
   (needs target embed/head hooks + tap capture — `fq4_post_add_pre` already has the tap param) →
   selector/top-k kernels → policy (`draft.h`, portable as-is) → round planning + rollback. Reconcile
   local `dflash` (llama.cpp keys) vs libosmos `dflash2` at the loader.

### Stage 3 — vision (optional; needs mmproj download)
ViT-G/14 encoder + 3-layer projector MLP + host preprocess (resize to ×28px, sp_perm, pos taps
bilinear); `--vision-tokens` 1024. Reuse gufo-win's `Encoder` contract + qwen38_flash_next/vision/.
Requires downloading `mmproj-Muse-Glimmer-1.5-30B-{Q4_K_M,BF16,Q8_0}.gguf` (1.66/3.85/2.06 GB) — none local.

### Stage 4 — console wiring (after the engine works)
gufo-win is already wired into engine_console as the `gufo` variant (keysOnly, `launcher.ps1 -Keys`).
A working muse model surfaces via the **model inventory** (`models.ps1` / bubo `Find-GufoGgufs`),
not a new variant. Add the Muse GGUF to the inventory + a launcher menu entry. (The earlier
llama.cpp `kind:"muse"` console wiring is DEFERRED/superseded.)

## 6. Key constants & numeric contracts
- **Hard ceilings (libosmos)**: MG_MAX_LAYERS 64; head_dim pinned 128; GQA ratio pinned 16;
  conv_group must divide n_embd; sel_rank %32. embd/ffn multiples of 256.
- **Muse geometry**: 52 layers, D=6656, FF=19968, H=32, HKV=2, HD=128, V=202048,
  39×SWA-2048 + 13×Global-NoPE, ctx 1048576.
- **Numerics**: MG_POST_NORM_EPS 1e-8 hardcoded (pre-norm eps from metadata = 1e-5); RoPE theta from
  `rope.freq_base_swa`→`rope.freq_base` (500k, SWA layers only); logit_scale required (0.1961…);
  softcap optional (our GGUF: 20.0); post-norm `h += normed(y)`.
- **0-ULP discipline** (the value proposition): `-ffp-contract=off`, explicit `__fadd_rn/__fmul_rn`,
  fixed reduction orders (`fq4_sub_accum`/`fq4_blk_finish` + exact `xsum` group sums), no summing
  atomics. If gufo-win doesn't need bit-exactness these can relax — but the FMA ordering + xsum are
  the load-bearing pieces, not the WMMA tile choice.
- **KV**: Q4_1 global = 160 B/row (kv_dim 256) → 4.06 GiB @1M; SWA F16 ring sized `window + max_tokens`.

## 7. Verification strategy
- **Oracle**: llama.cpp b13525 on this box (`engine-muse`) — same GGUF, same drafter. Greedy parity +
  the smoke tests already proven there.
- **FQ4**: CPU int32 exact-match → M-invariance 0-ULP across M=1..256 → KLD A/B vs W4A16 (~0.012).
- **KV**: Q4_1/Q8_0 vs F16 KV parity (libosmos `test_mg_parity_gpu.hip` pattern).
- **DFlash-2**: acceptance-rate + bit-exact drafted-vs-plain (libosmos is 0-ULP across 1–16 streams).
- **Perf targets** (single stream): plain decode 13.8 tok/s → drafted 99.2; prefill 614 @4K.
  Current llama.cpp floor on this box: 4.66 plain / 5.57 drafted.

## 8. Risks, caveats, open questions
1. **Windows/ROCm toolchain**: libosmos is Linux-only. The kernel layer (`kernels/`, `fq4.hip`,
   `attn_core_mg16.h`, `port.h` HIP branch), `kv_pool.c`, ledger, `draft.h`, all `src/mg/*.c`,
   `src/dflash/*.c`, `src/q4x/dflash*.c` are portable (HIP runtime C API + std C). Linux-specific
   (would NOT port as-is): HSA memory pools, mmap/MADV, `/proc/meminfo`, O_DIRECT, pread/fadvise,
   openat hardening, KFD sync tuning, `ttm pages_limit`, XRT NPU. Stage 0 step 1 proves the
   gfx1151 wmma-iu8/sudot4 builtins exist on gufo-win's toolchain before anything depends on them.
2. **Residency budget**: "4.06 GiB @1M" / "25.0 GiB resident" assume Q4_1 global KV + F16 SWA rings on
   Linux unified memory. On a 128 GB Windows box with WDDM overhead the budget needs re-derivation;
   there is no `ttm`-style headroom control. (Box sees 31.6 GB system side + ~96 GB GPU carve.)
3. **Drafter arch mismatch**: local = `dflash` (llama.cpp keys, Q8_0 2.96 GB), libosmos pins `dflash2`
   (B=16 1.88 GB). Both loaders exist in libosmos; gufo-win's `dflash.cpp` reads `dflash.*`. Reconcile
   at Stage 2 — likely load the local file via the llama.cpp-key path.
4. **Tokenizer is net-new**: no o200k/inkling2 anywhere in gufo-win. This is the first hard Stage-1 item.
5. **Per-layer RoPE theta**: no existing gufo-win kernel does per-layer theta (500k local / NoPE global).
6. **Chat template**: libosmos hand-codes Harmony/ATEM (always-reason); the GGUF embeds a jinja
   template. Decide which drives gufo-win at Stage 1.
7. **Vision deferred**: no local mmproj; Stage 3 needs a download.
8. **Bit-exactness is optional**: if gufo-win doesn't need 0-ULP, several constraints relax — but keep
   the FMA ordering + xsum if you do.

## 9. Session checkpoint (2026-12-19, resume here)

### Committed on `main`
- `9b8a096e9` Stage 0: `GUFO_WITH_MUSE` CMake option, `src/models/muse_glimmer/` scaffold
  (`engine.{hpp,cpp}`, `text_runner.{hpp,cpp}`, `main.cpp`, `CMakeLists.txt`), `inference_backend.cpp`
  dispatch arm, `gufo-muse` driver. `gufo.exe` relinked and proven to load the trunk GGUF
  (`/health` 200, `/v1/models` OK; `/v1/chat/completions` 404 because generation is not wired).
- `5ad36a12a` inkling2 tokenizer in `src/models/qwen/tokenizer.{hpp,cpp}` (`PreTokenizer::kInkling2`,
  `Inkling2PieceEnd`, no NFC) + `gufo-muse --tokenize[-file]`; 27/27 exact IDs vs llama.cpp b13525.

### Current scaffold facts (what Stage 1 extends)
- `engine.hpp`: `Config { layers, hidden, ffn, heads, kv_heads, head_dim, context, rope_freq_base,
  sliding_window, norm_epsilon, logit_softcapping, logit_scale, pre_tokenizer }` + `LoadGeometry`.
  No per-layer SWA pattern yet and no vocab field yet.
- `text_runner.hpp`: `ServeConfig { Drafting{kOff,kDFlash}; max_context; dflash_model_path;
  max_draft_tokens }`, `IsMuseArchitecture` (`arch == "muse-glimmer"`), `CreateTextRunner`.
- `text_runner.cpp`: `Model { config, geometry, limit, model_id }`; `State { model, vector<int32> kv,
  uint32 position_ }`; `Runner` implements Descriptor / ResourceClaim / SupportedPlans / CreateState /
  CheckpointPosition; `Tokenize`, `Decode`, `RenderAndTokenize`, `Prefill`, `SelectNext`, `Advance`
  call `NotImplemented(...)`. `CreateTextRunner` opens GGUF, `LoadGeometry`, rejects kDFlash without
  `--draft-model`, sets `limit=context` and `model_id`, and does NOT create a tokenizer yet.
- `CMakeLists.txt`: `gufo_muse_glimmer` STATIC (`engine.cpp text_runner.cpp`), links PUBLIC
  `gufo_core hip::host roc::hipblas`; `gufo-muse` exe compiles `main.cpp` + the three
  `src/cli/serve/*.cpp` it needs. New `.hip` files follow the `qwen36_a3b` pattern: add to target,
  `set_source_files_properties(<files> PROPERTIES LANGUAGE HIP)`, target option
  `$<$<COMPILE_LANGUAGE:HIP>:-O3;-Wno-unused-command-line-argument>`.

### Stage-1 decisions already made (not yet coded)
- **Runtime shape**: new `src/models/muse_glimmer/runtime.{hpp,cpp}` (or extend `engine.*`) holding the
  VRAM weights + forward/prefill/decode; new `harmony.{hpp,cpp}` (or in `text_runner.cpp`) for the
  chat renderer; `text_runner.cpp` wires `Runner` + `QwenTokenizer`.
- **Weights in VRAM** (user: "it needs to load in VRAM not RAM"): host-dequantize each Q4_K tensor
  (144 B / 256 elems; `quant::DequantizeQ4_K(row_ptr, float_buf, cols)`, cols multiple of 256), own
  float->F16 helper (`Fp16ToFloat(uint16_t)` exists in `src/core/quant/ggml_dequant.hpp`, no inverse),
  `hipMalloc` + `hipMemcpy` to device, free host staging; F32 norms uploaded raw; keep the GGUF reader
  alive until uploads finish, then release it (mmap). Estimated F16 total ~55 GB (fits ~113 GB carve);
  largest staging tensor ~531 MB F32. No persistent host copy.
- **GEMM convention** (from `qwen36_a3b/prefill.cpp`): weight row-major `[out][in]`, call
  `hipblasGemmEx(handle, HIPBLAS_OP_T, HIPBLAS_OP_N, m=out, n=tokens, k=in, &one, w, HIP_R_16F, in,
  x, HIP_R_16F, in, &zero, out, HIP_R_32F, out, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT)`; `beta=0`
  first, `beta=1` to accumulate; `hipblasSetStream(h, stream)`. Error helpers: `Ok(hipError_t,...)`,
  `Blas(hipblasStatus_t,...)`.
- **Forward (verified against libosmos `hip_mg_layer.c`/`hip_mg_step.c`)**:
  1. `h = embed[token]`; weightless RMSNorm `h *= rsqrt(mean(h^2)+1e-5)`.
  2. `xn = RMSNorm(h, attn_norm, 1e-5)`; `q = xn@attn_q^T` (4096), `k = xn@attn_k^T` (256),
     `v = xn@attn_v^T` (256, no norm/rope), `gate = xn@attn_gate^T` (4096).
  3. per-head (128) QK-RMSNorm: `hd *= rsqrt(mean(hd^2)+1e-5) * attn_{q,k}_norm`.
  4. SWA layers: RoPE adjacent pairs (2d, 2d+1), `invfreq[d] = 1/500000^(2d/128)`; global layers: NoPE.
  5. KV: SWA = ring window 2048 (39 layers), global = full 0..pos (13 layers), F16 fine.
  6. GQA 32 Q heads / 2 KV heads (16 Q per KV), scale `1/sqrt(128)`, softmax, per-element gate
     `out[h*128+d] *= sigmoid(gate[h*128+d])`; `y = att@attn_output^T` (4096 -> 6656).
  7. Post-attn norm eps **1e-8** (`MG_POST_NORM_EPS`) on `y` with `post_attention_norm`; `h += yp`.
  8. `xn = RMSNorm(h, ffn_norm, 1e-5)`; `ga = xn@ffn_gate^T`, `up = xn@ffn_up^T` (19968 each);
     `act = silu(ga)*up`; `y = act@ffn_down^T` (19968 -> 6656).
  9. Post-FFN norm eps 1e-8 with `post_ffw_norm`; `h += yp`; next pre-norm weight is the next layer's
     `attn_norm`, after layer 52 `output_norm`.
  10. `logits = xn@output.weight^T` (6656 -> 202048);
      `logits = 20 * tanh((logits * 0.1961161345243454) / 20)`.
- **Layer pattern**: GGUF `muse-glimmer.sliding_window_pattern` is a bool array `[T,T,T,F]x13`
  (52 entries). `GgufMetadataValue` handles bool vectors? — `GgufReader` currently does NOT expose a
  bool-vector alternative (see Stage 0 note); either extend the reader or fall back to
  `(layer % 4) != 3` after validating the key's presence/type.
- **Chat template**: Harmony/ATEM hand-coded from libosmos `chat_muse.c` + `chat_muse_tools.c`
  (strings already captured in sections above / in git history of this doc). BOS `<|begin_of_text|>`
  (200000), tokens `<|start|>` 200022, `<|message|>` 200023, `<|eot|>` 200008, `<|eom|>` 200007,
  eos `<|end_of_text|>` 200001. Stop generation on `<|eot|>`/`<|eom|>` (verify via
  `FindSpecialToken`; `IsStopToken` only covers eos/endoftext). Last prompt ends `<|start|>assistant`.
  Reasoning effort map: low=8, medium=32, high=256, xhigh=512 (default xhigh; `<|start|>` header text
  `Reasoning strength: N.`).
- **Runner wiring to do**: `CreateTextRunner` builds `QwenTokenizer::CreateFromGguf` (check
  `TokenizerOptions.add_bos` default false vs GGUF `add_bos_token=True` against the oracle);
  `Tokenize = Encode(text)`; `Decode = Decode(span)`; `RenderAndTokenize = Harmony + Encode`;
  `Prefill` validates `offset == position`, `offset < prompt.size()`, `prompt.size() <= limit`, runs a
  chunk (`min(max_input_tokens, remaining, kPrefillStep)` e.g. 256–512 tokens), returns
  `{.consumed_tokens = n, .decode_ready = offset + n == prompt.size()}`; `SelectNext` checks
  `position >= limit` -> `{.stop=true, .piece={}}` (no `.token`), samples via
  `SamplerState::Sample(std::span<const float>)`, stop token -> `{.stop=true, .token=0, .piece={}}`,
  else `{.stop=false, .token=id, .piece=tokenizer->DecodeTokenCopy(id)}`; `Advance` runs one forward
  and advances position; `PreviewFirstToken = SelectNext`; failures call `Invalidate()` then throw
  (`runtime_error("Muse-Glimmer prefill: " + error)` / `Check`-style). Keep `prefix_reuse=false` and
  snapshots/fork off for Stage 1.

### Next concrete actions
1. Add `sliding_window_pattern` to `Config`/`LoadGeometry` (and `vocab` from
   `muse-glimmer.vocab_size` or tokenizer).
2. Write `runtime.hpp/cpp` + `kernels.hip` (weight upload/binding, RMSNorm, RoPE SWA, QK-norm, gated
   GQA attention over SWA ring/global KV, SwiGLU, softcap logits; prefill chunk + single-token decode).
3. Write `harmony.hpp/cpp` (system header, escaped instructions with `Reasoning effort` ->
   `Reasoning strength` in 4 casings, tool defs JSON, recipients list, message roles, `to=self`
   thought split via `<|eom|>`, `<atem:function_calls>`, escaping `<|` -> `< |`, `<image>`/`<video>`
   -> `< image>`/`< video>`).
4. Wire `Runner` in `text_runner.cpp`; build `gufo` and `gufo-muse` targets in
   `build/release` (Ninja; clang++ at `C:/TheRock/build/lib/llvm/bin/clang++.exe`; PATH may need
   `C:\TheRock\build\bin`).
5. Smoke `gufo-muse`, then launch `gufo.exe serve --host 127.0.0.1 --port 8898 llm --model <trunk>`
   and compare a greedy completion against the oracle
   (`engine-muse\llama-server.exe -m <trunk> --port <alt> -c 4096 --no-warmup`); stop both after.
6. Update this plan + run `python tools/ci/check-local-paths.py --staged`; commit only
   `src/models/muse_glimmer/`, `src/models/qwen/tokenizer.*`, `src/cli/serve/inference_backend.cpp`,
   `CMakeLists.txt`, `docs/models/muse-glimmer/PORT-PLAN.md` (never the user's unrelated files listed
   in git status).

### Environment notes
- Trunk: `%USERPROFILE%\models\muse-glimmer-1.5-30b\Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (14.61 GB);
  drafter `MTP\dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` (Stage 2).
- Oracle: `C:\dev\llama\engine-muse\llama-server.exe` (llama.cpp b13525, arch `dflash`).
- libosmos clone: `C:\dev\llama\libosmos`.
- `src/cli/serve/inference_backend.cpp` dispatch arm keyed on `IsMuseArchitecture`; gufo serve drives
  `TextModelRunner` (Prefill -> SelectNext -> Advance loop; sampler in `src/core/sampling.hpp`).
- Do not stage user's pre-existing dirty files: `docs/models/qwen4-35b-a3b/{EXPERIMENTS.md,
  TTFT-ANATOMY.md}`, `fetch-qwen4-35b.ps1`, `gufo-desk/*`, `tools/serving/ttft-probe/probe-turn.ps1`.
- Commit hook rejects local absolute paths (user profile dir, the llama checkout root, drive root)
  in tracked files - keep `PORT-PLAN.md` and code comments path-clean (use `%USERPROFILE%`,
  `C:\dev\llama`, relative paths).
