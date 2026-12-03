# llama.cpp b12942 (1.1.0-dev) audit — AutoTuner v5.7.0

Checked 2026-12-03 against upstream **b12942** (`1.1.0-dev`, commit `111f42974`)
and freshly compiled Windows x64 Vulkan (MSVC 19.52) and HIP (Clang 21.0.0,
ROCm 7.2, `gfx1201`) prerelease builds. The
[b12900…b12942 comparison](https://github.com/ggml-org/llama.cpp/compare/b12900...b12942)
contains **42 commits**. See the [binary/CLI manifest](llama-b12942-server-flags.json).

## Fresh Windows prerelease builds (`building llama.cpp/`)

Both mainline prerelease variants were built cleanly from scratch with exact
`-Tag b12942`:

- **Vulkan:** `L:\LAB\ai-local\b12942_vulkan_llama.cpp\build\bin\Release\llama-server.exe`
  (`version: 1.1.0-dev (build 12942, commit 111f42974)`, MSVC 19.52)
- **HIP (ROCm 7.2, `gfx1201`):** `L:\LAB\ai-local\b12942_hip_llama.cpp\build\bin\llama-server.exe`
  (`version: 1.1.0-dev (build 12942, commit 111f42974)`, Clang 21.0.0; multi-GPU
  `ROCm0: AI PRO R9700 + ROCm1: RX 9070 XT` semantic check passed)

## CLI flags & upstream feature audit

Both compiled `b12942` Vulkan and HIP binaries expose **430 option names / 344
long options** (0 added / 0 removed vs. `b12900`; identical `--help` SHA-256
`d56492216fc0c9d191325276436941a8e2e19345f655f37698f7b8a1c74498bf`). Every
profile `extra_args` flag is validated against `llama-b12942-server-flags.json`.

Notable non-CLI server/backend changes in `b12900…b12942`:

- **b12901 (`#33391`) & b12908 (`#33211`):** background shell tasks in
  `llama-server` (`/tools/tasks*`, gated on existing `--tools`) and Llama Chat UI.
- **b12903 (`#33439`):** HTTP JSON API accepts `"repetition_penalty"` as an
  alias for `"repeat_penalty"` (CLI flag remains `--repeat-penalty`).
- **b12904 (`#32528`), b12909 (`#32915`), b12916 (`#33197`), b12930 (`#32957`):**
  Vulkan AMD CM1 int8 MMQ folding, IQ1/IQ2/IQ3 storage buffer grids, short-row
  softmax/sum_rows, and `topk_moe` bias support (used by models like Amazon Ergo).
- **b12911 (`#32930`):** CUDA/HIP MMA Flash Attention kernel enabled for
  maskless attention on RDNA GPUs.
- **b12921 (`#33305`):** internal decision-model API refactor.
- **b12935 (`#33514`):** native Olala channel/tool chat parser (`common/parsers/olala.cpp`).
- **b12941 (`#33510`):** DeepSeek-V4 FP8 block-scale recognition in converter.

## New architectures, model profiles & build floors

| Architecture / Model | Build | PR | Action |
|---|---|---|---|
| `ergo` (Amazon-FMR/Ergo 1.1T-A55B MoE, 1M, SWA-512 + NoPE every 4th) | b12938 | #33485 | Added `settings/ergo.yaml` (`arch_authoritative`, temp 1.0, top_p 0.99, `--jinja`, 1M), `_ARCH_MIN_BUILD`, `_KNOWN_MOE_ARCHS`; verified 16/64 full-attention SWA KV math |
| `clef-omni` / `cloudflare-clef-omni` (Cloudflare Clef-Omni 30B-A3B MoE decision model) | b12920 | #33354 | Added `settings/clef-omni.yaml` (`arch_authoritative`, `/v1/systemone`, text/image/audio), `_ARCH_MIN_BUILD`, `_DECISION_TYPE_MIN_BUILD`, `_KNOWN_MOE_ARCHS`, and `single_batch_prompt_tokens` (`8192`) |
| `olala` (OVHaiLLM Olala v1.0 mini 7A1B Mamba-3 MIMO + differential TPA MoE) | parser b12935 / arch open | #33514 / #33432 | Added `settings/olala.yaml` (temp 0.8, top_p 0.9, top_k 40, `--jinja`, 32K) and `_KNOWN_MOE_ARCHS`; gated on `attention.tpa_rank` (not `"olala"`, which is already present in `b12935+` via the chat parser) |

## Old blockers re-checked on b12942

- **LIFTED — GLM-5.3-Flash (`glm5-next`, `settings/glm-5_3_flash.yaml`):**
  Mainline llama.cpp merged `glm5-next` text + `glm5v` vision in **b11279**
  (PR #27773), embedded MTP in **b11474** (PR #29928), and full 1M QSA/DSA
  context without `kq_mask` in PR #31009. The stale August 2026
  `required_runtime_markers: [glm5next]` gate (which rejected every mainline
  binary because mainline uses hyphenated `glm5-next`) and the 262k context cap
  have been removed; `min_llama_build: 11279`, `max_context: 1048576`,
  `_ARCH_MIN_BUILD["glm5-next"]`, `_MMPROJ_PROJECTOR_MIN_BUILD["glm5v"]`, and
  `_MIN_GLM5_NEXT_MTP_BUILD = 11474` now govern mainline builds, while legacy
  pre-mainline `glm5next` (unmerged PR #27752) GGUFs remain cleanly guarded.
- **Kept — Qwen3.8-Flash-Next (`qwen4exp`) `draft-mtp`:** live-retested on
  fresh `b12942` HIP and Vulkan with `Qwen3.8-Flash-Next-UD-Q2_K_XL` +
  `mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf`; both backends still abort at draft
  context init with `GGML_ASSERT(buffer) failed` in `ggml-backend.cpp:346`.
  Bumped `_QWEN4EXP_MTP_HEAD_VERIFIED_BUILD = 12942`.
- **Kept — Multi-stream DFlash (`dflash.target_hidden_size`, Raon-1 Mini):**
  `src/models/dflash.cpp` in `b12942` still ignores `target_hidden_size`.
  Bumped `_DFLASH_TARGET_HIDDEN_SIZE_VERIFIED_BUILD = 12942`.
- **Kept — Vulkan FP8 KV (`f8_e4m3`, issue #32315):** `pipeline_set_rows` in
  `ggml-vulkan.cpp` at `b12942` still has no `GGML_TYPE_F8_E4M3` pipeline.
- **Kept — SenseNova-Loop (`sensenova_loop`, PR #32588) & Raon-1 Nano
  (`raon1nano`, PR #32200):** both upstream PRs remain open at `b12942`;
  neither marker is present in the compiled `b12942` binaries.
- **Kept — ROCmFPX (`PR #24185`) & PrismML `PQ2_0`/`PTQ1_0` (`issue #29058`):**
  `ggml_type` enum remains `0..43` (`GGML_TYPE_COUNT = 44`) in `b12942`.
