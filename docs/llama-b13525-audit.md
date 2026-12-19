# llama.cpp b13525 Audit, Vulkan Upgrades, NemoChonk `rs_replay` & Live Verification (AutoTuner v5.8.4)

**Audited upstream range:** `b13505` (`918ce9594`, 1.2.0-dev) → `b13525` (`a902b6a89`, 1.2.0-dev) — **20 commits**.  
**Local Windows x64 binaries verified:**
- **Vulkan:** `L:\LAB\ai-local\b13525_vulkan_llama.cpp\build\bin\Release\llama-server.exe` (`version: 1.2.0-dev (build 13525, commit a902b6a89)`, `MSVC 19.52.37032.0`, embedded Shaderc verified, SHA-256 `080fd8dfe1c853d2a4b9a098df33c3fe629d2eb23e849f32f8ed00335d6a731b`)
- **HIP (ROCm 7.2, `gfx1201`):** `L:\LAB\ai-local\b13525_hip_llama.cpp\build\bin\llama-server.exe` (`version: 1.2.0-dev (build 13525, commit a902b6a89)`, `Clang 21.0.0`, multi-GPU verified, SHA-256 `2167c37036e5f165176ce76027b01f3d81eeb05bc8db1e997d4e3792c1a83acd`)
- **Parity:** `--help` is byte-identical across local `b13525` Vulkan, `b13525` HIP, and `b13505` (`435` flags; SHA-256 `3514f70f6da1ba1c16906f44a1bfce77103999dbd9cca7c55ef852d943d478ea`; manifest committed in [docs/llama-b13525-server-flags.json](llama-b13525-server-flags.json)).

---

## 1. CLI Flag, Architecture, Projector & Env-Var Diff (`b13505` → `b13525`)

- **Removed server flags:** `0`.
- **Added server flags:** `0` (all `435` flags match `b13505`; `303/303` single-value flags and `1/1` two-value flag verified present in `tuner._ARG_FLAGS_WITH_VALUES` / `_ARG_FLAGS_WITH_TWO_VALUES`).
- **Added architectures / projectors:** `0` (all existing architectures and multimodal projectors unchanged; `LLM_ARCH_NEMOCHONK` gained recurrent rollback & `rs_replay` in `b13518`).
- **New Vulkan runtime debug/escape-hatch environment variables (`+2`):**
  - `GGML_VK_DISABLE_GRAPH_REPLAY` (`b13521`, PR `#34011`): disables Vulkan command buffer capture and replay (enabled by default).
  - `GGML_VK_DISABLE_BF16_NATIVE` (`b13523`, PR `#34878`): disables native BF16 hardware conversions in Vulkan matmul shaders (falls back to software BF16 conversion).
  - Neither requires automatic injection on dual-RDNA4; both default-on features passed live testing cleanly with large speedups.

---

## 2. Notable Upstream Changes (`b13505` → `b13525`)

### Vulkan Backend (`10` commits — major decode & MoE improvements)
- **`0e2d1bcc0` (`b13521`, PR `#34011`):** **Vulkan command buffer capture and reuse** — records repeated graphs into reusable command buffers and replays them on subsequent decode steps (up to 256 LRU-cached graphs; disable via `GGML_VK_DISABLE_GRAPH_REPLAY`).
- **`66ec94166` (`b13522`, PR `#33745`):** **Vulkan fused MoE expert kernels** — new `mul_mat_vec_moe.comp` fusing `gate+up` (`MUL_MAT_ID + GLU`) and `down + expert sum` with native `MXFP4`/`NVFP4` conversion support.
- **`6e5718293` (`b13523`, PR `#34878`):** **Vulkan BF16 `MUL_MAT`/`MUL_MAT_ID` activations & dst + BF16 `SET_ROWS`** — enables BF16 activation/output graphs on Vulkan with native or software BF16 conversion (`GGML_VK_DISABLE_BF16_NATIVE`).
- **`50e24fd01` (`b13513`, PR `#34153`):** **AMD RDNA scalar FlashAttention optimization** — improves FlashAttention throughput directly on RDNA GPUs.
- **`37ef73b56` (`b13520`, PR `#27183`):** **Graceful `VK_ERROR_DEVICE_LOST` handling** — fails the graph cleanly (including tensor-parallel all-reduce) instead of aborting the process.
- **`bdcde33a5` (`b13506`, PR `#34871`):** grows FlashAttention scratch buffers in larger steps to cut reallocations.
- **`1467ed50f` (`b13508`, PR `#34507`), `7ba3a0f95` (`b13510`, PR `#34424`), `298b8ae3f` (`b13511`, PR `#34171`), `a67758a88` (`b13512`, PR `#34335`), `fe01f8efb` (`b13507`, PR `#35034`):** narrow-N tile configs, `cm2` batch-offset alignment check, small `im2col` row optimization, `Q2_K` per-column `mul_mat_vecq` path, and codegen branch-label fix.

### HIP/CUDA, Models, MTMD & Server
- **`67c5ad3dd` (`b13518`, PR `#35206`):** **NemoChonk recurrent rollback & `rs_replay`** — adds `LLM_ARCH_NEMOCHONK` to `llm_arch_supports_rs_rollback` and `cparams.rs_replay` with Householder stride `r=3`. AutoTuner now enables `rs_replay=True` for `nemochonk` on `b13518+` (saving `draft_max × 54.19 MiB` per parallel slot: `162.6 MiB` at `np=1, draft_max=3` and `650.3 MiB` at `np=4, draft_max=3`) while keeping full state-snapshot budgeting on `b13444..b13517`.
- **`f863e4313` (`b13524`, PR `#35103`):** **CUDA/HIP MMQ re-quant of `Q2_K` to `Q8_0` on load** — accelerates `Q2_K` MMQ including HIP WMMA/MFMA on RDNA4 and CDNA.
- **`d01252fb5` (`b13514`, PR `#35195`) & `998b40928` (`b13509`, PR `#35170`):** Muse Glimmer BF16 accumulation in the vision graph and exact Transformers float32 video frame sampling.
- **`cf23f7b4b` (`b13519`, PR `#35177`):** avoids redundant SWA `ggml_cont` copies in `inkling2`.
- **`8f3abefc7` (`b13516`, PR `#26460`):** re-creates KV cache with transposed V when `-fa auto` resolves to disabled.
- **`3e3b48794` (`b13515`, PR `#34276`):** router `/v1/models` reports allocated per-slot `n_ctx` as `context_length`.
- **`075e6c75d` (`b13517`, PR `#35218`):** server drops deprecated `std::filesystem::u8path()`.
- **`a902b6a89` (`b13525`, PR `#35117`):** fixes `1 + erf` numerical cancellation in exact GELU.

---

## 3. Existing Blocker Re-Check (`b13505` → `b13525`)

| Blocker | Status in `b13525` | Evidence |
|---|---|---|
| **NemoChonk GDP recurrent rollback / `rs_replay` (`#35206`)** | **RESOLVED (`b13518`)** | Commit `67c5ad3dd` landed; AutoTuner enables `rs_replay` for `nemochonk` on `b13518+`. Live-verified `+55%` HIP MTP speedup (`30.7 → 47.7 tok/s`) and `34.95 tok/s` Vulkan MTP. |
| **Qwen4 HIP graphs crash workaround (`GGML_CUDA_DISABLE_GRAPHS=1`)** | **Still active** | `ggml/src/ggml-cuda/graph.cuh` had `0` commits in `b13505..b13525`. Bumped `_QWEN4_HIP_DISABLE_GRAPHS_VERIFIED_BUILD` to `13525`. |
| **Legacy `qwen4exp` (`Qwen3.8-Flash-Next`) MTP `GGML_ASSERT(buffer)`** | **Still open** | `ggml/src/ggml-backend.cpp` had `0` commits in `b13505..b13525`. Bumped `_QWEN4EXP_MTP_HEAD_VERIFIED_BUILD` to `13525`. |
| **Multi-stream DFlash `target_hidden_size`** | **Still open** | `src/models/dflash.cpp` had `0` commits in `b13505..b13525`. Bumped `_DFLASH_TARGET_HIDDEN_SIZE_VERIFIED_BUILD` to `13525`. |
| **Vulkan FP8 (`f8_e4m3`) KV cache (`issue #32315`)** | **Still open** | `ggml-vulkan.cpp:20021` `GGML_OP_SET_ROWS` gained `BF16` input (`#34878`) but still lacks `GGML_TYPE_F8_E4M3` destination type. |
| **NemoChonk `-sm tensor` (`#35165`) & `indexer_top_k` `n_kv_max` (`#35176`)** | **Still open** | `src/models/nemochonk.cpp` had `0` commits in `b13505..b13525`; AutoTuner keeps `-sm layer`. |
| **Fork / unmerged PRs (`kolibri-1.1` `#32891`, `quokka`, `sensenova-loop` `#32588`, `raon1-nano` `#32200`, `olala` `#33432`, `rocmfpx` `#24185`, `prism` `#29058`, `diffusiongemma` `#24427`, `moe-cache-host-mib` `#33248`, `Q2_0M`/`Q2_1` KV `#33243`)** | **Still open** | None merged in `b13505..b13525` (`git log 918ce9594..a902b6a89`). |

---

## 4. Live `llama.cpp b13525` Verification on Dual-RDNA4 (48 GB VRAM + 48 GB RAM)

| Model | Backend | Context (`KV`) | Extras | `b13505` Decode | **`b13525` Decode** | Notes |
|---|---|---|---|---:|---:|---|
| `Bienenelfe-Mini-Q6_K` (`10.03 GiB`) | Vulkan | `262,144` (`q8_0`) | — | `257.70 tok/s` | **`304.14–315.08 tok/s`** | **`+22.3%`** from Vulkan cmdbuf replay + fused MoE + RDNA FA (`9.7 s` startup) |
| `Bienenelfe-Mini-Q6_K` (`10.03 GiB`) | HIP | `262,144` (`q8_0`) | — | `156.61 tok/s` | **`155.94–157.04 tok/s`** | `4.1 s` startup, exact deterministic output parity |
| `NemoChonk-Nano-95B-UD-IQ3_XXS` (`38.56 GiB`) | HIP | `65,536` (`q4_0`) | `mmproj` + `mtp-Q8_0` | `29.24–30.70 tok/s` | **`44.87–47.72 tok/s`** | **`+55%`** from PR `#35206` `rs_replay` (`79.2–92.8%` MTP acc, `49.9 s` startup) |
| `NemoChonk-Nano-95B-UD-IQ3_XXS` (`38.56 GiB`) | Vulkan | `65,536` (`q4_0`) | `mmproj` + `mtp-Q8_0` | `14.67` / `31.38 tok/s` | **`34.95 tok/s`** | **`+11.4%`** (`84.7–86.8%` MTP acc; `12.71 tok/s` warmup → `34.95 tok/s` replay) |
| `NemoChonk-Nano-95B-UD-IQ3_XXS` (`38.56 GiB`) | Vulkan | `16,384` (`q8_0`) | `mmproj` (no draft) | — | **`40.52–40.89 tok/s`** | Full GPU, `"Red and blue."` vision verified |
| `NemoChonk-Nano-95B-UD-IQ3_XXS` (`38.56 GiB`) | HIP | `16,384` (`q8_0`) | `mmproj` (no draft) | — | **`67.23–68.33 tok/s`** | Full GPU, `"Red and blue."` vision in `1.7 s` |
| `Muse-Glimmer-1.5-30B-UD-Q5_K_XL` (`20.28 GiB`) | Vulkan | `1,048,576` (`q8_0`) | `mmproj` (BF16 acc) | `23.52–24.95 tok/s` | **`25.37–26.36 tok/s`** | **`+6–12%`** on `1M` ctx with PR `#35195` BF16 vision graph |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_S` (`131k`) | Vulkan | `131,072` (`q8_0`) | `--ple` + `mmproj` + `draft-mtp` | — | **`109.84 tok/s`** | `93.1%` MTP acc on replay (`10.42 tok/s` shader warmup → `109.84 tok/s`), `0` errors |
