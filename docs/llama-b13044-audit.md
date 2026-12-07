# llama.cpp b13044 Audit (`b13030` → `b13044`)

- **Tag / Commit:** `b13044` (`d9fdc03b8f4b7848a272fe196297f2e7c38ff630`, `1.1.1-dev`), **14 upstream commits** after `b13030` (`a0292428f`).
  - *Note on `b13045` (`330e9e899`):* tagged shortly after `b13044` and consists strictly of Apple Metal macro cleanup (PR `#33895`; zero Windows/Linux/CPU/Vulkan/HIP changes).
- **Latest stable release:** **`v1.1.1`** (`b12977`, commit `1579b0254`).
- **Local Windows x64 binaries audited (`--version`, `--help`, `--list-devices` executed on both):**
  - Vulkan: `b13044_vulkan_llama.cpp` (MSVC `19.52.37029.0`, SHA-256 `3abf52bdeaa5db9bf029768d4e8275e7f18192703f520c42f5b4e54a62392567`)
  - HIP: `b13044_hip_llama.cpp` (Clang `21.0.0`, ROCm 7.2, `gfx1201`, SHA-256 `f059f53ff193496aa55a7aa799122ba885cbefc5fbe912edd46e1806d11bf08d`, live dual-GPU semantic check `HIP MULTI GPU OK`)
  - Test hardware: Intel Core Ultra 9 285K (24C/24T, AVX2 + AVX-VNNI + BMI2) + AMD Radeon **AI PRO R9700** (32 GB, `gfx1201`, `ROCm0` / `Vulkan1`) + AMD Radeon **RX 9070 XT** (16 GB, `gfx1201`, `ROCm1` / `Vulkan0`), Windows Adrenalin `DRIVER_ID_AMD_PROPRIETARY`.
- **CLI flag parity:** `--help` output is **byte-identical** across `b13044` Vulkan, `b13044` HIP, `b13030`, `b13007`, `b12977`, and `b12942` (**430 option names / 344 long options**, 0 added, 0 removed, LF-normalized SHA-256 `d56492216fc0c9d191325276436941a8e2e19345f655f37698f7b8a1c74498bf`). See [`docs/llama-b13044-server-flags.json`](llama-b13044-server-flags.json).

---

## 1. Upstream Commits (`b13030` → `b13044`, 14 Commits)

| Commit | PR | Summary | Impact on AutoTuner |
|---|---|---|---|
| `d9fdc03b8` | `#33772` | `chat : fix empty string parameter in qwen3-coder parser` | Automatic tool-call parser fix; no CLI flag change. |
| `6606b17dd` | `#33897` / `#33927` | `common : preserve properties when oneOf or anyOf share schema root` | Automatic JSON-schema / grammar fix. |
| `90a6562cd` | `#33612` | `Pin host experts when MOE cache is enabled with -lm auto` | **`b13042+` Windows CUDA only** (not HIP/MUSA/Linux): `GGML_CUDA_REGISTER_HOST` defaults to `1`, pinning up to `total_ram/2 - 4 GiB` of host experts in place (disable via `-lm mmap`, `--no-host`, or `GGML_CUDA_REGISTER_HOST=0`). Surfaced in `runtime_capabilities_note` (`tuner.py`). |
| `56354d960` | `#33933` | `server: fix for templates dropping media marker` | Automatic multimodal template fix. |
| `0c602eb62` | `#33931` | `server : add named tool support for anthropic` | Automatic Anthropic `/v1/messages` tool-choice improvement. |
| `e07f2c6cb` | `#32728` | `sycl: XMX enablement 1/4 - XMX Compat layer` | Adds `GGML_SYCL_XMX_EMULATION` (OFF by default); SYCL-only. |
| `92158bf84` | `#32457` | `sycl: Convert the bat,ps1 script files to windows CRLF` | SYCL helper line endings. |
| `a97b37999` | `#33791` | `CUDA: speed up im2col when IC*KH*KW is small` | Automatic CUDA kernel speedup. |
| `a8fd0643e` | `#33707` | `cuda : fuse 3-op SIGMOID -> SCALE -> DSV4_HC_POST for qwen4exp` | Automatic CUDA/HIP graph fusion for `qwen4exp` (`Qwen4-35B-A3B`). |
| `8e821c729` | `#32867` | `HIP: implement a dpp path for warp_prefix_inclusive_sum` | Automatic HIP DPP kernel speedup on AMD RDNA/CDNA. |
| `04a0341f2` | `#33811` | `test-mtmd-model: Fix MSVC build` | Test-only build fix (`LLAMA_BUILD_TESTS=OFF` in recipes). |
| `d27064223` | `#33618` | `CUDA: skip the slots with id -1 in MUL_MAT_ID and ADD_ID` | Automatic CUDA/HIP MoE empty-slot speedup. |
| `845648f8a` | `#33861` | `hexagon: support for mixed quant types in fused MUL_MAT_NX` | Qualcomm Hexagon NPU backend only. |
| `527b67126` | `#33563` | `Docker: use absolute paths for tools.sh` | Docker packaging only. |

---

## 2. Source-Level Embedded MTP (`LLM_GRAPH_TYPE_DECODER_MTP`) Audit (`b13044`)

Live testing of `GLM-OCR-Q8_0.gguf` (`glm4`, `glm4.nextn_predict_layers = 1`) exposed that passing `--spec-type draft-mtp` aborts `llama_init_from_model` with `invalid unordered_map<K, T> key` on both Vulkan and HIP. Auditing every file in `b13044`'s `src/models/*.cpp` yielded two exact groups:

- **20 architectures with real `LLM_GRAPH_TYPE_DECODER_MTP` support:** `bailingmoe3`, `cohere2moe`, `deepseek2`, `deepseek32`, `deepseek4`, `deepseek41`, `glm-dsa`, `glm4-moe`, `glm5-next`, `hy-v3`, `hy-v4-flash`, `mellum`, `mimo2`, `nemotron-h-moe`, `qwen35`, `qwen35moe`, `qwen3next`, `qwen4exp` (official `qwen4` pre-tokenizer), `step35`, `xing4-0` (plus `sensenova-loop` in PR `#32588` and `raon1nano` in `krafton-ai/llama.cpp`).
- **5 skip-only `NextN` architectures (`TENSOR_SKIP`, `nextn_flags=False`, NO `DECODER_MTP` graph):**
  - `bailingmoe2` (`bailingmoe2.cpp`)
  - `dots3note` (`dots3note.cpp`)
  - `exaone-moe` (`exaone-moe.cpp`)
  - `exaone4` (`exaone4.cpp`)
  - `glm4` (`glm4.cpp` — e.g. `GLM-OCR-Q8_0.gguf`)

`tuner.embedded_mtp_draft_unusable()` now guards all 5 skip-only architectures (in addition to legacy `qwen4exp` preview MTP): suppresses `--spec-type draft-mtp`, avoids charging an unused F16 MTP KV layer in `compute_config()`, and surfaces an informational note in `check_model_build()`.

---

## 3. Blocker Re-Verification on `b13044`

| Blocker | Upstream Ref | Status on `b13044` |
|---|---|---|
| Legacy preview `qwen4exp` MTP head (`mtp-Qwen3.8-Flash-Next-*.gguf`) | `ggml-backend.cpp:346` | **Still open.** Bumped `_QWEN4EXP_MTP_HEAD_VERIFIED_BUILD = 13044`. |
| Multi-stream DFlash (`dflash.target_hidden_size`) | `src/models/dflash.cpp` | **Still open** on mainline (`target_hidden_size` absent in `b13044`). Bumped `_DFLASH_TARGET_HIDDEN_SIZE_VERIFIED_BUILD = 13044`. Allowed automatically when binary marker `dflash 'target_hidden_size' must be positive` is present (e.g. `krafton-ai/llama.cpp` `rn_b11729` — live-verified **92.3% acceptance** on `raon-1-mini-preview-Q6_K`). |
| `GGML_TYPE_COUNT` (`F8_E4M3 = 43`) | `ggml/include/ggml.h` | Updated `_rocmfpx_block_reason` range message from `[0, 43)` to `[0, 44)`. |
| Vulkan FA flip shader on Windows AMD Adrenalin | `ggml-vulkan.cpp` (`PR #33683`) | **Still guarded** (`driver_id != eAmdProprietary`); AutoTuner keeps `GGML_VK_FORCE_FA_FLIP` unset. |
| Vulkan FP8 KV (`F8_E4M3` in `SET_ROWS`) | Issue `#32315` | **Still open** (`F8_E4M3` absent in `ggml_vk_set_rows`). |
| Minimum thinking-token floor (`--reasoning-budget-min`) | `common/arg.cpp` | **Still absent** on mainline (fail-closed `False`). |
| `DeepSeek-OCR` / `DeepSeek-OCR 2` | PR `#17400` | **MERGED** (`2026-07-08`; `PROJECTOR_TYPE_DEEPSEEKOCR{,2}` present in `tools/mtmd/mtmd-graph.cpp`). Retired `ocr_{vulkan,hip}_llama_build.ps1` and local `ocr_b17400_vulkan_llama.cpp` after live-verifying all 4 OCR models on `b13044`. |
| `ROCmFPX` quant formats (`Agnes-3.0-Flash`) | PR `#24185` | **Still open** on mainline; rebuilt `ROCmFPX/ROCmFPX` `120141f1f` (`fpx_b12501`), zero downstream patches needed (PR `#58` RDNA4 MMQ fallback + PR `#31` Windows prefetch fix merged upstream). |
| `PrismML PQ2_0 / PTQ1_0` (`Ternary-Bonsai-2-27B`) | Issue `#29058` | **Still open** on mainline; rebuilt `PrismML-Eng/llama.cpp` `prism-b12303-ba8becb` (`2b_b12303`). |
| `DiffusionGemma` | PR `#24427` | **Still open** on mainline; `d_b9781` Vulkan + HIP verified after removing unsupported `-a` flag from `build_diffusion_server_command()`. |
| `SenseNova-Loop` (`sensenova_loop`) | PR `#32588` | **Still open** on mainline; added `sensenova_loop_{vulkan,hip}_llama_build.ps1` (`sn_b12949`, `b7146929e`). Canonical `hyper_connection.*` keys required (v1 `mhc.*` keys rejected cleanly pre-launch). |
| `Raon-1 Nano` (`raon1nano`) | PR `#32200` | **Still open** on mainline and PR `#32200` lacks `blk.24` MTP loading (`520` vs `497` tensors). Added `raon1nano_{vulkan,hip}_llama_build.ps1` pinned to official `krafton-ai/llama.cpp` `raon-1-nano` (`b66263588`, `rn_b11729`) + minimal HIP `hip.h` compat patch (`krafton-raon1nano-hip-compat.patch`). |
| `OVHaiLLM Olala` (`attention.tpa_rank`) | PR `#33432` | **Still open**. |
| MoE SSD host cache (`--moe-cache-host-mib`) | PR `#33248` | **Still open**. |
| `Q2_0M` / `Q2_1` KV cache | PR `#33243` | **Still open**. |

---

## 4. Rebuilt Windows `llama.cpp` Matrix (`16` Active Builds, 8 Vulkan/HIP Pairs)

| Pair | Source / Ref | Commit | Version / Build | Vulkan Folder | HIP Folder |
|---|---|---|---|---|---|
| Mainline prerelease | `ggml-org/llama.cpp` tag `b13044` | `d9fdc03b8` | `1.1.1-dev` (`b13044`) | `b13044_vulkan_llama.cpp` | `b13044_hip_llama.cpp` |
| Mainline stable | `ggml-org/llama.cpp` tag `v1.1.1` | `1579b0254` | `1.1.1` (`b12977`) | `1.1.1_vulkan_llama.cpp` | `1.1.1_hip_llama.cpp` |
| ROCmFPX | `ROCmFPX/ROCmFPX` `main` | `120141f1f` | `0.6.0-dev` (`b12501`) | `fpx_b12501_vulkan_llama.cpp` | `fpx_b12501_hip_llama.cpp` |
| PrismML Ternary/Bonsai | `PrismML-Eng/llama.cpp` `prism-b12303-ba8becb` | `ba8becbe8` | `0.7.0-dev` (`b12303`) | `2b_b12303_vulkan_llama.cpp` | `2b_b12303_hip_llama.cpp` |
| TurboQuant KV | `TheTom/llama-cpp-turboquant` | `f7c3638e8` | build `10943` (base `b10298`) | `tq_b10943_vulkan_llama.cpp` | `tq_b10943_hip_llama.cpp` |
| DiffusionGemma | `ggml-org/llama.cpp` PR `#24427` | `dd0cf0445` | build `9821` (base `b9781`) | `d_b9781_vulkan_llama.cpp` | `d_b9781_hip_llama.cpp` |
| SenseNova-Loop | `ggml-org/llama.cpp` PR `#32588` | `b7146929e` | `1.1.0-dev` (`b12952`, base `b12949`) | `sn_b12949_vulkan_llama.cpp` | `sn_b12949_hip_llama.cpp` |
| Raon-1 Nano (+ MTP / DFlash) | `krafton-ai/llama.cpp` `raon-1-nano` | `b66263588` | `0.7.0-dev` (`b11909`, base `b11729`) | `rn_b11729_vulkan_llama.cpp` | `rn_b11729_hip_llama.cpp` |

*(Plus `voicelab_llama.cpp-omni` (`tc-mb/llama.cpp-omni`, `64d092c`), preserved for `L:\VOICELAB`.)*
