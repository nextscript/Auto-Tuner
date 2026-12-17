# llama.cpp b13414 Audit (AutoTuner v5.8.1)

**Audited upstream range:** `b13265` (`d6d4bb970`, 1.1.1-dev) → `b13414` (`ce8635e3e`, 1.2.0-dev) — **149 commits**.  
**Local Windows x64 binaries verified:**
- **Vulkan:** `L:\LAB\ai-local\b13414_vulkan_llama.cpp\build\bin\Release\llama-server.exe` (`version: 1.2.0-dev (build 13414, commit ce8635e3e)`, `MSVC 19.52.37032.0`, SHA-256 `b10430c7bfbc4a283895044ffed51f8ed24b6e79824386fa711e02a6dbf29ffb2`)
- **HIP (ROCm 7.2, `gfx1201`):** `L:\LAB\ai-local\b13414_hip_llama.cpp\build\bin\llama-server.exe` (`version: 1.2.0-dev (build 13414, commit ce8635e3e)`, `Clang 21.0.0`, SHA-256 `8b7526c3be460c7606079824386fa711e02a6dbf29ffb27ac1ffb08fe4fff6fc`)
- **Parity:** `--help` is byte-identical across Vulkan and HIP (`432` flags; manifest committed in [docs/llama-b13414-server-flags.json](llama-b13414-server-flags.json)).

---

## 1. CLI Flag Diff (`b13265` → `b13414`)

- **Removed:** `0` (all existing AutoTuner flags remain valid).
- **Added (`4`, PR `#32303` / `b13372` persistent disk prompt cache):**
  - `-cdisk`, `--cache-disk PATH` (`LLAMA_ARG_CACHE_DISK`)
  - `--cache-disk-max-size N` (`LLAMA_ARG_CACHE_DISK_MAX_SIZE`)
  - `--cache-disk-min-tokens N` (`LLAMA_ARG_CACHE_DISK_MIN_TOKENS`)
- **AutoTuner changes:** Registered all 4 flags in `_ARG_FLAGS_WITH_VALUES`, linked `{"-cdisk", "--cache-disk"}` in `_FLAG_ALIAS_GROUPS`, and added `RuntimeCapabilities.supports_cache_disk`.

---

## 2. Old Blockers Re-Verified in `b13414`

### Resolved in `b13266..b13414`
| Item | Upstream PR / Build | AutoTuner Action |
|---|---|---|
| `PTQ1_0` ternary group-128 (`ggml_type 143`, `file_type 129`) | PR `#29672` (`b13279`, CPU backend) | Fixed false ROCmFPX collision on `file_type 129`, allowed `PTQ1_0` on mainline `b13279+` and PrismML fork via `_ptq1_0_block_reason()`, added `PTQ1_0` quant detection in `scanner.py`. `PQ2_0` (`142`) stays PrismML-fork-only. |
| `qwen4exp` Hadamard-folded weights (`prism.hadamard.*`) | PR `#34647` (`b13323`) | Added `_MIN_QWEN4EXP_PRISM_HADAMARD_BUILD = 13323` gate in `_prism_hadamard_block_reason()`. |
| `Qwen4-35B-A3B` DFlash2 feature tap (`dflash.target_feature_tap = "attn_input"`) | PR `#33695` (`b13382`) | Added `_MIN_QWEN4_DFLASH_ATTN_TAP_BUILD = 13382` gate + advisory warning for legacy pre-`#33695` Qwen4 DFlash2 GGUFs lacking `target_feature_tap` (live-confirmed `78/327 = 23.8%` acceptance on `b13414` Vulkan without the key). |
| ROCm/HIP LLVM 21 segfault in `gated-delta-net-mma.cu` | PR `#34354` (`b13307`) | Fixed upstream in `b13414` HIP builds. |

### Still Open in `b13414`
- **Qwen4 Windows ROCm 7.2 HIP graphs (`amdhip64_7.dll+0x11897f`):** `ggml/src/ggml-cuda/graph.cuh` had **0 commits** between `b13075` and `b13414`. An 8-prompt smoke test on `Qwen4-35B-A3B-UD-Q6_K_XL` without `GGML_CUDA_DISABLE_GRAPHS=1` passed (`70–120 tok/s`), but because the crash is intermittent and unpatched upstream, AutoTuner keeps `GGML_CUDA_DISABLE_GRAPHS=1` active on HIP (`_QWEN4_HIP_DISABLE_GRAPHS_VERIFIED_BUILD = 13414`).
- **Legacy `Qwen3.8-Flash-Next` preview MTP head:** Still aborts in `ggml-backend.cpp:346` (`_QWEN4EXP_MTP_HEAD_VERIFIED_BUILD = 13414`).
- **Multi-stream DFlash `dflash.target_hidden_size` (Raon-1 Mini):** Unused in mainline `src/models/dflash.cpp` (`_DFLASH_TARGET_HIDDEN_SIZE_VERIFIED_BUILD = 13414`).
- **Kolibri-1.1 / Bienenelfe 1.1 (`PR #32891`):** `leading_dense_block_count`, `ROUND_NVFP4`, and `kv_source_map` remain fork-only (`k11_b*`).
- **Other unchanged guards:** Windows AMD Adrenalin Vulkan FA flip guard (`eAmdProprietary`), Vulkan FP8 KV (`F8_E4M3` absent from `SET_ROWS`), `qwen4exp` FP8 KV, `--reasoning-budget-min`, Raon-1 Nano MTP (`blk.24`), SenseNova-Loop, Olala, ERNIE 5.5, GigaChat 3.5/4, ROCmFPX (`100..111`), PrismML `PQ2_0` (`142`), DiffusionGemma, TurboQuant `Q2_0M`/`Q2_1`, SSD MoE host cache (`--moe-cache-host-mib`), Ling 3.x VL RoPE (`#33079`).

---

## 3. Build Scripts & Latest Feature Audit (`building llama.cpp/`)

All 22 build recipes in `building llama.cpp/` and the local `b13414` Vulkan & HIP `CMakeCache.txt` files were audited against the 5 key upstream features:

1. **Vulkan Codegen / Epilogue Fusion (`e3ddd015d`, PR `#33412`):**
   - **CMake finding:** Upstream `b13414` has **no** `GGML_VULKAN_CODEGEN` CMake flag (that name only appeared in the draft PR description). `ggml/src/ggml-vulkan/CMakeLists.txt` compiles `ggml-vulkan-codegen.cpp` and links embedded Shaderc (`ggml_vk_add_shaderc()` → `build/vk-shaderc/lib/Release/shaderc_combined.lib`, `197.9 MB`, statically linked via `GGML_VULKAN_SHADERC_SHARED=OFF`) **unconditionally** into every Vulkan build. Runtime epilogue fusion is **ON by default** (disable via `GGML_VK_DISABLE_CODEGEN=1`, inspect via `GGML_VK_CODEGEN_VERBOSE=1`).
   - **Live verification:** Running `b13414_vulkan_llama.cpp` with `GGML_VK_CODEGEN_VERBOSE=1` actively compiled fused epilogue pipelines (`rms_norm_f32_512_ep0`, `rms_norm_f32_128_ep1` fusing RMSNorm + weight multiply + RoPE, `rms_norm_f32_128_ep2`) in ~27–29 ms.
   - **Recipe hardening (`windows_llama_build_common.ps1`):** Added `shaderc-toolchain.cmake` cleanup to `Reset-StaleVulkanShaderBuildState` and automatic embedded-Shaderc / codegen verification to `Test-LlamaBuildOutput`.
2. **Qwen4 Q6_K + MTP (`d316259b1` PR `#34202` in `b13338` + `a105b1924` PR `#33702` in `b13004`):**
   - Both commits are compiled into both `b13414` Vulkan and HIP builds (no CMake flag required).
   - Draft contexts share target compute buffers by default (`LLAMA_SHARE_COMPUTE_BUFFERS=0` disables), except when `moe_cache` borrows parent prefill scratch buffers (`PR #33473`, `parent->moe_cache->borrow_active()`). On `Qwen4-35B-A3B-UD-Q6_K_XL` (100% single-GPU on R9700, `n_cpu_moe=0`), shared draft compute buffers are active automatically.
3. **PLE-Convolution & QSA (`d820375bd` PR `#34164`, `e68935ee8` PR `#34476`, `d521ac526` PR `#33007`, `0dd4d2268` PR `#34421`, `9b2d8001a` PR `#33682`):**
   - **Vulkan (`b13414`):** Has **both** BF16 `conv_2d_dw_direct` (PR `#34476`) AND `ggml_internal_top_k_rows` + K/V row-list sparse FlashAttention (PR `#33007` + `#34421`) active natively on GPU.
   - **HIP (`b13414`):** Built with `GGML_CUDA_FA=ON`, `GGML_CUDA_FA_QUANTS=all`, `GGML_HIP_MMQ_MFMA=ON`, so `q8_0`/`q4_0` sparse FA decode and QSA K/V row lists are compiled and active on `gfx1201`. Note that `ggml-cuda.cu:4000` (`GGML_OP_CONV_2D_DW`) currently accepts only `F16`/`F32` (not `BF16`), so Qwen4's BF16 PLE convolution cleanly falls back via the fused-op probe to GPU `im2col + mul_mat` on HIP.
4. **Qwen4 Layer-Split (`60322a5cc`, PR `#34461` + `e4a2ac751`, PR `#34052`):**
   - Compiled unconditionally into both Vulkan and HIP builds: pins hyper-connection `rms_norm` (`"norm"`) to the layer's own GPU instead of bouncing both the residual and normalized copy across PCIe boundaries on multi-GPU layer splits.
5. **Pipelined Direct-I/O (`2ed8d0971` PR `#33698`, `e58e01624` PR `#34038`, `f8b2ea0be` PR `#33473`, `c4b6890f8` PR `#34911`):**
   - Compiled unconditionally into both Windows Vulkan and HIP builds via Win32 `ReOpenFile(..., FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED)`. Automatically engages when unpinned mmap'd host experts exceed `1.2 × available RAM` (override via `LLAMA_MOE_CACHE_DIRECT_IO=0|1`), works alongside `--load-mode dio`, reuses prefill scratch space as decode MoE cache, and separates cached expert bindings per GPU on layer splits.
- **Note on `LLAMA_BUILD_MTMD:BOOL=OFF` in `CMakeCache.txt`:** Intentional upstream behavior — `LLAMA_BUILD_MTMD` is only for standalone `mtmd` when `LLAMA_BUILD_TOOLS=OFF`; because all recipes set `LLAMA_BUILD_TOOLS=ON`, `tools/mtmd` is always built and linked into `llama-server.exe`.

---

## 4. Why Smaller Qwen Quants Can Receive Less Auto Context Than Larger Quants

Reproduced on dual-RDNA4 (`R9700 32GB + RX 9070 XT 16GB`):
1. **`Qwen4-35B-A3B-UD-Q6_K_XL` (`28.4 GB` active) vs. `UD-Q8_K_XL` (`37.7 GB` active) in `throughput`:**
   - `Q6_K_XL` fits **100% on the single 32 GB R9700** (`0.000,1.000`, `mmproj` on peer `RX 9070 XT`), eliminating cross-GPU PCIe hops (`579 → 1,642–1,718 tok/s` prefill, `59.8 → 87–100 tok/s` decode) and leaving room for `65,536` context on that card.
   - `Q8_K_XL` exceeds 32 GB so it spans **both GPUs (48 GB combined)**, reaching the `131,072` Auto target.
2. **`Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS` (`43.8 GB` active) vs. `UD-Q2_K_XL` (`46.7 GB` active):**
   - `IQ3_XXS` promotes to **100% full-GPU (`n_cpu_moe = 0`)** for **5–6× faster prefill (`112 → 578–618 tok/s`)** and `+16–24%` faster decode, leaving `57.5k–65.5k` context.
   - `UD-Q2_K_XL` must spill 6 MoE layers (`5.4 GB`) to CPU RAM anyway, which leaves extra VRAM for `131,072` context at much slower prefill speed.

This is intentional speed-first placement; raising the Context slider manually in Auto mode now smoothly trades down to Q4 KV, spills minimum expert layers, and switches the PLE/n-gram table to `--lazy-mode on` when needed.
