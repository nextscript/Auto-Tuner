# llama.cpp b13435 Audit & DeepSeek-V4.1-Flash Live Tuning (AutoTuner v5.8.2)

**Audited upstream range:** `b13414` (`ce8635e3e`, 1.2.0-dev) → `b13435` (`0c93da0d7`, 1.2.0-dev) — **21 commits**.  
**Local Windows x64 binaries verified:**
- **Vulkan:** `L:\LAB\ai-local\b13435_vulkan_llama.cpp\build\bin\Release\llama-server.exe` (`version: 1.2.0-dev (build 13435, commit 0c93da0d7)`, `MSVC 19.52.37032.0`, SHA-256 `e227b156a3247be5415b19f4c4b802fe7515725863d9c00e3ad39c8b9313027d`)
- **HIP (ROCm 7.2, `gfx1201`):** `L:\LAB\ai-local\b13435_hip_llama.cpp\build\bin\llama-server.exe` (`version: 1.2.0-dev (build 13435, commit 0c93da0d7)`, `Clang 21.0.0`, SHA-256 `fe2a936dd25f50dd2f6d15f7ad8119b4e7b9f98c7e7a603f36c5757176b824a7`)
- **Parity:** `--help` is byte-identical across Vulkan and HIP (`433` flags; SHA-256 `7057ed3cc45eed33c61d546e839abb10b43f7b41844cb5b8c6288da59179a0b5`; manifest committed in [docs/llama-b13435-server-flags.json](llama-b13435-server-flags.json)).

---

## 1. CLI Flag & Architecture Diff (`b13414` → `b13435`)

- **Removed server flags:** `0` (all existing AutoTuner flags remain 100% valid).
- **Added server flags (`1`, PR `#34318` / `b13435`, commit `0c93da0d7`):**
  - `--moe-cache-fit` (boolean, env `LLAMA_ARG_MOE_CACHE_FIT`): auto-picks `-cmoe`, `--moe-cache-mib`, `--load-mode`, `-t`/`-tb`, `-ub`/`-b` from free VRAM, available RAM (excluding `llama_model_lazy_size`), and compute-buffer borrowing.
  - *(Imatrix-only, not in `llama-server --help`: `--dkl-probe`, `--probe-chunks` from PR `#33794`.)*
- **Added architectures (`1`, PR `#34205` / `b13433`, commit `77aef257b`):**
  - `aion` (`AionInstructForCausalLM`, e.g. `microsoft/Aion-1.0-Instruct-2.3B`, Qwen3-derived dense model with `sliding_window_pattern` and unscaled SWA RoPE). Added `"aion": (13433, "PR #34205")` to `_ARCH_MIN_BUILD` and `settings/aion.yaml` across all 9 language packs.
- **Notable runtime fixes in `b13414..b13435`:**
  - `2d69dd657` (PR `#34962`): CUDA/HIP tile FlashAttention kernel for MLA `DKQ=576` with separate V.
  - `0c4e8c850` (PR `#34964`): unified KV cache k-pool reserve sized by stream count.
  - `b06819177` (PR `#31751`): avoid `J=32` MMQ register spills on RDNA3.
  - `9bc3a151d` (PR `#34995`): Jinja `in` operator fix when left-hand side is an array.
  - `8ba0c502e` (PR `#34853`): `cpp-httplib` updated to `0.71.0`.
- **Open blockers re-checked (`0` upstream commits in `b13414..b13435`):**
  - `ggml/src/ggml-cuda/graph.cuh`, `ggml/src/ggml-backend.cpp`, `src/models/dflash.cpp`, and `ggml/src/ggml-vulkan/` had 0 commits; bumped `_QWEN4_HIP_DISABLE_GRAPHS_VERIFIED_BUILD`, `_QWEN4EXP_MTP_HEAD_VERIFIED_BUILD`, and `_DFLASH_TARGET_HIDDEN_SIZE_VERIFIED_BUILD` to `13435`.

---

## 2. Live DeepSeek-V4.1-Flash (`UD-IQ2_XXS`, 280 GiB) Measurements on `b13435`

**Model files tested (`288.17 GiB` total on NVMe):**
- `DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf` .. `00006-of-00006.gguf` (`279.84 GiB`):
  - **Shard 1 (`00001`):** metadata-only (`0` tensors; fixed `scanner.py` to merge `__ggml_types__` and `__max_block_index__` from shards 2..6).
  - **Shard 6 (`00006`):** single lazy-read tensor `per_layer_token_embd.weight` (`125.89 GiB`, `Q5_K`, `TENSOR_READ_LAZY`, row-prefetched on demand from NVMe — zero resident RAM/VRAM needed).
  - **Active weights (Shards 2..5, `153.95 GiB`):** `7.84 GiB` non-MoE weights (attention + shared experts + embeddings/output + Engram projections) + `146.11 GiB` routed MoE experts (`40` layers × `384` experts, `6` active).
- `dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` (`7.43 GiB`, `6.72 GiB` MXFP4 MoE experts + `0.71 GiB` dense, `dflash` + DSpark Markov head, `block_size = 5`).
- `mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf` (`0.91 GiB`, `deepseek41v` vision encoder).

**Host hardware:** Intel Core Ultra 9 285K (24C/24T), 48 GB DDR5 RAM (`~26–33 GB` free), dual AMD RDNA4 (`AMD Radeon AI PRO R9700` 32 GB + `AMD Radeon RX 9070 XT` 16 GB, `gfx1201`), Windows 11 x64.

### Key Technical Findings Fixed in AutoTuner v5.8.2

1. **Exact `deepseek41` CSA2 + HCA + SWA KV cache math (`tuner.py`):**
   - Previous AutoTuner budgeted all 40 layers × K+V (`21×` overestimate), downgrading KV to `q4_0`.
   - Live `b13435` measurement (`llama_kv_cache_dsv4`): K-only (`V = 0 MiB`), width `key_length + indexer.key_length = 640`, allocated only on `kv_source_layers = [2, 8, 14, 20]` (ratios `[2, 2, 2, 1]` → `2.5` source layers + up to `1` cross-GPU mirror layer):
     - **`131,072` ctx (`q8_0`):** `127.5 MiB` CSA + `170.0 MiB` HCA = **`297.50 MiB`** (AutoTuner now predicts **`297.50 MiB`**, exact to `0.00 MiB`!).
     - **`1,048,576` ctx (`q8_0`):** `1020.0 MiB` CSA + `1360.0 MiB` HCA = **`2.32 GiB`** (+ `90 MiB` SWA; AutoTuner predicts **`2.41 GiB`**).
2. **Automatic Direct-I/O Huge-MoE GPU Cache Promotion (`b13022+`):**
   - Previously, `DeepSeek-V4.1-Flash` landed at `--n-cpu-moe 32` with `--moe-cache-mib 0`, thrashing `113 GiB` of uncached mmap experts on 48 GB RAM.
   - AutoTuner now detects when spilled MoE experts exceed `1.2 × free_ram_gb` on `b13022+` (`supports_moe_cache_mib`), switches to all-host experts (`--n-cpu-moe 40`), dedicates post-model/KV/compute VRAM across all GPUs to `--moe-cache-mib`, and activates 8-thread unbuffered Direct I/O (`PR #33698`) without OS page-fault thrashing.
3. **`ctx × ubatch` compute-buffer guard (`tuner.py`):**
   - Live-proven: `1M ctx × -ub 4096` explodes multi-GPU attention/indexer compute buffers (~64 GiB) and crashes the WDDM driver.
   - AutoTuner caps default Auto context for Direct-I/O MoE streaming at `131,072` (`-ub 4096` on HIP / `-ub 2048` on Vulkan), and automatically halves `-ub` when the user raises context manually (`262k → 2048`, `524k → 1024`, `1M → 512`), keeping `1,048,576` context completely stable (`8.9 + 5.4 GiB` compute, `7.6 s` startup, `5.57 tok/s`!).
4. **Windows AMD Vulkan `2 GiB` single-buffer `max_buffer_size` cap (`tuner.py`):**
   - Live-proven on `b13435` Vulkan: AMD Adrenalin rejects any single `(device, quant)` MoE cache buffer `> 2,147,483,648` bytes (`Requested buffer size exceeds device buffer size limit: ErrorOutOfDeviceMemory` at `22,000 MiB` total / `15.4 GiB` on R9700, while `17,152–18,000 MiB` total / `11.5–12.5 GiB` on R9700 runs cleanly).
   - AutoTuner caps per-GPU auto MoE cache on Windows AMD Vulkan at `11.5 GiB` and advises ROCm/HIP (no 2 GiB cap + compute-buffer borrowing).
5. **DSpark draft compute-buffer fix (`--spec-draft-n-ubatch 64`):**
   - Added `"dspark"` to `_SMALL_DRAFT_UBATCH_TYPES`, cutting `dspark-DeepSeek-V4.1-Flash-1214-Q8_0` draft compute buffers from **`5,978 MiB` → `93 MiB`** (`64×` reduction!) when MoE cache prevents parent compute-buffer sharing.
   - Note on upstream `b13435` `--moe-cache-fit` + DFlash/DSpark: `common_moe_cache_fit` currently fails its dry-run measurement (`dflash requires ctx_other to be set`) and aborts without enabling any MoE cache; AutoTuner's explicit `-ncmoe` + `--moe-cache-mib` planner avoids this bug completely.

### Measured Live Benchmark Summary (`DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS`)

| Config | Backend | Startup | GPU MoE Cache (+ Borrow) | Context (`q8_0`) | Extras | Decode (avg / warm peak) |
|---|---|---|---|---|---|---|
| `hip_maxcache` (`--moe-cache-fit --tensor-split 2.3,1.0`) | HIP `b13435` | `10.6 s` | `26.1 + 9.9 = 36.1 GiB` | `131,072` | `mmproj` | **`6.11–6.37 tok/s`** (peak **`7.79 tok/s`**, 871-tok PP `35.9 tok/s`) |
| **AutoTuner Auto Default (HIP)** | HIP `b13435` | `15.7 s` | `20.0 + 10.1 = 30.1 GiB` | `131,072` | `mmproj` | **`5.91 tok/s`** (peak **`6.87 tok/s`**) |
| **AutoTuner 1M Context (HIP, `-ub 512`)** | HIP `b13435` | **`7.6 s`** | `18.2 + 13.5 = 31.7 GiB` | **`1,048,576`** | `mmproj` | **`5.57 tok/s`** |
| `hip_dspark_cmoed` (`-cmoed` draft on CPU) | HIP `b13435` | `7.6 s` | `27.8 + ~6.0 = 33.8 GiB` | `131,072` | DSpark + `mmproj` | `5.83–5.84 tok/s` (`54–68%` acc) |
| `hip_dspark_zero_overflow` (DSpark GPU, `-ubd 64`) | HIP `b13435` | `9.6 s` | `20.5 + ~5.8 = 26.3 GiB` | `131,072` | DSpark + `mmproj` | `4.95–5.55 tok/s` (`57–79.5%` acc, mean `4.57` on code) |
| **AutoTuner Auto Default (Vulkan)** | Vulkan `b13435` | `11.6 s` | `16.7 GiB` (no borrow) | `131,072` | `mmproj` | **`4.47 tok/s`** |
| `vk_fit` (`--moe-cache-fit`, default GPU order) | Vulkan `b13435` | `21.8 s` | `16.6 GiB` (no borrow) | `65,536` | — | `3.81–3.90 tok/s` |
