# llama.cpp b13710 Audit, Heavyweight Resource Optimization, Primary-First Multi-GPU Waterfall, Auto `--no-mmproj-offload`, GLM-5.4 & Dory 2.0 Profiles (AutoTuner v5.8.8)

**Audited upstream range:** `b13604` (`eab7ba7ff`, 1.2.0-dev) → `b13710` (`5090ef288`, 1.2.0-dev) — **106 commits**.  
**Local Windows x64 binaries verified:**
- **Vulkan:** `L:\LAB\ai-local\b13710_vulkan_llama.cpp\build\bin\Release\llama-server.exe` (`version: 1.2.0-dev (build 13710, commit 5090ef288)`, `MSVC 19.52.37032.0`, embedded Shaderc, `Vulkan : NATIVE_FP8 = 1`, SHA-256 `0d594f65154122b7ec2a4fedec8dfd1b6f6161f161ca179bac3082ae3787b344`)
- **HIP (ROCm 7.2, `gfx1201`):** `L:\LAB\ai-local\b13710_hip_llama.cpp\build\bin\llama-server.exe` (`version: 1.2.0-dev (build 13710, commit 5090ef288)`, `Clang 21.0.0`, multi-GPU verified, SHA-256 `48e1b1ae250df7f9e2dac84490fa289a80850d707c32aea8ecd90ff14f54db00`)
- **Parity:** `--help` is byte-identical across local `b13710` Vulkan and `b13710` HIP (`437` flags; `+1` added: `--prompt-hints`, `0` removed; LF-normalized SHA-256 `243f59c749bf28bb0b7de90fe3607f12a1841506665f1267f30d00624937ebe7`; manifest committed in [docs/llama-b13710-server-flags.json](llama-b13710-server-flags.json)).

---

## 1. CLI Flag, Architecture, Backend & Build Diff (`b13604` → `b13710`)

- **Added server flags:** `+1` — `--prompt-hints [on|off]` (`b13625`, `2bd161d32`, `PR #33394`, env `LLAMA_ARG_PROMPT_HINTS`). Registered in `tuner._ARG_FLAGS_WITH_VALUES` and probed as `RuntimeCapabilities.supports_prompt_hints`.
- **Removed server flags:** `0`.
- **Added architectures:** **`glm-loop`** (`GLM-5.4`, `b13688`, `29bf7a1b2`, `PR #35707`): 78 physical layers with layers `26..53` looped twice via 28 bounded SWA-128 MLA cache slots (`V=0`), 21 full DSA indexer layers via `glm-loop.attention.indexer.types`, and existing mainline `glm5v` vision projector (`b11279+`).
- **Notable upstream commits (`106` commits):**
  - **`b13636` (`20ec61bb6`, `PR #35377`):** Vulkan FP8 (`f8_e4m3`) KV Flash Attention + native FP8 matrix acceleration (`Vulkan : NATIVE_FP8 = 1`; live-verified working on `b13710` Vulkan with `-ctk f8_e4m3 -ctv f8_e4m3 -fa on`, coherent output, zero `SET_ROWS` abort).
  - **`b13639` (`5c9cd370b`, `PR #33149`):** HIP optimized software UE4M3/F8_E4M3 decode.
  - **`b13667` (`19941f014`, `PR #35512`):** CUDA/HIP overlap MoE shared expert with in-graph cache fills.
  - **`b13681` (`1d113fe07`, `PR #35642`):** Gather DFlash target features on target device.
  - **`b13688` (`29bf7a1b2`, `PR #35707`):** `GLM-5.4` (`glm-loop`) Loop Transformer text support.
  - **`b13692` (`2227b5a97`, `PR #35074`):** Vulkan re-enables FA flip & `q_in_regs` on AMD driver 26.12.1+.
  - **`b13698` (`38eff1303`, `PR #35518`):** Skip startup `mmap` prefetch when `has_host_exps` is true.
  - **`b13699` (`aa23e8815`, `PR #34451`):** `/v1/embeddings` `pool_groups` span API.
  - **`b13707` (`6db905fd7`, `PR #35240`):** `/v1/systemone` video support for `vllm-d3`.
  - **`841b0c287` (`PR #35189`):** `--moe-cache-fit` DFlash draft measurement & draft `ubatch` preservation.
  - **CMake:** `GGML_HIP_MMQ_MFMA` removed upstream (`building llama.cpp/*.ps1` unaffected).

---

## 2. Existing Blocker Re-Check (`b13604` → `b13710`)

| Blocker | Status in `b13710` | Evidence |
|---|---|---|
| **Vulkan FP8 (`f8_e4m3`) KV Flash Attention (`#32315`)** | **Resolved in `b13636` (`PR #35377`)** | Live-verified `-ctk f8_e4m3 -ctv f8_e4m3 -fa on` on `b13710` Vulkan (`NATIVE_FP8 = 1`): boots cleanly and produces coherent output. |
| **Qwen4 HIP graphs crash workaround (`GGML_CUDA_DISABLE_GRAPHS=1`)** | **Still active** | `ggml/src/ggml-cuda/graph.cuh` had `0` commits in `b13604..b13710`. Bumped `_QWEN4_HIP_DISABLE_GRAPHS_VERIFIED_BUILD` to `13710`. |
| **Legacy `qwen4exp` (`Qwen3.8-Flash-Next`) MTP `GGML_ASSERT(buffer)`** | **Still open** | Bumped `_QWEN4EXP_MTP_HEAD_VERIFIED_BUILD` to `13710`. |
| **Multi-stream DFlash `target_hidden_size`** | **Still open (reproduced live)** | Reproduced `fc.weight` `12800` vs `51200` mismatch on `b13710` (`dflash-raon-1-mini-preview-Q8_0.gguf`). Bumped `_DFLASH_TARGET_HIDDEN_SIZE_VERIFIED_BUILD` to `13710`. |
| **NVIDIA Dory 2.0 (`arch=dory2`, `PR #32766` / `#32765`)** | **Open upstream PR** | Not yet merged in `b13710`; added `settings/dory-2.yaml` gated by `required_runtime_markers: [dory2]` so mainline surfaces a clear prerequisite while PR/fork builds run automatically. |

---

## 3. AutoTuner v5.8.8 Heavyweight & Multi-GPU Resource Optimizations

1. **Exact Multi-Shard MoE Expert & Shared-Weight Span Scanning (`scanner.py`, Schema 10):**
   - Multi-part GGUFs previously skipped per-layer expert spans (`is_sharded == True`) and fell back to a 5.5% heuristic — underestimating non-expert shared weights by **-6.36 GiB on GLM-5.4** (`15.85 GiB` actual vs `9.48 GiB` guessed) and **-6.67 GiB on NemoChonk-Flash-422B** (`16.51 GiB` actual vs `9.84 GiB` guessed).
   - `scanner.py` now parses all shard headers (stat-cached) and merges `__moe_expert_bytes_by_layer__`, `__block_bytes_by_layer__`, `__input_embedding_bytes__`, `__tied_output_embedding__`, and `__ggml_types__` across every split GGUF (`DeepSeek-V4.1-Flash`: `7.84 GiB` shared / `146.11 GiB` experts / `125.89 GiB` lazy Engram).
2. **Sequential Primary-First Multi-GPU Waterfall (`32 GB R9700 → 16 GB RX 9070 XT → RAM`):**
   - Multi-GPU Dense and MoE spreads previously split proportionally (~2:1), leaving ~6–8 GB unused on the 32 GB primary card for 35–42 GB models.
   - Section `(4d)` now fills the primary (largest/highest-priority, e.g. 32 GB R9700) GPU up to its safe cap FIRST, spills only the remainder onto the 16 GB secondary GPU, and spills to system RAM only after all GPU caps are full (live-verified on `Nemotron-3.5-Bolt-74B`: `30.5 GB / 32 GB` R9700 + `11.5 GB / 16 GB` 9070 XT; Lean 4 `_split_layers_by_bytes` oracle untouched and 17/17 green).
3. **Full Dual-GPU VRAM Utilization for Direct-I/O Huge-MoEs (`--moe-cache-fit`, `--no-repack`, & Windows AMD Vulkan Hybrid):**
   - On probed `b13435+` builds (`supports_moe_cache_fit`), Auto Direct-I/O MoE streaming now emits `--moe-cache-fit` (omitting fixed `--tensor-split`) so `llama-server` measures exact live model + KV + drafter + compute buffers per GPU and fills both cards right up to the safe margin (`44.1–46.5 GB / 48 GB` Dedicated VRAM across `DeepSeek-V4.1-Flash`, `NemoChonk-Flash-422B` HIP, and `GLM-5.4`).
   - Emits `--no-repack` alongside GPU MoE cache on probed builds, fixing a **>150s hang** on `NemoChonk-Flash-422B` Vulkan where `CPU_REPACK` eagerly unpacked `100.4 GiB` of `MXFP4` experts into 48 GB RAM.
   - On Windows AMD Vulkan uniform-quant 2-bank latent MoEs (`NemoChonk-Flash-422B`), respects the `2 GiB` single-buffer limit (`<= 4352 MiB` MoE cache) while keeping trailing MoE layers statically in VRAM (`ncmoe=49`) so Vulkan boots in `19.3 s` with MTP active (`1.67 tok/s`).
4. **Windows DDR5 RAM Utilization (`GGML_CUDA_REGISTER_HOST=1` on HIP & `--load-mode none` on Vulkan Partial-MoE):**
   - Windows ROCm/HIP defaults `GGML_CUDA_REGISTER_HOST=0` in `ggml-cuda.cu` (unlike Windows CUDA's default `1`), leaving 20+ GB of DDR5 RAM unused while Direct-I/O reads repeatedly from SSD. AutoTuner now injects `GGML_CUDA_REGISTER_HOST=1` automatically on Windows HIP MoE-cache plans (cutting SSD reads and boosting throughput by `+9.1%` on `GLM-5.4` HIP) and displays `HIP RAM Pin: On` in the GUI preview.
   - On Windows **Vulkan** partial-MoE models (`n_cpu_moe > 0`, `moe_cache_mib == 0`, fitting in free RAM + `3.0 GiB` cushion), `_finalize_runtime_buffers` now selects `--load-mode none` to counter `b13698`'s skipped startup `mmap` prefetch (`Llama-4-Scout` Vulkan: `23.14 tok/s` — 2× HIP — with `0.0 GiB` SSD I/O during generation). Never enabled on Windows HIP (avoids WDDM `ROCm_Host` pinned-memory `hipMemcpyAsync` failure).
5. **Generalized Automatic `--no-mmproj-offload` in Auto Mode:**
   - Auto mode now offloads `mmproj` (`>= 100 MiB`) to spare host RAM across all architectures whenever VRAM is tight: Direct-I/O Huge-MoEs, spilled MoEs (`NemoChonk-Nano-95B`: `ncmoe 3 -> 0` full-GPU, `q4_0 -> q8_0` KV, **`54.82 -> 79.49 tok/s` [+45.0%]**; `Llama-4-Scout`: `ncmoe 19 -> 17`), spilled Dense VLMs, and tight full-GPU VLMs (`q4_0 -> q8_0` KV or `+8192` ctx recovery), while propagating auto-offload across multi-GPU compute-buffer context refinement and honoring explicit `--mmproj-offload` overrides.
6. **New Profiles (`172 -> 174`), Short-Stem Drafter Pairing & Exact KV/Recurrent Math:**
   - Added `settings/glm-5_4.yaml` (`glm-loop`, `min_llama_build: 13688`, `auto_draft: false`), `settings/dory-2.yaml` (`dory2`, `required_runtime_markers: [dory2]`), updated `settings/nemochonk.yaml`, and synced all 9 language packs (`assets/languages/01-en-GB.json` .. `09-ru-RU.json`).
   - Added token-boundary short-stem drafter matching (`_draft_prefix_matches`) so `mtp-GLM-5.4-Q8_0.gguf` pairs cleanly to `GLM-5.4-GSQ-RCO-IQ1_M` while rejecting cross-minor-version stems (`mtp-GLM-5-*`).
   - Added exact DSA indexer K-cache (`glm-dsa`/`glm-loop`), 28 looped SWA-128 slots (`glm-loop`), and `dory2` `layer_pattern` expansion (`15` GQA KV slots, `56` Householder `r=3` GDP recurrent slots).

---

## 4. Live `llama.cpp b13710` Verification Across All 9 Heavyweights (18 / 18 Passed)

Hardware: `Intel Core Ultra 9 285K`, `47.37 GiB` DDR5 RAM, `AMD Radeon AI PRO R9700 (32 GB)` + `AMD Radeon RX 9070 XT (16 GB)` on Windows 11. Every run below used AutoTuner's exact `compute_config` + `build_command` + `env_overrides`, measured live via Windows WDDM `\GPU Adapter Memory(*)\Dedicated Usage` and `llama-server` timings (**18 / 18 `ready=True`, 0 OOMs, 0 crashes, 0 unexpected warnings**):

| Model (`Size`) | Backend | Context (`KV`) | Placement / Cache / LM | `mmproj` | R9700 (32G) | 9070 XT (16G) | Free RAM (`→ Gen`) | Gen SSD I/O | Boot | Decode (`tok/s`) |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `DeepSeek-V4.1-Flash` (`279.8G`) | HIP | `131,072` (`q8_0`) | `ncmoe=40`, `--moe-cache-fit`, `auto`, `ub=4096` + `DSpark` | RAM | **`31.7G`** | **`14.8G`** | `36.3 → 13.6G` | `61.2G` | `23.5s` | **`4.92`** |
| `DeepSeek-V4.1-Flash` (`279.8G`) | Vulkan | `131,072` (`q8_0`) | `ncmoe=40`, `--moe-cache-fit`, `auto`, `ub=2048` + `DSpark` | RAM | **`25.7G`** | **`14.4G`** | `36.2 → 14.0G` | `76.3G` | `21.8s` | **`2.97`** |
| `NemoChonk-Flash-422B` (`178.9G`) | HIP | `131,072` (`q8_0`) | `ncmoe=52`, `--moe-cache-fit`, `auto`, `ub=2048` + `MTP` | RAM | **`28.7G`** | **`15.4G`** | `36.2 → 8.8G` | `93.5G` | `26.5s` | **`2.94`** |
| `NemoChonk-Flash-422B` (`178.9G`) | Vulkan | `131,072` (`q8_0`) | `ncmoe=49`, `4352 MiB`, `--no-repack`, `ub=1024` + `MTP` | RAM | `13.4G` | **`14.6G`** | `36.4 → 1.6G` | `125.7G` | `19.3s` | **`1.67`** |
| `GLM-5.4-GSQ-RCO-IQ1_M` (`172.3G`) | HIP | `131,072` (`q8_0`) | `ncmoe=78`, `--moe-cache-fit`, `auto`, `ub=2048` | RAM | **`27.4G`** | **`13.7G`** | `37.1 → 13.2G` | `211.1G` | `32.4s` | **`1.09`** |
| `GLM-5.4-GSQ-RCO-IQ1_M` (`172.3G`) | Vulkan | `131,072` (`q8_0`) | `ncmoe=78`, `--moe-cache-fit`, `auto`, `ub=1024` | RAM | **`27.5G`** | **`15.4G`** | `36.7 → 13.1G` | `218.5G` | `25.8s` | **`1.13`** |
| `Qwen3.8-Flash-Next IQ3_XXS` (`70.6G`) | HIP | `131,072` (`q4_0`) | `ncmoe=4`, `auto`, `ub=256` + `DFlash` | RAM | **`31.3G`** | **`15.5G`** | `36.6 → 0.3G` | `0.0G` | `68.1s` | **`43.01`** |
| `Qwen3.8-Flash-Next IQ3_XXS` (`70.6G`) | Vulkan | `111,616` (`q4_0`) | `ncmoe=3`, `auto`, `ub=256` + `DFlash` | RAM | **`30.1G`** | **`15.5G`** | `36.8 → 0.5G` | `0.0G` | `61.1s` | `1.53` |
| `Llama-4-Scout Q4_K_XL` (`57.7G`) | HIP | `59,392` (`q4_0`) | `ncmoe=17`, `auto`, `ub=4096` | RAM | **`29.7G`** | **`15.2G`** | `35.3 → 0.3G` | `0.0G` | `74.3s` | **`11.49`** |
| `Llama-4-Scout Q4_K_XL` (`57.7G`) | Vulkan | `59,392` (`q4_0`) | `ncmoe=17`, `none`, `ub=4096` | RAM | **`29.2G`** | **`15.4G`** | `35.0 → 11.3G` | **`0.0G`** | `64.1s` | **`23.14`** |
| `Qwen4-35B-A3B Q8_K_XL` (`58.0G`) | HIP | `131,072` (`q8_0`) | Full GPU, `auto`, `ub=256` + `DFlash2` (`NO_GRAPHS`) | GPU | **`30.5G`** | **`14.7G`** | `34.2 → 0.7G` | `0.0G` | `41.7s` | **`74.68`** |
| `Qwen4-35B-A3B Q8_K_XL` (`58.0G`) | Vulkan | `131,072` (`q8_0`) | Full GPU, `none` (`PLE` in RAM), `ub=256` + `DFlash2` | GPU | **`28.7G`** | **`14.1G`** | `35.0 → 13.4G` | `0.0G` | `55.6s` | `1.12` |
| `NemoChonk-Nano-95B IQ3_XXS` (`38.6G`) | HIP | `16,384` (`q8_0`) | **Full GPU**, `none`, `ub=256` + `MTP` | **RAM** | **`29.1G`** | **`15.1G`** | `35.5 → 29.4G` | `0.0G` | `34.6s` | **`79.49`** |
| `NemoChonk-Nano-95B IQ3_XXS` (`38.6G`) | Vulkan | `16,384` (`q8_0`) | **Full GPU**, `none`, `ub=256` + `MTP` | **RAM** | **`28.7G`** | **`14.8G`** | `35.4 → 29.5G` | `0.0G` | `35.7s` | **`7.73`** |
| `Llama-3.3-70B Q4_K_XL` (`39.7G`) | HIP | `16,384` (`q4_0`) | Full GPU, `none`, `ub=256` + `EAGLE-3` | — | **`29.9G`** | **`15.3G`** | `35.4 → 33.0G` | `0.0G` | `34.6s` | **`16.78`** |
| `Llama-3.3-70B Q4_K_XL` (`39.7G`) | Vulkan | `16,384` (`q4_0`) | Full GPU, `none`, `ub=256` + `EAGLE-3` | — | **`29.5G`** | **`15.1G`** | `35.3 → 32.8G` | `0.0G` | `30.1s` | **`8.09`** |
| `Nemotron-3.5-Bolt-74B` (`36.4G`) | HIP | `262,144` (`q8_0`) | **Waterfall Full GPU**, `none`, `ub=256` | GPU | **`30.5G`** | **`11.5G`** | `35.2 → 31.7G` | `0.0G` | `36.7s` | **`50.39`** |
| `Nemotron-3.5-Bolt-74B` (`36.4G`) | Vulkan | `161,792` (`q8_0`) | **Waterfall Full GPU**, `none`, `ub=256` | GPU | **`30.0G`** | **`11.2G`** | `35.2 → 32.2G` | `0.0G` | `39.8s` | **`11.31`** |
