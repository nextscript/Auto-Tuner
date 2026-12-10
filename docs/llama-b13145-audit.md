# llama.cpp b13145 & Kolibri-1.1 (PR #32891) Audit (`b13077` → `b13145`)

- **Latest Mainline Build Audited:** [`b13145`](https://github.com/ggml-org/llama.cpp/releases/tag/b13145) (`efa8709c5`, **68 upstream commits** after `b13077`, 13 after `b13132`).
- **Custom Fork Built & Audited for Kolibri-1.1 / Bienenelfe 1.1:** [`k11_b12933`](https://github.com/ggml-org/llama.cpp/pull/32891) (`hirschsn/llama.cpp` branch `sh/kolibri-1.1`, pinned commit `37cd00f7c9783b70599c2513d22732c325e84205`, build `12935`).
- **Local Windows x64 Binaries Audited (`--version`, `--help`, live dual-RDNA4 execution on Vulkan & ROCm/HIP 7.2):**
  - Mainline Vulkan: `b13145_vulkan_llama.cpp` (`efa8709c5`, MSVC), `b13132_vulkan_llama.cpp` (`756aea708`)
  - Mainline HIP: `b13145_hip_llama.cpp` (`efa8709c5`, ROCm 7.2, `gfx1201`), `b13132_hip_llama.cpp` (`756aea708`)
  - Kolibri-1.1 Vulkan: `k11_b12933_vulkan_llama.cpp` (`37cd00f7c`, MSVC)
  - Kolibri-1.1 HIP: `k11_b12933_hip_llama.cpp` (`37cd00f7c`, Clang 21, ROCm 7.2, `gfx1201`)
  - Test hardware: Intel Core Ultra 9 285K (24C/24T) + AMD Radeon **AI PRO R9700** (32 GB, `gfx1201`, `ROCm0` / `Vulkan1`) + AMD Radeon **RX 9070 XT** (16 GB, `gfx1201`, `ROCm1` / `Vulkan0`).
- **CLI Flag Parity (`b13075` → `b13122` → `b13132` → `b13145`):** `--help` reports **430 option names** with **0 added and 0 removed** across `b13145` Vulkan, `b13145` HIP, `b13132`, `b13122`, and `b13075` (`help_sha256` byte-identical across `b13122`/`b13132`/`b13145`: `df01800cd8d1a99e...`). See [`docs/llama-b13145-server-flags.json`](llama-b13145-server-flags.json).

---

## 1. Key Upstream Commits (`b13077` → `b13145`)

| Commit | PR | Summary | Impact on AutoTuner |
|---|---|---|---|
| `efa8709c5` | `#33578` | `deepseek41: prompt processing optimization` | Automatic DeepSeek-V4.1 prompt processing speedup. |
| `279ba5e94` | `#34062` | `ggml : BF16 for the DSV4 hc_pre and hc_post ops (CPU, CUDA) and CUDA REPEAT` | Automatic BF16 hyper-connection & repeat support on CPU/CUDA/HIP. |
| `759d43c1e` | `#33256` | `ggml : use a separate host weight copy for each split` | Cleaner multi-split host weight handling (no flag change). |
| `518c1ccd1` | `#34098` | `CUDA: let the loop_ctrl fusion write into cur` | Important CUDA/HIP looped-transformer (`Inkling-2-Mini`) correctness fix. |
| `9fb86cce2` | `#33651` | `vulkan: disable cm1 MMQ magic bias on RDNA3 with RADV` | Linux RADV RDNA3 correctness guard. |
| `6a7b0a01d` | `#33880` | `jinja : parse int filter strings like jinja2` | Improved Jinja template compatibility for `--jinja`. |
| `e4a2ac751` | `#34052` | `cuda : fuse the hyper-connection pre/post weights` | Automatic CUDA/HIP hyper-connection fusion (`qwen4exp`, `sensenova_loop`); live-verified on `b13132`/`b13145` HIP. |
| `5feeada59` | `#34163` | `CUDA: do not fuse rms_norm_mul_rope when the norm or mul is reused` | Important CUDA/HIP fusion correctness fix. |
| `79fb30779` | `#33726` | `CUDA: fuse the Inkling 2 relative-position bias` | Automatic CUDA/HIP Inkling-2 fusion; live-verified on `b13132` HIP (`Swift-Inkling-2-GSQ-RCO-IQ3_S`). |
| `afb813765` | `#33710` | `vulkan : fuse qwen4exp's SIGMOID -> SCALE -> hc_post chain again` | Automatic Vulkan decode/prefill speedup on Qwen4 (`qwen4exp`). |
| `1352b6e50` | `#33170` | `vulkan: optimize expert selection in topk_moe` | Automatic Vulkan MoE routing speedup. |
| `98c7da373` | `#34076` | `CUDA/HIP: support gdn prolog fusion on non-warp32 machines` | Automatic ROCm/HIP GDN prolog fusion on AMD GPUs. |
| `218c576c8` | `#33853` | `model : fix fused QKV support in qwen4exp` | Automatic fix for `--fuse-qkv` Qwen4 conversions. |
| `4f9c6e7bf` | `#33868` | `CUDA: fuse the GDN conv state and prologue chains` | Automatic GDN fusion speedup on Qwen3.5/3.6/Qwen4. |
| `e58e01624` | `#34038` | `llama: allow using moe cache with direct io` | Complements AutoTuner's MoE cache + `--load-mode` handling. |
| `7c02357ab` | `#33901` | `server : keep a stop request made while the model loads` | Cleaner upstream stop handling during model load. |

---

## 2. Live-Verified Models & Fixes (`b13122` / `b13132` / `b13145` & `k11_b12933`)

### Nanbeige 4.3 3B Looped KV-Cache Fix (`scanner.py`, `settings/nanbeige-4_3.yaml`)
- `Nanbeige4.3-3B-BF16.gguf` (`general.architecture=nanbeige`, `nanbeige.block_count=22`, `nanbeige.num_loops=2`, `nanbeige.context_length=524288`, `nanbeige.skip_loop_final_norm=false`, Lazarus scan `SAUBER`) expands at load time in `llama_model_nanbeige::load_arch_hparams` to **`44` logical KV cache layers** (`22 × 2`).
- Previously `scanner.metadata_loop_params()` only handled `inkling2_loop`, underestimating `Nanbeige4.3-3B`'s 524k `q4_0` KV cache by 2× (`14.08 GB` instead of `28.16 GB`) and trying to place `7.77 GB weights + 28.16 GB KV` on a single 32 GB R9700 (OOM!).
- Fixed `metadata_loop_params()` + `metadata_attention_layer_count()` to expand `nanbeige.num_loops` and added dedicated `settings/nanbeige-4_3.yaml` (524,288 native context, `temp 0.6` chat / `1.0` coding, all 9 language packs updated).
- **Live dual-RDNA4 verification on `b13132` (`ctx=524288`, `q4_0` KV, `est_kv=28.16 GB`, dual-GPU `0,1`):**
  - `b13132_vulkan_llama.cpp`: ready `10.7s`, `pp 109.6 t/s`, `tg 19.7 t/s`, 0 OOM/crashes (full 3-stage SuperCalc v0.8.6 run passed).
  - `b13132_hip_llama.cpp`: ready `4.6s`, `pp 87.9 t/s`, `tg 15.7 t/s`, 0 OOM/crashes.

### Bienenelfe 1.1 (`Kolibri 1.1`) Custom Fork Routing (`k11_b12933`, PR `#32891`)
- `Bienenelfe-1.1-Q4_K_M.gguf` (`general.architecture=kolibri1`) adds `kolibri1.leading_dense_block_count=2`, `kolibri1.attention.kv_source_map`, `kolibri1.attention.indexer.types`, and `GGML_OP_ROUND_NVFP4`. Mainline `b13145` still lacks PR `#32891` and fails immediately on `blk.0.ffn_gate_inp.weight` not found.
- AutoTuner `v5.7.7` adds `is_kolibri11_model()` / `_kolibri11_block_reason()` (detecting the `kolibri-1.1` runtime marker), enforces `--parallel 1` (required by PR `#32891`'s `GGML_ASSERT(k->ne[3] == 1)`), ships Windows build recipes `kolibri11_vulkan_llama_build.ps1` and `kolibri11_hip_llama_build.ps1`, and auto-routes Bienenelfe 1.1 to `k11_b*` while keeping `Kolibri-1` v1.0 on mainline `b13145`.
- **Live dual-RDNA4 measurements (`ctx=148480`, `ngl=999`, `--n-cpu-moe 1`, `q4_0` KV, `--parallel 1`):**
  - `k11_b12933_hip_llama.cpp`: **`66.7 tok/s` decode**, **`128.0 tok/s` prefill** (`GGML_OP_ROUND_NVFP4` native on HIP), 0 crashes across a full 53-minute 3-stage SuperCalc benchmark (`19.5/100`, `100/100` Truth Audit).
  - `k11_b12933_vulkan_llama.cpp`: **`66.5 tok/s` decode**, `34.8 tok/s` prefill, 0 crashes.

### Qwen4 ROCm/HIP Stability (`b13122` / `b13132` / `b13145`), `Qwen4-Cyber` & Updated MTP Pt1
- AutoTuner keeps injecting `GGML_CUDA_DISABLE_GRAPHS=1` automatically for official `Qwen4` checkpoints on HIP (`_QWEN4_HIP_DISABLE_GRAPHS_VERIFIED_BUILD = 13145`). Root cause of reported `b13022` HIP crashes was a stale autostart `dist/AutoTuner.exe` (`v5.7.4`, predating `v5.7.6`'s HIP workaround); SuperCalc forwards AutoTuner's environment without dropping flags.
- **Live dual-RDNA4 measurements (`ctx=131072`, `q8_0` KV):**
  - `Qwen4-35B-A3B-Cyber-IQ4_XS` (`+ mmproj`, single R9700, `b13122`/`b13132`): **`98.1–100.0 tok/s` Vulkan**, **`73.6–78.9 tok/s` HIP** (`GGML_CUDA_DISABLE_GRAPHS=1`, 0 crashes; full 3-stage SuperCalc benchmark passed on both VK `60/100` & HIP `63/100` with 0 crashes!).
  - `Qwen4-35B-A3B-UD-Q6_K_XL` (updated Dec 10 Unsloth/Alibaba MTP pt1, Lazarus scan `SAUBER`, `+ mmproj + draft-mtp`): verified end-to-end on `b13145` HIP (`GGML_CUDA_DISABLE_GRAPHS=1`) and Vulkan.

### MiniCPM5-15B-A2.5B + DSpark Tuning (`b13122` / `b13132`)
- Verified `minicpm5_moe.context_length = 524288` in `MiniCPM5-15B-A2.5B-Q8_0.gguf` and `dflash.block_size = 7`, `sample_from_anchor = true`, `has_confidence_head = true` in `MiniCPM5-15B-A2.5B-DSpark.gguf`.
- Live ablation (`ctx=524288`, single R9700): **`draft_max=7, draft_p_min=0.0`** reached **`150.6 tok/s` Vulkan (+15% vs old default `n=2, p=0.75`)** and **`118.6 tok/s` HIP (+16% vs `p=0.75`, +9% vs no-draft)**. Updated `settings/minicpm5-moe.yaml`.

### Additional Live Verifications (`b13122` / `b13132` / `b13145`)
- `Kolibri-1-Q4_K_M`: `79.3 tok/s` Vulkan, `69.7 tok/s` HIP (`ctx=201728`, `--override-kv` automatic).
- `Spark-X2.6-4B-BF16`: `59.8 tok/s` Vulkan (`pp 908.4 t/s`), `54.7–55.0 tok/s` HIP at full `1,048,576` context (full 3-stage SuperCalc Vulkan run `37/100`, `90/100` Truth Audit).
- `Llama-4-Scout-17B-16E-Instruct-UD-Q4_K_XL` (+ whitespace-fixed `mmproj- Llama-4-Scout-17B-16E-Instruct-BF16.gguf`): `19.1 tok/s` Vulkan, `19.0 tok/s` HIP (`ctx=61440`, `--n-cpu-moe 19`).
- `Qwen3.6-35B-A3B-MTP-UD_Q6_K` (`+ dflash` / `+ mtp`) & `UD_Q8_K_XL` (`+ dflash`): `134.2 tok/s` VK / `137.1 tok/s` HIP (`99.6%` DFlash acceptance) and `120.0 tok/s` VK / `139.5 tok/s` HIP, 0 startup crashes (plus full 3-stage SuperCalc run on `b13145` Vulkan).
- `Swift-Inkling-2-GSQ-RCO-IQ3_S`: verified on `b13132` HIP (`#33726` fusion active).

---

## 3. Blocker Re-Verification on `b13145`

| Blocker | Upstream Ref | Status on `b13145` |
|---|---|---|
| Kolibri-1.1 / Bienenelfe 1.1 (`leading_dense_block_count`, `ROUND_NVFP4`, lightning indexer) | PR `#32891` | **Still open** on mainline; supported via `k11_b12933` recipes + AutoTuner auto-routing (`--parallel 1`). |
| `Qwen4` ROCm/HIP graphs (`amdhip64_7.dll+0x11897f`) | Windows ROCm 7.2 | **Workaround active:** AutoTuner auto-sets `GGML_CUDA_DISABLE_GRAPHS=1` on HIP (`_QWEN4_HIP_DISABLE_GRAPHS_VERIFIED_BUILD = 13145`). |
| Legacy preview `qwen4exp` MTP head (`mtp-Qwen3.8-Flash-Next-*.gguf`) | `ggml-backend.cpp:346` | **Still open** (`_QWEN4EXP_MTP_HEAD_VERIFIED_BUILD = 13145`). |
| Multi-stream DFlash (`dflash.target_hidden_size`) | `src/models/dflash.cpp` | **Still open** (`_DFLASH_TARGET_HIDDEN_SIZE_VERIFIED_BUILD = 13145`). |
| Raon-1 Nano embedded MTP (`blk.24`, 520 vs 497 tensors) | PR `#32200` | **Still open** on mainline (`_QWEN4EXP_MTP_HEAD_VERIFIED_BUILD = 13145`). |
