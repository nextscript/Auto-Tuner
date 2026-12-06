# llama.cpp b13030 Audit (`b13007` → `b13030`)

- **Tag / Commit:** `b13030` (`a0292428f`, `1.1.1-dev`), **23 upstream commits** after `b13007` (`8f50b1db9`).
- **Local Windows x64 binaries audited (`--version`, `--help`, `--list-devices` executed on both):**
  - Vulkan: `b13030_vulkan_llama.cpp` (MSVC `19.52.37029.0`)
  - HIP: `b13030_hip_llama.cpp` (Clang `21.0.0`, ROCm 7.2, `gfx1201`)
  - Test hardware: AMD Radeon **AI PRO R9700** (32 GB, `gfx1201`) + AMD Radeon **RX 9070 XT** (16 GB, `gfx1201`), Windows Adrenalin `DRIVER_ID_AMD_PROPRIETARY`.
- **CLI flag parity:** `--help` output is **byte-identical** across `b13030` Vulkan, `b13030` HIP, `b13007`, `b12977`, and `b12942` (**430 option names / 344 long options**, 0 added, 0 removed, LF-normalized SHA-256 `d56492216fc0c9d191325276436941a8e2e19345f655f37698f7b8a1c74498bf`). See [`docs/llama-b13030-server-flags.json`](llama-b13030-server-flags.json).

---

## 1. Key Upstream Commits (`b13007` → `b13030`)

| Commit | PR | Summary | Impact on AutoTuner |
|---|---|---|---|
| `2ed8d097` | `#33698` | `moe-cache: pipelined direct I/O reads of the uploaded experts` | Automatic when `--moe-cache-mib > 0`, `mmap` load mode, and host experts `> 1.2×` available RAM (8 threads, ~64 MiB pinned host ring buffer per GPU; override via `LLAMA_MOE_CACHE_DIRECT_IO=0\|1`). Surfaced in `runtime_capabilities_note` for `build >= 13022`. |
| `04b24aa5` | `#29143` | `feat(qwen35): support d2t draft-vocabulary trim for MTP speculative decoding` | Automatic in `qwen35.cpp` and `qwen35moe.cpp` when a GGUF contains tensor `d2t`; no CLI flag change. |
| `db7654fe` | `#33786` | `model: apply control vectors in qwen4exp` | Automatic with existing `--control-vector` / `--control-vector-scaled` support. |
| `f5e106b4` | `#33800` | `vulkan: optimize vision encoder performance on AMD RDNA3/4` | Automatic speedup for Vulkan multimodal projectors on RX 9070 XT / R9700. |
| `3bf41193` | `#33734` | `models: early token crop before gate/o_proj in last layer for 5 gated-attn architectures` | Automatic last-layer compute reduction (`k2-horizon`, `muse-glimmer`, `muse-spark`, `ricursive`, `spark2-5`). |
| `4066b9d4` | `#33659` | `llama: place Gemma 4 assistant attention heads with the shared target KV for -sm tensor` | Automatic multi-GPU alignment for Gemma 4 MTP assistant heads. |
| `489b7443` | `#33377` | `mtmd: enforce no_realloc` | Multimodal allocator safety; no flag change. |
| `fda623ac` | `#33448` | `HIP: tune Vega20 MMVQ-to-MMQ batch crossover for speculative verify` | Automatic backend tuning. |
| `4f96610e` | `#33538` | `vulkan: support strided F32 inputs for OUT_PROD` | Backend kernel coverage. |
| `8ebee8b1` | `#28494` | `rpc: add rdma_cm setup path for IB and iWARP` | RPC-only (disabled in local Windows builds). |
| `a0292428` | `#33533` | `metal: add native F8_E4M3 support` | Apple Silicon Metal kernel improvement. |
| `c8abb2d8` | `#33887` | `metal: fix FA kv_rows extra buffer sizing for quantized KV` | Apple Silicon Metal stability fix. |
| `76c413c7` / `fac2b156` | `#33714` / `#33810` | `ggml-cpu: split f8_e4m3 into generic and arch-specific impl` | CPU quant cleanup. |
| `0c8a9726` / `d80eed8d` / `50f7bd66` | `#33753` / `#33796` / `#33845` | Llama Chat WebUI improvements | Bundled automatically in `llama-server`. |

---

## 2. Qwen4 / Sparse-Attention / MoE / Reasoning Verification (`b13030`)

Verified directly against `llama.cpp b13030` source (`common/arg.cpp`, `common/reasoning-budget.{h,cpp}`, `src/llama-model-loader.cpp`, `src/models/*.cpp`) and live runs of `Qwen4-35B-A3B-UD-Q6_K_XL` (`qwen4exp`, `c=65536`, `ub=64`, `-np 1`, `-fa on`, `-ctk q8_0 -ctv q8_0`, `--lazy-mode on`, `--tensor-split 25,16`, `-lv 4`):

### 2.1 Active MoE Experts (`--override-kv <arch>.expert_used_count=int:<N>`)
- **Live Vulkan `b13030` (`expert_used_count=int:12`):** loaded cleanly (`Using metadata override (int) 'qwen4exp.expert_used_count' = 12`, `print_info: n_expert_used = 12`, default `8 / 256`). KV and compute buffer sizes remained identical (`0.00 MiB` delta).
- **Source guard (`src/llama-model-loader.cpp` `get_key_or_arr`):** scalar `--override-kv` applies **only** when `<arch>.expert_used_count` is stored as a scalar GGUF integer. When stored as a per-layer array (e.g. `NVIDIA-Nemotron-3.5-Bolt-74B-A9B`, `nemotron_h_moe`, 88 entries), `get_arr()` bypasses `kv_overrides`. `tuner.model_expert_override_info()` detects array metadata and disables/rejects the override explicitly (`35 / 36` local MoE models are scalar and overridable).

### 2.2 Sparse Attention Indexer Top-K (`--override-kv <arch>.attention.indexer.top_k=int:<N>`)
- Supported across all **11** upstream sparse-attention architectures in `b13030`: `qwen4exp`, `deepseek32`, `deepseek4`, `glm-dsa`, `glm5-next`, `kimi-k31`, `minimax-m3` (block count), `hy-v4`, `hy-v4-flash`, `mistral-large4`, `dots3note`.
- **Divisibility requirement (live-verified crash reproduction):** passing `qwen4exp.attention.indexer.top_k=int:2050` fails model load immediately at `0.24s` with:
  ```text
  error loading model hyperparameters: QSA needs a compress ratio above 1 that divides the budget, got 4 and 2050
  ```
  `tuner.align_indexer_top_k()` automatically rounds positive overrides to multiples of `kpool` (`compress_ratios` / `attention.indexer.kpool`, plus `>= 2 * kpool` on `hy-v4-flash` when `kpool_select_tail=true`).
- **Live dual-GPU buffer delta (`indexer.top_k: 2048 → 32768`, `+30,720` tokens, `c=65536`, `ub=64`, `q8_0/q8_0`):**

| Backend | Devices | Baseline KV (MiB) | `top_k=32768` KV (MiB) | Baseline Compute (MiB) | `top_k=32768` Compute (MiB) | Delta / GPU |
|---|---|---:|---:|---:|---:|---:|
| Vulkan (`b13030`) | `Vulkan1,Vulkan0` | `408 + 272` (+`102 + 68` idx) | `408 + 272` (+`102 + 68` idx) | `67.87 / 75.05` | `67.87 / 75.05` | **`+0.00 MiB`** |
| HIP (`b13030`) | `ROCm0,ROCm1` | `408 + 272` (+`102 + 68` idx) | `408 + 272` (+`102 + 68` idx) | `148.39 / 146.64` | `160.44 / 158.69` | **`+12.05 MiB`** (`6.43 B/(Δsel·ub)`) |

- Calibrated `_QWEN4EXP_HIP_INDEXER_EXTRA_BYTES_PER_GPU = 8` in `_qwen4exp_device_compute_gb()` (`+15.0 MiB/GPU` budgeted vs `+12.05 MiB` measured on HIP; `0 B` on Vulkan).

### 2.3 YaRN Attention Magnitude (`--yarn-attn-factor F`)
- Live-verified `--yarn-attn-factor 1.15` loads cleanly on `b13030` Vulkan (`common/common.h` default is `-1.0f` = model/llama.cpp default).

### 2.4 Reasoning / Thinking Depth & Budgets
- **Live-verified on `b13030`:** `--reasoning-budget 256` (`-1` unlimited, `0` off, `N > 0` hard **upper** cap), `--reasoning-budget-message "Wrap up now."` (transition text injected before `</think>`), `--reasoning-effort` / `--chat-template-kwargs '{"reasoning_effort":"..."}'` (qualitative down/up steering: `off` / `low` / `high` / `xhigh` / `max`), `--reasoning-format`, `--reasoning-preserve` / `--no-reasoning-preserve`.
- **Minimum thinking-token floor (`--reasoning-budget-min`):** verified in `common/arg.cpp`, `common/reasoning-budget.{h,cpp}`, `tools/server/server-common.cpp`, and `tools/server/server-schema.cpp` that **mainline `llama.cpp b13030` does NOT implement a hard minimum thinking-token floor**. AutoTuner probes `supports_reasoning_budget_min` from `--help` (fail-closed `False` on `b13030`, auto-enabled only if a custom fork advertises `--reasoning-budget-min`).

---

## 3. Updated Model Inventory (`scan models/models_metadata.md`)

- **`Swift-1.5-Qwen3.8-27B-Q6_K_L.gguf`** (`qwen35`, `23.8 GB`) → matches `Qwen3.8 (Alibaba)`, auto-pairs `mmproj-Swift-1.5-Qwen3.8-27B-F16.gguf`.
- **`Swift-Inkling-2-GSQ-RCO-IQ3_S.gguf`** (`inkling2_loop`, `10.9 GB`, `128` experts / `8` active, `general.name = "Mix"`) → matches `Inkling 2 / Inkling 2 Mini (Thinking Machines)`. Sibling `mmproj-Inkling-2-Mini-BF16.gguf` stays manually selectable in the `mmproj` dropdown (intentionally not auto-paired due to distinct model basename / `Mix` metadata).

---

## 4. Blocker Re-Verification on `b13030`

| Blocker | Upstream Ref | Status on `b13030` |
|---|---|---|
| Legacy preview `qwen4exp` MTP head (`mtp-Qwen3.8-Flash-Next-*.gguf`) | `ggml-backend.cpp:346` | **Unchanged** (no MTP allocation changes in `b13007..b13030`). Bumped `_QWEN4EXP_MTP_HEAD_VERIFIED_BUILD = 13030`. |
| Multi-stream DFlash (`dflash.target_hidden_size`) | `src/models/dflash.cpp` | **Still open** (`target_hidden_size` absent in `b13030` source). Bumped `_DFLASH_TARGET_HIDDEN_SIZE_VERIFIED_BUILD = 13030`. |
| Vulkan FA flip shader on Windows AMD Adrenalin | `ggml-vulkan.cpp` (`PR #33683`) | **Still guarded** (`driver_id != eAmdProprietary`); AutoTuner keeps `GGML_VK_FORCE_FA_FLIP` unset. |
| Vulkan FP8 KV (`F8_E4M3` in `SET_ROWS`) | Issue `#32315` | **Still open** (`F8_E4M3` absent in `ggml_vk_set_rows`). |
| `SenseNova-Loop` (`sensenova_loop`) | PR `#32588` | **Still open**. |
| `Raon-1 Nano` | PR `#32200` | **Still open**. |
| `OVHaiLLM Olala` (`attention.tpa_rank`) | PR `#33432` | **Still open**. |
| `ROCmFPX` quant formats | PR `#24185` | **Still open**. |
| `PrismML PQ2_0 / PTQ1_0` | Issue `#29058` | **Still open**. |
| `DiffusionGemma` | PR `#24427` | **Still open**. |
| MoE SSD host cache (`--moe-cache-host-mib`) | PR `#33248` | **Still open**. |
| `Q2_0M` / `Q2_1` KV cache | PR `#33243` | **Still open**. |
