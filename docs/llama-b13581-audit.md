# llama.cpp b13581 Audit, Quark & Relic-Y2K Profiles, GUI Refresh `llama-server` Reload & Live Verification (AutoTuner v5.8.5)

**Audited upstream range:** `b13525` (`a902b6a89`, 1.2.0-dev) → `b13581` (`50283ac0e`, 1.2.0-dev) — **56 commits**.  
**Local Windows x64 binaries verified:**
- **Vulkan:** `L:\LAB\ai-local\b13581_vulkan_llama.cpp\build\bin\Release\llama-server.exe` (`version: 1.2.0-dev (build 13581, commit 50283ac0e)`, `MSVC 19.52.37032.0`, SHA-256 `33c03b688a6af7b645f9d833be650aa8e20fdbb546f29a08d09a50a94e63a47b`)
- **HIP (ROCm 7.2, `gfx1201`):** `L:\LAB\ai-local\b13581_hip_llama.cpp\build\bin\llama-server.exe` (`version: 1.2.0-dev (build 13581, commit 50283ac0e)`, `Clang 21.0.0`, multi-GPU verified, SHA-256 `d4d6fb9c14df59d0be46e029c4d09c61dea7b1e5e969df3354cc3ef22fc8b983`)
- **Parity:** `--help` is byte-identical across local `b13581` Vulkan and `b13581` HIP (`436` flags; LF-normalized SHA-256 `e2bbe7069a87db4b29c9c58b6c81b476874e2b2f9507cc315d21dd9d58a1d6b3`; manifest committed in [docs/llama-b13581-server-flags.json](llama-b13581-server-flags.json)).

---

## 1. CLI Flag, Architecture, Projector & Env-Var Diff (`b13525` → `b13581`)

- **Removed server flags:** `0` (all existing AutoTuner flags remain 100% valid).
- **Added server flags (`+1`, PR `#34174` / `b13576`, commit `20dfac565`):**
  - `--kv-offload-dir DIR` (env `LLAMA_ARG_KV_OFFLOAD_DIR`, default off): keeps the K/V cache of sparse attention layers (`qwen4exp`, `deepseek32`, `glm-dsa`, `mistral-large4`, `hy-v4`, `dots3note`, `nemochonk`) in a mapped file in `DIR` (Linux and macOS only; errors on unsupported models/OS). Registered in `tuner._ARG_FLAGS_WITH_VALUES` and exposed via `RuntimeCapabilities.supports_kv_offload_dir` (`tuner.py` + `tuner.pyi`).
- **Added architectures (`+1`, PR `#34041` / `b13559`, commit `6a72ead81`):**
  - `quark` (`QuarkForCausalLM`, Empero AI `Quark-150M` 32K/128K/1M): 16-layer hybrid with 12 local sliding-window (`256`-token) + gated short-convolution (`kernel 4`) layers, 4 global GQA layers, and layer-0 gated value residuals (`llm_arch_supports_sm_tensor` = `false`). Registered in `tuner._ARCH_MIN_BUILD["quark"] = (13559, "PR #34041")` and `scanner._HYBRID_ARCHS` (exact 4-global KV + 12-layer shortconv recurrent-state budgeting).
- **Added HF-to-GGUF conversions sharing existing architectures (`+1`, PR `#35159` / `b13553`, commit `9431a3955`):**
  - `GeneralReasoning/Relic-Y2K-20B-Chat` (`Y2kSwaForCausalLM`) maps onto `LLM_ARCH_AION` (`b13433+`, PR `#34205`) with `gpt-2` pre-tokenizer.
  - `MiniCPM5MoeForCausalLM` spelling alias added alongside `MiniCPM5MoEForCausalLM` (`#35397`, `7eac9b583`).
- **Added multimodal projectors:** `0`.
- **New / documented environment variables:**
  - `LLAMA_MOE_CACHE_WARMUP` (`b13563`, PR `#35301`, default on; `0` disables upfront layer fill on context creation) plus official documentation of `LLAMA_MOE_CACHE_IN_GRAPH`, `LLAMA_MOE_CACHE_DIRECT_IO`, and `LLAMA_MOE_CACHE_TRACE` (`#35385`, `docs/moe-cache.md`).
  - `GGML_VK_AVOID_8BIT_VECTORS` (`b13527`, PR `#30821`, auto-enabled on Qualcomm proprietary Vulkan drivers to avoid 8-bit vector pack/unpack miscompiles).

---

## 2. Notable Upstream Changes (`b13525` → `b13581`)

### Memory, MoE Cache, Speculative Decoding & Server
- **`20dfac565` (`b13576`, PR `#34174`):** `--kv-offload-dir DIR` file-backed host KV cache for sparse-attention architectures on Linux/macOS.
- **`cf11ccf42` (`b13563`, PR `#35301`) & `927f2a29a` (`#35385`):** MoE Cache Warmup populates cache slots front-to-back on context creation (`LLAMA_MOE_CACHE_WARMUP`, default on) and documents all `LLAMA_MOE_CACHE_*` environment variables.
- **`d106dbe71` (`b13564`, PR `#35356`):** `llama-server` now reserves VRAM margin for `mmproj` when `--moe-cache-fit` is combined with `--fit off`.
- **`58b4833a3` (`b13578`, PR `#35371`) & `eb5ae1050` (`b13538`, PR `#35226`):** eliminates redundant `ggml_cont`/`ggml_repeat` operations in `dflash2.cpp` and validates draft-device access to DFlash feature buffers.
- **`7e9975545` (`b13535`, PR `#35055`):** `mtmd` transfers multimodal embeddings directly into `llama_batch_ext`, avoiding extra host copies.
- **`5e6424ef9` (`b13580`, PR `#35283`):** unified token-aware chat parser for `Muse Glimmer` and `Muse Spark` with immediate grammar constraining.
- **`50283ac0e` (`b13581`, PR `#34309`):** `/v1/audio/transcriptions` honors requested language for `Qwen3-ASR`.
- **`8aa63a888` (`b13571`, PR `#35268`):** router request eviction guards and cleaner child-process cleanup.

### Vulkan, HIP/CUDA, Vocab & Other Backends
- **`d6b5810cc` (`b13579`, PR `#35244`):** fixes Vulkan BF16 matmul batch-alignment regressions and enforces F32 intermediates in fused MoE checks.
- **`055a5ff6d` (`b13527`, PR `#30821`):** avoids 8-bit vector pack/unpack on Qualcomm Adreno Vulkan drivers (`GGML_VK_AVOID_8BIT_VECTORS`).
- **`ca6e2e460` (`b13529`, `#35144`), `18e1bd7e5` (`b13548`, `#35243`), `9a618ae3f` (`b13551`, `#35307`), `223a76a1f` (`b13565`, `#35314`):** CUDA/HIP MMQ load-time re-quant of `Q3_K`, `IQ2_XS`, and `IQ2_S` to `Q8_0` (including RDNA4 `mmq-config-rdna4.cuh`), plus a small-K `mul_mat` path.
- **`38551e82b` (`b13572`, `#35303`), `f9e6c2572` (`b13574`, `#35304`), `517de4be6` (`b13531`, `#35163`):** pre-tokenizer parity fixes for `AFMOE`, `SUPERBPE`, `TINY_AYA`, `LAGUNA`, `DEEPSEEK_LLM`, `GPT4O`, and `TEKKEN`.
- **`3b72f5d93` (`b13549`, `#33441`), `03d923fdb` (`b13528`, `#35171`), `ca717f305` (`b13568`, `#35367`):** GPT-NeoX `GELU_ERF` default + `hidden_act` metadata, GGUF `pooling_type` validation, and `graph_optimize` forwarding through meta backend.

---

## 3. Existing Blocker Re-Check (`b13525` → `b13581`)

| Blocker | Status in `b13581` | Evidence |
|---|---|---|
| **Qwen4 HIP graphs crash workaround (`GGML_CUDA_DISABLE_GRAPHS=1`)** | **Still active** | `ggml/src/ggml-cuda/graph.cuh` had `0` commits in `b13525..b13581`. Bumped `_QWEN4_HIP_DISABLE_GRAPHS_VERIFIED_BUILD` to `13581`. |
| **Legacy `qwen4exp` (`Qwen3.8-Flash-Next`) MTP `GGML_ASSERT(buffer)`** | **Still open** | `ggml/src/ggml-backend.cpp` had `0` commits in `b13525..b13581` (`qwen4exp.cpp` only added QSA `--kv-offload-dir` split ordering in `#34174`). Bumped `_QWEN4EXP_MTP_HEAD_VERIFIED_BUILD` to `13581`. |
| **Multi-stream DFlash `target_hidden_size`** | **Still open** | `src/models/dflash.cpp` only replaced `ubatch.embd` with `ubatch.has_embd()` (`#35055`) without reading `dflash.target_hidden_size`. Bumped `_DFLASH_TARGET_HIDDEN_SIZE_VERIFIED_BUILD` to `13581`. |
| **Vulkan FP8 (`f8_e4m3`) KV cache (`issue #32315`)** | **Still open** | Issue `#32315` remains `OPEN`; `ggml-vulkan.cpp` `GGML_OP_SET_ROWS` still lacks `GGML_TYPE_F8_E4M3` destination support. |
| **NemoChonk `-sm tensor` (`PR #35165`) & `indexer_top_k` `n_kv_max` (`PR #35176`)** | **Still open** | Both PRs remain `OPEN` upstream (`nemochonk.cpp` only switched `build_indexer_mask` → `build_indexer_top_k` for `--kv-offload-dir` in `#34174`). AutoTuner keeps default layer split. |
| **Fork / unmerged PRs (`kolibri-1.1` `#32891`, `quokka`, `sensenova-loop` `#32588`, `raon1-nano` `#32200`, `olala` `#33432`, `rocmfpx` `#24185`, `prism` `#29058`, `diffusiongemma` `#24427`, `moe-cache-host-mib` `#33248`, `Q2_0M`/`Q2_1` KV `#33243`)** | **Still open** | Verified all remain `OPEN` via GitHub API on `2026-12-21`. |

---

## 4. New Model Settings (`169` → `171` across all 9 language packs) & GUI Refresh Enhancement

1. **`settings/quark.yaml` (`Empero Quark 150M (32K / 128K / 1M)`):**
   - `arch_fallback: [quark]`, `arch_authoritative: true`, `min_llama_build: 13559` (PR `#34041`), `max_context: 1048576` (auto-clamped to `32K`/`128K`/`1M` GGUF native context), `recommended_kv_quant: q8_0`, `--jinja` (keeps default reasoning enabled due to PR `#34041`'s documented `--reasoning off` PEG parser bug on `b13559..b13581`).
   - Exact hybrid SWA-256 + shortconv (`l_cache = 4`) accounting in `scanner.py` / `tuner.py`: `4` global GQA layers (`4,096 B/token` F16 KV) and `12` local shortconv layers (`110,592 B`/slot F32 state).
2. **`settings/relic-y2k.yaml` (`Relic-Y2K 20B Chat (General Reasoning)`):**
   - Matches `relic-y2k` / `relic_y2k` / `relicy2k` filenames on the shared `aion` architecture (`min_llama_build: 13433` PR `#34205`, converter `b13553` PR `#35159`, `max_context: 131072`, Qwen3 `<think>` sampling `temp=0.6`, `top_k=20`, `top_p=0.95`, `--jinja`).
   - Removed `arch_authoritative: true` from `settings/aion.yaml` (mirroring `muse-glimmer.yaml` + `muse-glimmer-1_5.yaml`) so `aion.yaml` remains the sole `arch_fallback: [aion]` owner for unrecognised `aion` GGUFs without overriding `relic-y2k.yaml`.
3. **GUI `🔄 Refresh` Button Also Refreshes `llama-server` (`qt_launcher.py`, `tuner.py`, all 9 `assets/languages/*.json`):**
   - Clicking `🔄 Refresh` now reloads YAML profiles, clears all 5 binary capability/version/marker caches (`tuner.clear_runtime_capability_caches()`, now including `_runtime_markers_present_cached`), re-discovers runnable `llama-server` builds across configured `llama_build_paths`, containers, and fallback auto-discovery, logs added/removed builds (`+N new` / `-N removed`), updates the `Fork:` dropdown, Expert Panel capabilities, Control API `/api/v1/runtimes`, and async hardware detection, AND refreshes live running `llama-server` instances (`_servers`, `/slots` cadence reset, `_server_combo`, and Control API status) alongside rescanning GGUF models.

---

## 5. Live `llama.cpp b13581` Verification on Dual-RDNA4 (48 GB VRAM + 48 GB RAM)

| Model | Backend | Context (`KV`) | Extras | Startup | Decode (`tok/s`) | Notes |
|---|---|---|---|---:|---:|---|
| `Bienenelfe-Mini-Q6_K` (`10.03 GiB`) | Vulkan `b13581` | `262,144` (`q8_0`) | — | `9.9 s` | **`291.0–315.5`** | `270.2 tok/s` prefill, clean `<think>` separation, `0` errors |
| `Bienenelfe-Mini-Q6_K` (`10.03 GiB`) | HIP `b13581` | `262,144` (`q8_0`) | — | `4.2 s` | **`151.8–153.5`** | `140.0 tok/s` prefill, clean `<think>` separation, `0` errors |
| `Muse-Glimmer-1.5-30B-UD-Q5_K_XL` (`20.28 GiB`) | HIP `b13581` | **`1,048,576`** (`q8_0`) | `mmproj` + `DFlash-2` | `32.0 s` | **`39.3–47.9`** | PR `#35371` DFlash2 + `#35283` Muse parser (`mean len 3.12–4.32`), accurate `"Red and blue"` vision |
| `Muse-Glimmer-1.5-30B-UD-Q5_K_XL` (`20.28 GiB`) | Vulkan `b13581` | **`1,048,576`** (`q8_0`) | `mmproj` + `DFlash-2` | `32.7 s` | **`11.1–13.5`** | PR `#35371` DFlash2 + `#35283` Muse parser (`mean len 3.24–4.32`), accurate `"Red and blue"` vision |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_S` (`131k`) | Vulkan `b13581` | `131,072` (`q8_0`) | `--ple` + `mmproj` + `draft-mtp` | `23.5 s` | `24.1` / **`92.3`** | `81.9–96.3%` MTP acc (`mean len 2.35–2.73`), PR `#35244` BF16 fix, `"Red and blue"` vision |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_S` (`131k`) | HIP `b13581` | `131,072` (`q8_0`) | `--ple` + `mmproj` + `draft-mtp` | `9.9 s` | **`95.4–96.0`** | `GGML_CUDA_DISABLE_GRAPHS=1` auto-set, `76.2–84.0%` MTP acc, `"Red and blue."` vision |
