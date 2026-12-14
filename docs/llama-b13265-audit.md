# llama.cpp b13265 Audit (`b13145` / `b13171` → `b13265`)

- **Mainline Build Audited:** `b13265` (commit `d6d4bb970`, version string `1.1.1-dev (build 13265, commit d6d4bb970)`).
- **Local Windows x64 Binaries Audited (`--version`, `--help`):**
  - **Vulkan:** `L:\LAB\ai-local\b13265_vulkan_llama.cpp\build\bin\Release\llama-server.exe` (MSVC `19.52.37032.0`, SHA-256 `930bd4020e02a2befe6e8f7c20ef04d1da3ec8c9cd7219c056eb9d4e60c6938d`)
  - **HIP (ROCm 7.2, `gfx1201`):** `L:\LAB\ai-local\b13265_hip_llama.cpp\build\bin\llama-server.exe` (Clang `21.0.0`, SHA-256 `b5b6e00ab2c4b67d54e2d607b017bc89790ec19cb9371a3fd59cfc51b66876e0`)
  - `--help` output is byte-identical across both binaries (`help_sha256`: `3279532414ad01f5418680d4575a1db0f592706f540ea6916395503d6833979f`). See [`docs/llama-b13265-server-flags.json`](llama-b13265-server-flags.json).

---

## 1. CLI & Build Recipe Changes (`b13171` → `b13265`)

- **New `llama-server` CLI Flags (`b13177`, `b13229`):**
  - `--service-sock <path>` (`b13177`, option taking a socket path value; registered in `tuner._ARG_FLAGS_WITH_VALUES`).
  - `--chat-input-special` / `--no-chat-input-special` (`b13229`, paired toggle alias group registered in `tuner._MERGE_ALIAS_GROUPS`).
  - Also registered `-kvu` / `--kv-unified` / `-no-kvu` / `--no-kv-unified` in `tuner._MERGE_ALIAS_GROUPS`.
  - **0 flags removed** that AutoTuner generates or manages.
- **Vulkan On-Demand Shaderc Shader Build (`d6d4bb970` / `ggml/src/ggml-vulkan`):**
  - Mainline moved shader compilation from upfront `.comp.cpp` embeds to Shaderc on-demand compilation (`ggml-vulkan-shader-variants.cpp`, `ggml-vulkan-shader-sources.cpp`, `gen/` build tree).
  - Updated `Reset-StaleVulkanShaderBuildState` in `building llama.cpp/windows_llama_build_common.ps1` and `tests/test_build_recipes.py` to clean `gen`, `ggml-vulkan-shader-variants.cpp`, and `ggml-vulkan-shader-sources.cpp` alongside legacy shader build artifacts when Vulkan SDK / `CMakeCache.txt` changes.

---

## 2. New Architectures, Tokenizers & Profiles (`b13172` → `b13265`)

| Item | Mainline Build / PR | AutoTuner Action |
|---|---|---|
| `bienenelfe1` arch | `b13172` / PR `#34301` | Added to `_ARCH_MIN_BUILD`, `_KNOWN_MOE_ARCHS`, `is_kolibri11_model()`, `kolibri_mainline_overrides()`, and `settings/bienenelfe.yaml` `arch_fallback: [bienenelfe1]`. |
| Spark 2.5 / X2.6 DSpark (`fc_norm`, `attn_gate`) | `b13178` / PR `#34316` | Added `_MIN_SPARK25_DSPARK_BUILD = 13178` check in `check_draft_model_build()` when `fc_norm.weight` is present; updated `settings/spark2_5.yaml`. |
| `cohere_asr_v2` encoder-decoder + projector | `b13189` / PR `#34034` | Added to `_ARCH_MIN_BUILD`, `_MMPROJ_PROJECTOR_MIN_BUILD`, `is_enc_dec_model()` (`n_parallel=1` clamp), and new profile `settings/cohere-transcribe-2.yaml`. |
| `bilge` pre-tokenizer | `b13192` / PR `#34408` | Added to `_TOKENIZER_PRE_MIN_BUILD`. |
| `nvidia-nemotron-decision` decision type | `b13205` / PR `#33620` | Added to `_DECISION_TYPE_MIN_BUILD` and updated `settings/decision-systemone.yaml`. |
| `pockettts` (`Phonon`) | `b13241` / PR `#34439` | Added new TTS profile `settings/phonon.yaml`. |

---

## 3. Parallel KV (`-c` / `--parallel` / `--kv-unified`) Alignment with `llama-context.cpp`

Inspected `src/llama-context.cpp` (L200–205, L388–478), `src/models/qwen4exp.cpp`, and `src/models/minimax-m3.cpp` in `b13265`:

- **True `-c` Semantics:** In `llama.cpp`, `-c N` sets the TOTAL KV cache pool across all `n_parallel` slots (`cparams.n_ctx = N`), NOT per-slot KV × `n_parallel`:
  - With `--no-kv-unified` (non-unified): `n_ctx_seq = GGML_PAD(n_ctx / n_parallel, 256)` and `n_ctx = n_ctx_seq * n_parallel` (`P * (C/P) = C`).
  - With `--kv-unified`: `n_ctx_seq = n_ctx` (all slots dynamically share the `C`-token pool).
- **Root Cause Fixed:** AutoTuner previously divided `kv_budget_gb` by `n_parallel` AND multiplied `qwen4exp` compute buffers and `estimated_kv_gb` by `n_parallel`, causing `Qwen4-35B-A3B` at ~1M + `--parallel 4` to collapse to ~116k. Removed the bogus `* n_parallel` / `/ n_parallel` KV multipliers while retaining the per-slot compute workspace reserve (`0.6 GiB * n_parallel`) and scaling F32 recurrent state with `n_parallel` (`rs_replay` enabled for `b12977+` GDN/KDA architectures).
- **Architecture Rules:**
  - `qwen4exp`, `glm5-next`, sparse `indexer_kpool > 0`, and `hy_v4_flash`: `kv_unified="auto"` resolves `kv_unified_effective=True` when `n_parallel > 1` (preserving `auto_fkvr` K-pool reuse and matching `hy_v4_flash` forced unified KV).
  - `minimax-m3`: non-unified when `n_parallel > 1` (`streams_ok = !kv_unified`), emitting an explicit warning if forced `on`.
  - `kolibri1` / `bienenelfe1` (1.1) and encoder-decoder models (`cohere_asr_v2`, `t5`, `t5encoder`): clamp `n_parallel = 1` with `n_parallel_clamped = True`.
  - Non-unified multi-slot plans scale per-slot native/RoPE limits accurately without false RoPE activation and snap auto/clamped `-c` to `256 * n_parallel`.
