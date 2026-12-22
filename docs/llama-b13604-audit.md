# llama.cpp b13604 Audit, Validated Auto-Context Capping, Expert Snapshot Fix, Full 70-Model Startup Audit & Drafter Pairing Fixes (AutoTuner v5.8.7)

**Audited upstream range:** `b13581` (`50283ac0e`, 1.2.0-dev) → `b13604` (`eab7ba7ff`, 1.2.0-dev) — **23 commits**.  
**Local Windows x64 binaries verified:**
- **Vulkan:** `L:\LAB\ai-local\b13604_vulkan_llama.cpp\build\bin\Release\llama-server.exe` (`version: 1.2.0-dev (build 13604, commit eab7ba7ff)`, `MSVC 19.52.37032.0`, embedded Shaderc, SHA-256 `d11fb293df40a95f056dbf57a408792ec222dfbff428d3b1b407bf0e1c27780a`)
- **HIP (ROCm 7.2, `gfx1201`):** `L:\LAB\ai-local\b13604_hip_llama.cpp\build\bin\llama-server.exe` (`version: 1.2.0-dev (build 13604, commit eab7ba7ff)`, `Clang 21.0.0`, multi-GPU verified, SHA-256 `f2e13ddc88673e46078abb432f9f52d0fe05fca0bdc8b6fa4a68b04901c11f97`)
- **Parity:** `--help` is byte-identical across local `b13604` Vulkan, `b13604` HIP, and `b13581` (`436` flags; `0` added, `0` removed; LF-normalized SHA-256 `e2bbe7069a87db4b29c9c58b6c81b476874e2b2f9507cc315d21dd9d58a1d6b3`; manifest committed in [docs/llama-b13604-server-flags.json](llama-b13604-server-flags.json)).

---

## 1. CLI Flag, Architecture, Projector & Env-Var Diff (`b13581` → `b13604`)

- **Added server flags:** `0` (`436` flags unchanged).
- **Removed server flags:** `0`.
- **Added architectures / projectors:** `0`.
- **Notable upstream commits (`23` commits):**
  - **`12e4ac331` (`PR #35332`):** `chat : refactor chat parsers into common_chat_dialect with reasoning effort caps` (refactors GPT-OSS, Muse Glimmer, LLM-jp-4.1, and Olala dialects with explicit reasoning-effort support).
  - **`a6e8ceb47` (`PR #35229`):** moves user configuration path from `~/.config/llama.cpp` to `~/.config/llama` (`%APPDATA%\llama`), service/data files under `~/.llama`, and adds `LLAMA_HOME` env var.
  - **`cbaade73f` (`PR #34386`):** `cuda : tile ssm_conv_state fusion along tokens for prompt batches` (improves prompt-batch prefill on hybrid GDN/SSM models such as Qwen3.5/Qwen4 on CUDA/HIP).
  - **`eab7ba7ff` (`PR #34494`):** `vulkan : enable multi_add fusion without RTE fp16 support`.
  - **`91723fcb9` (`PR #35450`):** `convert : fix minicpm5moe leading_dense_block_count`.
  - **`3432cc9af` (`PR #34961`):** `moe-cache : avoid double-counting speculative pages on Apple`.
  - **`30b3543c9` (`PR #34482`):** `ggml: name split host weight copies <backend>#<weight>#s<split>`.
  - **`f59b660b5` (`PR #35519`):** `llama : accept ACCEL devices for CPU layers in the fused op probe`.
  - **`a46f1ce76` (`PR #35489`):** `models: minimax-01: reject full_attention_interval=0`.

---

## 2. Existing Blocker Re-Check (`b13581` → `b13604`)

| Blocker | Status in `b13604` | Evidence |
|---|---|---|
| **Qwen4 HIP graphs crash workaround (`GGML_CUDA_DISABLE_GRAPHS=1`)** | **Still active** | `ggml/src/ggml-cuda/graph.cuh` had `0` commits in `b13581..b13604`. Bumped `_QWEN4_HIP_DISABLE_GRAPHS_VERIFIED_BUILD` to `13604`. |
| **Legacy `qwen4exp` (`Qwen3.8-Flash-Next`) MTP `GGML_ASSERT(buffer)`** | **Still open (reproduced live)** | Reproduced `GGML_ASSERT(buffer)` in `ggml-backend.cpp:346` on both `b13604` HIP and `b13604` Vulkan (`mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf`). Bumped `_QWEN4EXP_MTP_HEAD_VERIFIED_BUILD` to `13604`. |
| **Multi-stream DFlash `target_hidden_size`** | **Still open (reproduced live)** | Reproduced `check_tensor_dims: tensor 'fc.weight' has wrong shape; expected 12800, 2560, got 51200, 2560` on both `b13604` HIP and `b13604` Vulkan (`dflash-raon-1-mini-preview-Q8_0.gguf`). Bumped `_DFLASH_TARGET_HIDDEN_SIZE_VERIFIED_BUILD` to `13604`. |
| **Vulkan FP8 (`f8_e4m3`) KV cache (`issue #32315`)** | **Still open** | Upstream issue `#32315` remains `OPEN`. |
| **NemoChonk `-sm tensor` (`PR #35165`) & `indexer_top_k` `n_kv_max` (`PR #35176`)** | **Still open** | Both PRs remain `OPEN` upstream. |
| **Fork / unmerged PRs (`kolibri-1.1` `#32891`, `sensenova-loop` `#32588`, `raon1-nano` `#32200`, `olala` `#33432`, `rocmfpx` `#24185`, `prism` `#29058`, `diffusiongemma` `#24427`, `moe-cache-host-mib` `#33248`, `Q2_0M`/`Q2_1` KV `#33243`, BPE NFC `#30747`)** | **Still open** | Verified via GitHub API on `2026-12-22`. |

---

## 3. AutoTuner v5.8.7 Fixes (Root-Caused Live on `b13604` Across All 70 Local Models)

1. **Profile Validated Auto-Context Capping (`cap_auto_context` — `settings_loader.py`, `tuner.py`, 5 YAML profiles, all 9 language packs):**
   - `tuner.py` previously lifted `model_ctx_limit` to the GGUF's raw `native_context` even when a profile documented a lower validated preview/OCR ceiling (silently booting `edama-petit-0.1-31b-a3b` at `262,144` despite its `65,536` validated ceiling, where prompts >64K collapse into garbage on both HIP and Vulkan).
   - Added opt-in `cap_auto_context: true` to `ModelProfile` and enabled it on `edama-petit.yaml` (`65,536`), `mage-vl.yaml` (`32,768`), `nemotron-3-nano-omni.yaml` (`262,144`), `dots-ocr.yaml` (`32,768`), and `glm-ocr.yaml` (`16,384`). Auto mode respects `profile.max_context`, while explicit manual `user_ctx` overrides still reach up to the GGUF's native ceiling.
2. **Expert Auto Snapshot Replay (`_snapshot_edited_noncascading` — `qt_launcher.py`):**
   - Control API, launch, and benchmark paths previously passed `edited_noncascading=None` to `apply_expert_values()`, causing stale unedited single-GPU `n_cpu_moe` defaults (e.g. `batch=4096 / ubatch=4096 / batch_threads=24`) saved inside an Expert Auto snapshot to overwrite freshly auto-computed full-GPU `batch=1024 / ubatch=1024 / batch_threads=16` — cutting `edama-petit` prompt throughput in half (`2,271` vs `5,523 tok/s` HIP; `3,430` vs `7,140 tok/s` Vulkan).
   - Added `_snapshot_edited_noncascading(snap)` across all 3 replay sites: Expert Auto snapshots replay only explicitly edited non-cascading fields while legacy / measured `perform` snapshots (lacking `"noncascading_edits"`) keep verbatim replay.
3. **Eliminated AutoTuner-Triggered `llama-server` Startup Warnings (`W `, magenta warnings) Found in the 70-Model × 2-Backend Sweep (`tuner.py`):**
   - **`--no-cache-idle-slots` paired with `--cache-ram 0`:** Eliminates `W srv init: --cache-idle-slots requires --cache-ram, disabling` on all `/v1/systemone` decision models and whenever prompt caching is disabled (automatically filtered on pre-`--no-cache-idle-slots` binaries).
   - **Smart `--cache-reuse` gating (`_model_supports_cache_reuse`):** Skips `--cache-reuse 256` on contexts where `llama-server` (`server-context.cpp:1538/1554`) unconditionally disables it with a warning: multimodal (`--mmproj`, `34` models), non-causal/embedding/decision models, M-RoPE/IM-RoPE (`<arch>.rope.dimension_sections`), partial ISWA (`ctx > sliding_window` without `--swa-full`), and known non-shiftable caches (`step35`, `deepseek41`, `raon1nano`) — eliminating **52 startup warnings** across both HIP and Vulkan with zero functional change.
   - **Suppress speculative flags on non-generative models (`_is_non_generative_model`) & `Kev-4B` `batch == ubatch`:** Stops emitting unused `--spec-type ngram-mod` on `/v1/systemone` decision models and `--embeddings` encoders (and sets `prompt_cache_ram_mib = 0` on non-causal encoders like `embeddinggemma-2`), and sets `ubatch = batch` for embedding-mode causal decision heads (`kev`, `minicpm-ocr-jev`), eliminating `W embeddings enabled: setting n_batch = n_ubatch = 512` on `Kev-4B` (`512` → `2,048` batch).
4. **External Drafter Pairing Fixes (`scanner.py`):**
   - Added `"dflash2"` to `_DRAFT_FILENAME_TOKENS` and `dflash2?` to `_DRAFT_MARKER_RE` so `dflash2-Qwen4-35B-A3B-*.gguf` and `Nanbeige4.3-3B-Dflash2-*.gguf` auto-match their targets cleanly.
   - Allowed OpenBMB's `MiniCPM5-2B` ↔ `MiniCPM5-2.6B` size-label pair in `_size_labels_conflict`, enabling automatic pairing of `MiniCPM5-2B-F16.gguf` + `MiniCPM5-2.6B-DSpark.gguf` (live-verified `86.3–94.6%` acceptance, `105.4–124.8 tok/s` HIP / `112.4 tok/s` Vulkan).

---

## 4. Live `llama.cpp b13604` Verification on Dual-RDNA4 (48 GB VRAM + 48 GB RAM)

- **Full local library startup audit:** **138 / 138 launches passed** (`69 / 69` runnable models on HIP + `69 / 69` runnable models on Vulkan, including `DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS` `280 GiB` and all `4` fork-gated models on their matching `k11`/`rn`/`sn` HIP & Vulkan builds, with `VoxCPM2-BaseLM-F16` intentionally blocked as a Voice Lab TTS component) — **0 crashes, 0 OOMs, 0 boot failures**.

| Model | Backend | Context (`KV`) | Extras | Startup | Decode (`tok/s`) | Notes |
|---|---|---|---|---:|---:|---|
| `edama-petit-0.1-31b-a3b-Q8_0` (`30.92 GiB`) | Vulkan `b13604` | `65,536` (`q8_0`) | Auto cap (`b=1024/1024`) | `19.7 s` | **`129.6–130.4`** | Clean `<think>` + Japanese output |
| `edama-petit-0.1-31b-a3b-Q8_0` (`30.92 GiB`) | HIP `b13604` | `65,536` (`q8_0`) | Auto cap (`b=1024/1024`) | `23.4 s` | **`105.9–106.5`** | Clean `<think>` + Japanese output |
| `Bienenelfe-Mini-Q6_K` (`10.03 GiB`) | Vulkan `b13604` | `262,144` (`q8_0`) | No `cache_reuse` warn | `8.3 s` | **`316.9–319.5`** | Clean `<think>` separation |
| `Bienenelfe-Mini-Q6_K` (`10.03 GiB`) | HIP `b13604` | `262,144` (`q8_0`) | No `cache_reuse` warn | `8.0 s` | **`155.1–155.9`** | Clean `<think>` separation |
| `Muse-Glimmer-1.5-30B-UD-Q5_K_XL` (`20.28 GiB`) | Vulkan `b13604` | `1,048,576` (`q8_0`) | `mmproj` + `DFlash-2` | `38.8 s` | **`30.7–43.6`** | `1M` context, `0` errors |
| `Muse-Glimmer-1.5-30B-UD-Q5_K_XL` (`20.28 GiB`) | HIP `b13604` | `1,048,576` (`q8_0`) | `mmproj` + `DFlash-2` | `40.7 s` | **`39.0–40.0`** | `1M` context, `0` errors |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_S` (`35.7 GiB`) | Vulkan `b13604` | `131,072` (`q8_0`) | `--ple` + `mmproj` + `draft-mtp` / `DFlash2(attn_input)` | `39.9 s` | **`114.3`** / **`100.4`** | `86.3%` MTP acc / `mean len 2.93` DFlash2 |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_S` (`35.7 GiB`) | HIP `b13604` | `131,072` (`q8_0`) | `--ple` + `mmproj` + `draft-mtp` / `DFlash2(attn_input)` | `12.8 s` | **`103.9`** / **`115.6`** | `89.7%` MTP acc / `mean len 3.43` DFlash2 |
| `llm-jp-4.1-33b-thinking-Q4_K_M` (`19.01 GiB`) | HIP `b13604` | `65,536` (`q8_0`) | `EAGLE-3 Q8_0` | `8.5 s` | **`39.7`** (`26.7` base) | **`+49%`** speedup (`75.5%` acc, bit-identical greedy output) |
| `Llama-3.3-70B-Instruct-UD-Q4_K_XL` (`39.73 GiB`) | HIP / Vulkan `b13604` | `16,384` (`q8_0`) | `EAGLE-3 Q4_K_M` | `23.8 s` / `36.1 s` | **`19.2`** / **`10.0`** | **`+102%`** HIP (`9.5` base, `76.0%` acc) / **`+41%`** Vulkan (`7.1` base, `82.1%` acc), bit-identical greedy output |
| `Nanbeige4.3-3B-BF16` (`7.77 GiB`) | HIP / Vulkan `b13604` | `524,288` (`q4_0`) | `DFlash2 Q8_0` | `13.6 s` | **`27.3`** / **`23.6`** | **`+98%`** HIP (`13.8` base) / **`+31%`** Vulkan (`18.0` base), `0` warnings |
| `MiniCPM5-2B-F16` (`4.74 GiB`) | HIP / Vulkan `b13604` | `131,072` (`q8_0`) | Auto `2.6B-DSpark` | `5.2 s` | **`105.4–124.8`** / **`112.4`** | `86.3–94.6%` acc, auto-paired via `2B↔2.6B` fix |
| `Kev-4B` / `Clef-Flash` / `Julia-1` / `d1-3B` / `embeddinggemma-2` | HIP & Vulkan `b13604` | Native | `/v1/systemone` & `/v1/embeddings` | `0.8–7.8 s` | Valid JSON / `dim=768` | `0` `--cache-idle-slots`, `0` `--cache-reuse`, `0` `n_batch=n_ubatch` warnings |
