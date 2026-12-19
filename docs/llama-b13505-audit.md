# llama.cpp b13505 Audit, New Model Profiles, Live Testing & Fallow Audit (AutoTuner v5.8.3)

**Audited upstream range:** `b13435` (`0c93da0d7`, 1.2.0-dev) → `b13505` (`918ce9594`, 1.2.0-dev) — **70 commits**.  
**Local Windows x64 binaries verified:**
- **Vulkan:** `L:\LAB\ai-local\b13505_vulkan_llama.cpp\build\bin\Release\llama-server.exe` (`version: 1.2.0-dev (build 13505, commit 918ce9594)`, `MSVC 19.52.37032.0`, embedded Shaderc verified, SHA-256 `e2e80039f00a7a9cdeb0a0ffe0cbe638b2ff967b3438e08a7fb48f6783efa1b6`)
- **HIP (ROCm 7.2, `gfx1201`):** `L:\LAB\ai-local\b13505_hip_llama.cpp\build\bin\llama-server.exe` (`version: 1.2.0-dev (build 13505, commit 918ce9594)`, `Clang 21.0.0`, multi-GPU verified, SHA-256 `b1b9e58494f9ab6edea8c4177d25b58c57fea72def6dc8c0ce9d93a3f7c8280e`)
- **Parity:** `--help` is byte-identical across Vulkan and HIP (`435` flags; SHA-256 `3514f70f6da1ba1c16906f44a1bfce77103999dbd9cca7c55ef852d943d478ea`; manifest committed in [docs/llama-b13505-server-flags.json](llama-b13505-server-flags.json)).

---

## 1. CLI Flag, Architecture & Projector Diff (`b13435` → `b13505`)

- **Removed server flags:** `0` (all existing AutoTuner flags remain 100% valid).
- **Added server flags (`+2`, PR `#33562` / `b13482`, commit `a537382b2`):**
  - `--kv-unified-preempt` / `--no-kv-unified-preempt` (boolean, env `LLAMA_ARG_KV_UNIFIED_PREEMPT`, default enabled): when the unified KV cache is full, pauses the newest request and recomputes it later instead of erroring out. Exposed via `RuntimeCapabilities.supports_kv_unified_preempt`.
- **Added architectures (`+1`):**
  - `nemochonk` (`b13444`, PR `#35028`, commit `80ca635e1`): Mistral 5 NemoChonk Nano (`95.2B-A6.7B`) and Flash (`422.1B-A24.1B`) hybrid GDP linear-attention + sparse DSA MQA + latent MoE + 3-stream hyper-connections + Pixtral vision (`mmproj`).
  - Built-in MTP head loading (`--spec-type draft-mtp` without `-md`) added in `b13448` (PR `#35052`, commit `3ea58b123`).
- **Added multimodal projectors (`+1`):**
  - `muse-glimmer-1.5` (`b13489`, PR `#35153`, commit `b4db4ebf8`): Meta Muse Glimmer 1.5 vision & video projector (`clip.vision.projector_type = muse-glimmer-1.5`). Added `"muse-glimmer-1.5": (13489, "PR #35153")` to `_MMPROJ_PROJECTOR_MIN_BUILD`.
- **Notable runtime & backend improvements in `b13435..b13505`:**
  - `7de71dc21` (`b13445`, PR `#32358`): shared-prefix prompt reuse across concurrent server slots.
  - `e1c548b6b` (`b13442`, PR `#34436`): BF16 accumulation in the Pixtral vision graph (used by NemoChonk `mmproj`).
  - `77ea610b2` (`b13459`, PR `#34462`): separated NextN hidden-state width (`n_embd_nextn`) from `n_embd_out` (fixes `--embedding` warmup on `qwen4exp`/`deepseek4`).
  - `c000059b9` (`b13469`, PR `#34863`): separate draft compute buffers when using `-sm tensor` (prevents graph-reuse invalidation).
  - `775593b4b` (`b13470`, PR `#31512`): CUDA/HIP kernels for `TQ1_0` and `TQ2_0` ternary quantizations.
  - `000778bff` (`b13477`, PR `#34577`): MoE cache in-graph lookup/fill now engages properly on default `mmap` loads.
  - `9eb67f8fe` (`b13484`, PR `#32741`): CUDA/HIP sparse tile FlashAttention masking tuned for RDNA3/4 and CDNA1.
  - `af0cdb0a1` (`b13495`, PR `#35021`): dedicated pre-tokenizer regex engine replacing `std::regex`.
  - `fc811bad2` (`b13502`, PR `#34768`): CUDA/HIP few-row MMQ for `MXFP4`.
- **Open blockers re-checked (`b13435..b13505`):**
  - `ggml/src/ggml-cuda/graph.cuh` and `ggml/src/ggml-backend.cpp` had `0` commits; `src/models/dflash.cpp` only moved `create_memory` (PR `#35070`) without adding `target_hidden_size`. Bumped `_QWEN4_HIP_DISABLE_GRAPHS_VERIFIED_BUILD`, `_QWEN4EXP_MTP_HEAD_VERIFIED_BUILD`, and `_DFLASH_TARGET_HIDDEN_SIZE_VERIFIED_BUILD` to `13505`.
  - Upstream open follow-up PRs noted for `nemochonk`: `-sm tensor` (`#35165`), `indexer_top_k` as `n_kv_max` (`#35176`), and GDP recurrent rollback replay (`#35025` / `#35206`) remain open; AutoTuner keeps `-sm layer` and full recurrent-state checkpoint accounting.

---

## 2. New & Updated Model Profiles (`165` → `169` across all 9 language packs)

1. **`settings/nemochonk.yaml` (`Mistral 5 NemoChonk (Nano 95B / Flash 422B)`):**
   - `arch_fallback: [nemochonk]`, `min_llama_build: 13444` (embedded MTP gated at `b13448`, PR `#35052`), `max_context: 1048576`, official sampling `temp=1.0`, `top_p=1.0`, `min_p=0.005`, `--jinja`, `draft_max: 3`.
   - Exact hybrid layer & memory accounting in `scanner.py` / `tuner.py`: per-layer `head_count_kv` zero-entry detection (`8` trunk MQA/DSA attention + `32` GDP recurrent layers), Householder `r=3` conv + square `128×128` recurrent state (`54.19 MiB`/slot, exact to `src/models/nemochonk.cpp`), DSA K-only indexer cache (`indexer.key_length = 128`), and `--spec-draft-n-ubatch 64` applied to same-architecture external MTP sidecars (`mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`).
2. **`settings/muse-glimmer-1_5.yaml` (`Muse Glimmer 1.5 30B (Meta)`):**
   - Dedicated 1.5 profile (`max_context: 1048576`, `temp=1.0`, `top_p=0.95`, `top_k=64`, `--jinja`, `--reasoning-preserve`, DFlash-2 `draft_max: 15`) while keeping Muse Glimmer 1.0 (`131k`) intact on `muse-glimmer.yaml`.
   - Enforces `b13489+` (PR `#35153`) automatically whenever the `muse-glimmer-1.5` vision/video `mmproj` is paired.
3. **`settings/bienenelfe-mini.yaml` (`Bienenelfe-Mini 11.9B-A0.65B (Aleph Alpha)`):**
   - Dedicated profile (`min_llama_build: 13172` PR `#34301`, `max_context: 262144` / `1M` RoPE-extensible, `temp=1.0`, `top_p=0.99`, `top_k=128`, `--jinja`). Unlike Bienenelfe 1.1 (`kolibri-1.1` PR `#32891`), Bienenelfe-Mini runs directly on mainline `llama.cpp b13172+` without any fork build.
4. **`settings/matilda-quokka.yaml` (`Matilda Quokka 1 40B (Maincode)`):**
   - Dense 39.1B multimodal retrofit transformer (`quokka` architecture: 72 Gated DeltaNet + 24 Gated Attention + F32 Relay layer + 0.46B image tower, `262,144` ctx). Gated via `required_runtime_markers: [quokka]` so stock unpatched `llama.cpp` is refused cleanly pre-launch while Maincode's patched build (`MaincodeHQ/matilda-quokka`, `0001-quokka-architecture.patch`) or a future mainline merge unlocks automatically. Official sampling `temp=1.0`, `top_p=0.95`, `top_k=20`, `--jinja`, `--reasoning-preserve`.
5. **`settings/kimi-k3_1.yaml` (`Kimi K3.1 / Matilda-K3.1 Pro (Moonshot / Maincode)`):**
   - Added `--reasoning-preserve` (required by both `moonshotai/Kimi-K3.1-Pro` and `Maincode/Matilda-K3.1-Pro` model cards for multi-turn & tool calling) and added `matilda-k3.1` / `matilda-k31` filename patterns.

---

## 3. Live `llama.cpp b13505` Verification on Dual-RDNA4 (48 GB VRAM + 48 GB RAM)

| Model | Backend | Context (`KV`) | Extras | Startup | Decode (`tok/s`) | Notes |
|---|---|---|---|---:|---:|---|
| `Bienenelfe-Mini-Q6_K` (`10.03 GiB`) | Vulkan `b13505` | `262,144` (`q8_0`) | — | `9.7 s` | **`257.70`** | Full GPU (`R9700`), clean `<think>` separation, `0` graph reallocs |
| `Bienenelfe-Mini-Q6_K` (`10.03 GiB`) | HIP `b13505` | `262,144` (`q8_0`) | — | `8.2 s` | **`156.61`** | `240.62 tok/s` prefill, clean `<think>` separation |
| `Muse-Glimmer-1.5-30B-UD-Q5_K_XL` (`20.28 GiB`) | HIP `b13505` | **`1,048,576`** (`q8_0`) | `mmproj` + `DFlash-2` | `31.7 s` | **`31.15` / `62.60`** | `mean len 3.00–5.00` (`26.7%` vision acc); accurate `"red and blue"` vision |
| `Muse-Glimmer-1.5-30B-UD-Q5_K_XL` (`20.28 GiB`) | HIP `b13505` | **`1,048,576`** (`q8_0`) | `mmproj` (no draft) | `27.2 s` | `25.16–25.53` | `356.19 tok/s` prefill; accurate `"red and blue"` vision |
| `Muse-Glimmer-1.5-30B-UD-Q5_K_XL` (`20.28 GiB`) | Vulkan `b13505` | **`1,048,576`** (`q8_0`) | `mmproj` (no draft) | `29.7 s` | `23.52–24.95` | `229.51 tok/s` prefill; accurate `"red and blue"` vision |
| `Muse-Glimmer-1.5-30B-UD-Q5_K_XL` (`20.28 GiB`) | Vulkan `b13505` | **`1,048,576`** (`q8_0`) | `mmproj` + `DFlash-2` | `35.3 s` | `9.51–16.38` | `mean len 3.10–3.49`; accurate vision (HIP preferred for DFlash-2) |
| `NemoChonk-Nano-95B-A7B-Preview-UD-IQ3_XXS` (`38.56 GiB`) | HIP `b13505` | `65,536` (`q4_0`) | `mmproj` + `mtp-Q8_0` | `64.7 s` | **`29.24–30.70`** | `ncmoe=4`, **`72.0–82.6%` MTP acc** (`mean len 2.38–2.46`), `"Red and blue."` in `2.6 s` |
| `NemoChonk-Nano-95B-A7B-Preview-UD-IQ3_XXS` (`38.56 GiB`) | Vulkan `b13505` | `65,536` (`q4_0`) | `mmproj` + `mtp-Q8_0` | `78.4 s` | `14.67` / **`31.38`** | `ncmoe=4`, **`78.1–84.6%` MTP acc** (`mean len 2.38–2.42`), coherent vision in `2.4 s` |

---

## 4. Fallow Report Audit & `integrations/pi/autotuner.ts` Hardening

- Ran `fallow` (`v2.99.0`) across TypeScript/JS files (`integrations/pi/autotuner.ts`, `benchmark-site/index.html`):
  - **Before:** Health score `80 B`, `12` functions above complexity/CRAP threshold (3 critical up to cyclomatic `25` / CRAP `650.0`), `0` dead code, `0` duplicates, `0` security findings.
  - **Real defects caught & fixed during remediation:**
    1. `buildLoraPatch`: non-numeric or missing `/lora scale` arguments (e.g. `/lora scale 0 abc` or `/lora scale 0`) previously produced `NaN` (`JSON.stringify` → `scale: null`) or silently defaulted to `1`; now validated with `Number.isFinite` and surfaces an inline usage warning without issuing malformed `POST /api/v1/lora-adapters` requests.
    2. `resolveConnection`: explicit `AUTOTUNER_API_URL` + `AUTOTUNER_API_KEY` environment variables previously still read `control_api.json` / `autotuner_settings.json` on disk; now short-circuits disk discovery cleanly.
  - **After:** Health score **`90 A`**, **`0` functions above threshold**, max CRAP risk reduced **`650.0` → `20.0`**, maintainability `91.6`, verified with `tsc --strict`, live `pi --list-models autotuner`, and a new Node.js regression test in `tests/test_control_api.py`.
