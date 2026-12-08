# llama.cpp b13075 / b13077 Audit (`b13044` → `b13077` + `master`)

- **Latest GitHub Release Audited:** [`b13077`](https://github.com/ggml-org/llama.cpp/releases/tag/b13077) (`9b2d8001a`, `1.1.1-dev`, **33 upstream commits** after `b13044`), plus post-`b13077` `master` commits through `0a59041a3` (**35 additional commits** inspected on 2026-12-08).
- **Latest Stable Release:** **`v1.1.1`** (`b12977`, commit `1579b0254`).
- **Local Windows x64 Binaries Audited (`--version`, `--help`, live `Qwen4-35B-A3B-GSQ-RCO-IQ3_S` + `--ple` + `draft-mtp` + `mmproj` executed on both):**
  - Vulkan: `b13075_vulkan_llama.cpp` (`c0bdc415b`, MSVC `19.52.37029.0`, SHA-256 `3146ce60308b79032ed214d49c99866e69e680dbb0bcee7e9635e43196633b6d`)
  - HIP: `b13075_hip_llama.cpp` (`c0bdc415b`, Clang `21.0.0`, ROCm 7.2, `gfx1201`, SHA-256 `0dcd465f9afdc1033ad09309e81124ef4f83a6291dafe84bc827ebae507c10ef`)
  - Test hardware: Intel Core Ultra 9 285K (24C/24T, AVX2 + AVX-VNNI + BMI2) + AMD Radeon **AI PRO R9700** (32 GB, `gfx1201`, `ROCm0` / `Vulkan1`) + AMD Radeon **RX 9070 XT** (16 GB, `gfx1201`, `ROCm1` / `Vulkan0`), Windows Adrenalin `DRIVER_ID_AMD_PROPRIETARY`.
- **CLI Flag Parity (`b13044` → `b13075` → `b13077`):** `--help` output is **100% byte-identical** across `b13075` Vulkan, `b13075` HIP, `b13044`, `b13030`, `b13007`, `b12977`, and `b12942` (**430 option names / 344 long options**, 0 added, 0 removed, LF-normalized SHA-256 `d56492216fc0c9d191325276436941a8e2e19345f655f37698f7b8a1c74498bf`), and `common/arg.cpp` had 0 changes between `b13075` (`c0bdc415b`) and `b13077` (`9b2d8001a`). See [`docs/llama-b13075-server-flags.json`](llama-b13075-server-flags.json).
  - *Post-`b13077` `master` note (`f98f290aa`, PR `#34107`):* `--ui-agent` is deprecated and ignored (Llama Chat now offers browser tools & direct MCP servers on any `llama-server`); `--agent` remains active for server tools + CORS proxy. AutoTuner does not emit `--ui-agent`.

---

## 1. Key Upstream Commits (`b13044` → `b13077`, 33 Commits)

| Commit | PR | Summary | Impact on AutoTuner |
|---|---|---|---|
| `9b2d8001a` | `#33682` | `CUDA: sparse flash attention decode for a q8_0 K/V cache` | Automatic CUDA/HIP `qwen4exp` Q8_0 sparse FA decode speedup (68 → 122 t/s @ 128k). |
| `c0bdc415b` | `#33990` | `metal : enable sparse FA path for F8_E4M3 KV cache` | Automatic Metal sparse FA FP8 KV path. |
| `4f4b5b261` | `#33716` | `ggml-backend: in-place op must be scheduled on a backend that can write the tensor` | Automatic multi-backend view/in-place scheduling safety fix. |
| `b40e0def7` | `#33777` | `server : clear the prompt of slots aborted by a failed decode` | Automatic server slot cleanup fix on aborted decodes. |
| `aace1f594` | `#33528` | `vulkan : fix ROUND for values just below 0.5 and large odd integers` | Automatic Vulkan rounding accuracy fix. |
| `9ffa84fc8` | `#33966` | `Don't fetch experts with direct I/O if already pinned` | Hybrid Windows CUDA pinning + Direct I/O optimization (`b13066+`): skips Direct I/O for pinned experts and splits the `(ram_total/2 - 4 GiB)` WDDM pin cap across multi-GPU setups. |
| `321f8bba0` | `#33071` | `model : fix grovemoe adjugate experts input and routing weights` | Added dedicated `settings/grovemoe.yaml` (`min_llama_build: 13065`). |
| `5bc3f57a4` | `#33896` | `model, convert : support untied lm_head for command-r and cohere2` | Automatic `command-r` / `cohere2` untied head support. |
| `b11253a1d` | `#33267` | `vulkan: flash attention split_k and MLA optimizations` | Automatic Vulkan FA split-K & MLA speedup. |
| `999c3ff8f` | `#31764` | `vulkan: add IQ4_NL scalar MMQ (integer dot) matmul` | Automatic Vulkan `IQ4_NL` MMQ speedup. |
| `bfc7585f8` / `90cbf22e9` | `#33913` / `#33911` | `cuda / metal : add F8_E4M3 support for the lightning indexer` | Automatic FP8 lightning indexer support on CUDA/Metal. |
| `dd3417bdc` | `#33802` | `vocab: fix the int32 overflow of the detokenized length` | Automatic long-context detokenization overflow fix. |
| `d7e1e799b` | `#33576` | `CUDA: use row strides in the CUB cumsum path, reject non-contiguous rows` | Automatic CUDA/HIP CUB cumsum safety fix. |

### Post-`b13077` `master` Commits Inspected (`b13077` → `0a59041a3`)
- `218c576c8` (`#33853`): `model : fix fused QKV support in qwen4exp` — automatic fix for `--fuse-qkv` Qwen4 conversions.
- `f98f290aa` (`#34107`): `ui: the browser's tools in every chat, llama-server's with --agent` — deprecates `--ui-agent` (AutoTuner unaffected).
- `e58e01624` (`#34038`): `llama: (iOS) allow using moe cache with direct io` — iOS-only (`F_NOCACHE`).
- `5f44d5c8e` (`#34077`): `convert: add Mage-VL base model support` — complements `#31819` (`b12192`); added dedicated `settings/mage-vl.yaml`.
- `4f9c6e7bf` (`#33868`): `CUDA: fuse the GDN conv state and prologue chains` — automatic GDN fusion speedup for Qwen3.5/3.6/Qwen4.
- `882eca0e0` (`#34101`): `server: thin out old context checkpoints by the min-step spacing`.
- `0a59041a3` (`#33948`): `server : normalize single Anthropic text blocks for prompt caching`.

---

## 2. Qwen4 ROCm/HIP Stability Finding & External `--ple` Shard Verification (`b13075`)

### Temporary Qwen4 HIP/ROCm Graph Workaround (`GGML_CUDA_DISABLE_GRAPHS=1`)
- On Windows ROCm/HIP 7.2 (reproduced through `b13075` on dual-RDNA4 with `Qwen4-35B-A3B-UD-Q6_K_XL`, `--spec-type draft-mtp,ngram-map-k4v`, and 2-GPU `--tensor-split`), default HIP graph capture/replay triggers intermittent **`amdhip64_7.dll+0x11897f`** crashes (**11 crashes** across a 6-stage benchmark suite).
- Setting **`GGML_CUDA_DISABLE_GRAPHS=1`** (`ggml/src/ggml-cuda/graph.cuh:66`) eliminates the crashes completely: **0 crashes** across all 6 stages (`103,314` generated tokens, `34.8 min` continuous single `llama-server.exe` process). Vulkan is completely unaffected without any flag.
- AutoTuner now injects `GGML_CUDA_DISABLE_GRAPHS=1` automatically in `compute_config()` strictly for official `Qwen4` (`qwen4exp`) launches on ROCm/HIP GPU backends (`qwen4_hip_disable_graphs_needed()`), surfacing a transparent preview chip (`HIP Graphs: Off`) and `runtime_capabilities_note`.

### ISTA-DASLab `Qwen4-35B-A3B-GSQ-RCO` External `--ple` Auto-Pairing & MTP Verification
- Verified local `I:\models\Alibaba\Qwen4\ISTA-DASLab\Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf` SHA-256 (`4177fa7433d4f4d98a079d2520ae85316151ed883b2a2f2fd1ab05d18c2d73c6`) matches the HuggingFace `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` Dec 7 updated-MTP file byte-for-byte (no `patch_mtp.py` needed).
- `scanner.py` now classifies single-tensor `per_layer_token_embd.weight` GGUFs (`Qwen4-35B-A3B-ngram-Q8_0.gguf` / `-BF16.gguf`, flat or inside `ngram/` / `ple/`) as external PLE shards rather than standalone models, pairs them onto `ModelEntry.ple_shard`, folds their byte size into `read_lazy_size_bytes` / `size_bytes`, and `tuner.py` emits `--ple <path>` (verified against `src/llama-model-loader.cpp` PR `#31185`, `b12233+`).
- Live-verified on `b13075` with `--ple`, `--mmproj mmproj-Qwen4-35B-A3B-BF16.gguf`, and `--spec-type draft-mtp,ngram-map-k4v` (`draft_max=2`):
  - **Vulkan `b13075` (resident PLE in RAM):** ready `36.4s`, **`67.6 tok/s`** decode, **`91.36%` draft acceptance** (`148/162`, mean len `2.72`).
  - **HIP `b13075` (`--lazy-mode on`, `GGML_CUDA_DISABLE_GRAPHS=1`):** ready `12.6s`, **`97.1 tok/s`** decode (fits single 32 GB R9700), **`90.97%` draft acceptance** (`141/155`, mean len `2.62`).

---

## 3. Blocker Re-Verification on `b13075` / `b13077`

| Blocker | Upstream Ref | Status on `b13075` / `b13077` |
|---|---|---|
| Legacy preview `qwen4exp` MTP head (`mtp-Qwen3.8-Flash-Next-*.gguf`) | `ggml-backend.cpp:346` | **Still open** (`src/models/qwen4exp.cpp` unchanged `b13044..b13075`). Bumped `_QWEN4EXP_MTP_HEAD_VERIFIED_BUILD = 13075`. |
| Multi-stream DFlash (`dflash.target_hidden_size`) | `src/models/dflash.cpp` | **Still open** on mainline (`target_hidden_size` absent in `b13075`). Bumped `_DFLASH_TARGET_HIDDEN_SIZE_VERIFIED_BUILD = 13075`. |
| `Qwen4` ROCm/HIP graphs (`amdhip64_7.dll+0x11897f`) | Windows ROCm 7.2 | **Workaround active:** AutoTuner auto-sets `GGML_CUDA_DISABLE_GRAPHS=1` on HIP (`_QWEN4_HIP_DISABLE_GRAPHS_VERIFIED_BUILD = 13075`). |
| Vulkan FA flip shader on Windows AMD Adrenalin | `ggml-vulkan.cpp:1392` | **Still guarded** (`driver_id != eAmdProprietary`); `GGML_VK_FORCE_FA_FLIP` stays unset. |
| Vulkan FP8 KV (`F8_E4M3` in `SET_ROWS`) | Issue `#32315` | **Still open** (`F8_E4M3` absent in `ggml_vk_set_rows`). |
| `qwen4exp` FP8 KV cache | PR `#33912` | **Open**. |
| Minimum thinking-token floor (`--reasoning-budget-min`) | `common/arg.cpp` | **Still absent** on mainline (fail-closed `False`). |
| Ling 3.x VL (`bailingmoe3`) long-context RoPE pair ordering | Issue `#33079` | **Open** (documented in `settings/ling-3_2.yaml`). |
| `ERNIE 5.5` (`ernie5_5`) / `GigaChat 4` (`gigachat4`) / `GigaChat 3.5` (`gigachat35`) | PRs `#33875`, `#32767`, `#25342` | **Open**; dedicated profiles added with runtime-marker auto-unlock. |
| `NVIDIA Nemotron 3.5 Decision 8B` / `Unlimited-SVG` 2048px / `Granite Docling v2` | PRs `#33620`, `#33436`/`#33456`, Issues `#33596`/`#33607` | **Open**; profiles added/updated cleanly. |
| `ROCmFPX` / `PrismML` / `DiffusionGemma` / `SenseNova-Loop` / `Raon-1 Nano` / `Olala` / MoE SSD host cache / `Q2_0M`/`Q2_1` KV | PRs `#24185`, `#29058`, `#24427`, `#32588`, `#32200`, `#33432`, `#33248`, `#33243` | **Still open** on mainline. |
