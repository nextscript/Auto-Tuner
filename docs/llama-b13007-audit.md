# llama.cpp b13007 Audit (`b12977` → `b13007`)

- **Tag / Commit:** `b13007` (`8f50b1db9`, `1.1.1-dev`), **30 upstream commits** after `v1.1.1` / `b12977` (`1579b0254`).
- **Local Windows x64 binaries audited (`--help` executed on both):**
  - Vulkan: `b13007_vulkan_llama.cpp` (MSVC `19.52.37029.0`)
  - HIP: `b13007_hip_llama.cpp` (Clang `21.0.0`, ROCm 7.2, `gfx1201`)
  - Test hardware: AMD Radeon **AI PRO R9700** (32 GB, `gfx1201`) + AMD Radeon **RX 9070 XT** (16 GB, `gfx1201`), Windows Adrenalin `DRIVER_ID_AMD_PROPRIETARY` (`26.10.44 (LLPC)`).
- **CLI flag parity:** `--help` output is **byte-identical** across `b13007` Vulkan, `b13007` HIP, `b12977`, and `b12942` (**430 option names / 344 long options**, 0 added, 0 removed, LF-normalized SHA-256 `d56492216fc0c9d191325276436941a8e2e19345f655f37698f7b8a1c74498bf`). See [`docs/llama-b13007-server-flags.json`](llama-b13007-server-flags.json).

---

## 1. Key Upstream Commits (`b12977` → `b13007`)

| Commit | PR / Build | Summary | Impact on AutoTuner |
|---|---|---|---|
| `c3e91d61a` | `#33683` (`b12994`) | `vulkan: tune Flash Attention flip shader for RDNA3/4 large ubatch` | Automatic on Mesa RADV (`-fa on`, `ub >= 64`); disabled on Windows AMD proprietary driver (see §2). |
| `0a069810e` | `#33778` | `qwen4exp: normalize the MTP hidden input over the full hc*n_embd width` | Higher self-fed Qwen4 MTP draft acceptance; no GGUF re-conversion needed. |
| `a105b1924` | `#33702` | `qwen4exp: MTP eh_proj as one matmul over all streams and tokens` | Faster Qwen4 MTP forward pass; no flag change. |
| `0379ee269` | `#33705` | `vulkan: clamp rms_norm_mul_rope read to avoid OOB` | Stability fix for Vulkan fused norm+RoPE shader. |
| `66f43d51f` | `#33701` | `chat: apply named tool_choice in the qwen3-coder parser` | Automatic in server chat handler. |
| `d293b7dad` | `#30523` | `llama: return an error instead of aborting when a batch exceeds n_batch or n_ubatch` | Graceful HTTP error instead of abort. |
| `15dd330d5` | `#33693` | `models: workaround for misplaced layernorm_rms_eps metadata` | Better loader compatibility. |
| `7a7142b20` | `#33676` | `server: remove legacy mmproj_model loading event` | No dependency in AutoTuner. |
| `8b8de44c2` | `#33555` | `server, chat: mark media using jinja bitmask` | Automatic. |

---

## 2. `b12994` (`PR #33683`) — Vulkan Flash Attention Flip Shader on RDNA3/4

Checked directly against `ggml/src/ggml-vulkan/ggml-vulkan.cpp:1392-1416` and `flash_attn_cm1_flip.comp:227-235`:

- **Activation:** fully automatic whenever `-fa on`, `n_rows >= 64` (`ubatch >= 64`), `hsk/hsv % 16 == 0 && <= 256`, and effective `k_type == v_type` in `{F16, BF16}` (quantized KV dequantizes to F16 on prefill).
- **Windows AMD proprietary driver guard (`ggml-vulkan.cpp:1397`):**
  ```cpp
  device->driver_id != vk::DriverId::eAmdProprietary // AMD proprietary driver crashes compiling the flip shader
  ```
- `vulkaninfo --summary` on this machine reports `DRIVER_ID_AMD_PROPRIETARY` (`26.10.44 (LLPC)`) for both RX 9070 XT and AI PRO R9700.
- **Conclusion:** Automatic on **Linux Mesa RADV** with zero extra flags. Intentionally disabled by upstream on **Windows AMD Adrenalin** to avoid LLPC shader-compiler crashes; AutoTuner **must not** automatically inject `GGML_VK_FORCE_FA_FLIP`.

---

## 3. Inkling-2-Mini & DSpark (`common/speculative.cpp:1415-1435`)

- Both local DSpark files (`dspark-Inkling-2-Mini-Q8_0.gguf`, `503,889,952 B`; `dspark-Inkling-2-Mini-BF16.gguf`, `749,372,160 B`) are valid 58-tensor mainline GGUFs lacking a trained confidence head (`dflash.has_confidence_head = false`, `dflash.block_size = 8`, `dflash.sample_from_anchor = false`, `dflash.has_markov_context = true`).
- Upstream throws `DSpark draft has no confidence head: please set --spec-draft-p-min 0` whenever `--spec-draft-p-min > 0` (`llama-server` catches it and silently boots without speculative decoding).
- **Fixes applied:**
  - `tuner.dspark_lacks_confidence_head()` + `tuner.resolve_draft_p_min()` enforce `0.0` automatically.
  - `settings/inkling-2.yaml` sets `draft_max: 3` and `draft_p_min: 0.0` (Unsloth recommendation: `2–3`).
  - `tuner.resolve_draft_n_max()` caps DSpark by `block_size` (`sample_from_anchor=true`) or `block_size - 1` (`false`), and defaults to `3` on anchorless Markov heads when a profile has the generic fallback `16`.
  - Single-GPU DSpark launches omit `--spec-draft-device` (`-devd`); multi-GPU splits keep `--spec-draft-device` pinned to the output GPU (`-609 MiB` compute overhead vs unpinned, preserves Lean 4 Theorem 6).
  - Fixed false-positive DSpark detection on `dspark-gemma-4-12B-it-Q8_0.gguf` (no `markov_w1.weight`, actually `draft-dflash`) in both `scanner.py` and `qt_launcher.py`.

---

## 4. Live KV-Cache, Recurrent State & GPU-Split Verification (`b13007`)

### 4.1 `Inkling-2-Mini-GSQ-RCO-IQ3_S` (`inkling2_loop`, `c=65536`, `-np 4`)

`inkling2_loop` expands `24` physical blocks (core `[6, 18)` × 3 passes) into **48 cache slots** (`8` full-attention, `40` SWA `sw=1024`, `48` `shortconv` with `6656` channels = `2 * 8 * 128 + 2 * 2304`). Previously AutoTuner counted `4` full-attention layers (**0.5× actual!**).

| KV Quant (`K/V`) | Live `b13007` Full-Attn KV (MiB) | AutoTuner v5.7.2 Estimate (MiB) | Delta |
|---|---:|---:|---:|
| `f16 / f16` | `2048.00` | `2048.00` | `0.0%` |
| `bf16 / bf16` | `2048.00` | `2048.00` | `0.0%` |
| `q8_0 / q8_0` | `1088.00` | `1126.40` | `+3.5%` |
| `q5_0 / q5_0` | `704.00` | `819.20` | `+16.4%` |
| `q5_1 / q5_1` | `768.00` | `819.20` | `+6.7%` |
| `q4_0 / q4_0` | `576.00` | `655.36` | `+13.8%` |
| `q4_1 / q4_1` | `640.00` | `655.36` | `+2.4%` |
| `iq4_nl / iq4_nl` | `576.00` | `655.36` | `+13.8%` |
| `q8_0 / q4_0` | `832.00` | `890.88` | `+7.1%` |
| `f16 / q4_0` | `1312.00` | `1351.68` | `+3.0%` |

- **SWA (40 layers, `-np 4, ub=512`, `4608` cells):** live `720.00 MiB` F16 / `382.50 MiB` Q8_0 / `202.50 MiB` Q4_0 — `swa_kv_cache_gb_from_metadata()` returns exact `720.00 MiB` F16!
- **`shortconv` (48 layers, `6656` ch, `l_cache=4`):** live `14.62 MiB` (`-np 4, rs_seq=0`) and `58.50 MiB` (`-np 4, rs_seq=3`) — `recurrent_state_gb_from_metadata()` matches to `< 0.01 MiB`!
- **2-GPU split (`Vulkan0` 16 GB + `Vulkan1` 32 GB):** old `ts=8,16` dumped 67% of physical weights onto `Vulkan0` (`16.4 tok/s`, `+9.1 GiB` compute); 48-slot-aware `ts=8,40` puts 31% of weights on `Vulkan0` (**`40.6 tok/s`, +2.47×**).

### 4.2 `Qwen4-35B-A3B-UD-Q6_K_XL` (`qwen4exp`) — Root Cause of HIP High-Context Crashes

All three crashes in `autotuner-app.log` (`exit 3221225477` = `0xC0000005` at `-c 1018268 -ub 64 -ctk q4_0 -ctv q4_0 --tensor-split 25.000,16.000`) traced to three compounding gaps when `ROCm1` (16 GB) is the trailing device:

1. **Embedded MTP layer 40 KV + QSA indexer stays `F16`** (`common/speculative.cpp:3189-3190`): `160 MiB / 64k` = **`2.50 GiB` at 1M** (`+1.70 GiB` above `q4_0` assumption).
2. **HIP quantized-KV QSA compute scratch is ~2.8× larger AND per-GPU:** `1.10 GiB/GPU` at `524k` (`~35.2 B/(ctx×ub)` → budgeted `40 B/(ctx×ub)/GPU`) + `0.35 GiB` MTP compute on the last GPU (`~11.2` → budgeted `14 B/(ctx×ub)`). Vulkan measured `0.43 GiB/GPU` at `524k` (`~13.9` → `16 B`).
3. **Old split charged compute only to `primary_gpu` (`ROCm0`)** and smeared MTP KV uniformly across 41 layers, leaving `ROCm1` (16 GB) with only `1.00 GiB` free already at `524k` (vs `11.19 GiB` free on `ROCm0`) and overflowing by `>3 GiB` at `1,018k`.

Also fixed exact `qwen4exp` QSA indexer formula (`compress_ratios > 1` → `indexer_kpool_row = 2`, K-only `320 MiB f16 / 170 MiB q8_0 / 90 MiB q4_0` per 64k for 10 trunk layers, `V_idx = 0.00 MiB`).

### 4.3 Other KV & Device-Order Fixes

- **`SenseNova-Loop-9B` (`sensenova_loop`):** pre-unrolled `block_count = 57` (`15` full-attention layers incl. 1 MTP) — verified NOT double-expanded.
- **All-SWA drafters (`dflash2-Qwen4-35B-A3B`, `dflash-Qwen3.8-Flash-Next`, `dflash-Qwen3.8-27B`):** `sliding_window_pattern = [True]*5` now returns `0.0` context-scaling KV (eliminating ~5 GiB fake F16 draft KV budgets).
- **Interleaved MLA (`bailingmoe3` / `Ling-3.0-flash`, `raon1`):** `vl = 0` (`1.89×` fix).
- **Windows ROCm 7.2 reordering:** `HIP_VISIBLE_DEVICES=1,0` and `ROCR_VISIBLE_DEVICES=1,0` do **not** reorder on Windows (verified via `--list-devices`); AutoTuner now emits `--device ROCm1,ROCm0` with ascending `HIP_VISIBLE_DEVICES=0,1` and original backend name `ROCm0` for `--spec-draft-device`/`--mmproj-device`.
- **`TENSOR_READ_LAZY` (`per_layer_token_embd.weight`):** verified all 4 `b13007` architectures (`qwen4exp`, `gemma4`, `deepseek41`, `hy_v4_flash`) trigger full multi-shard scans and `--lazy-mode on`.

---

## 5. Blocker Re-Verification on `b13007`

| Blocker | Upstream Ref | Status on `b13007` |
|---|---|---|
| `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS` standalone & `+ dflash` | `qwen4exp` (`b10737+`) | **Works cleanly** (`11.3 tok/s` w/ `-ncmoe 16`, lazy `26.82 GiB` PLE prefetch, `dflash` `draft_n=26 acc=6`). |
| `mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf` / legacy preview `draft-mtp` | `ggml-backend.cpp:346` | **Still aborts** (`GGML_ASSERT(buffer)`, exit `3221226505`). Bumped `_QWEN4EXP_MTP_HEAD_VERIFIED_BUILD = 13007`. |
| Multi-stream DFlash (`dflash.target_hidden_size`) | `src/models/dflash.cpp` | **Still open**. Bumped `_DFLASH_TARGET_HIDDEN_SIZE_VERIFIED_BUILD = 13007`. |
| Vulkan FP8 KV (`F8_E4M3` in `SET_ROWS`) | Issue `#32315` | **Still open**. |
| `SenseNova-Loop` (`sensenova_loop`) | PR `#32588` | **Still open**. |
| `Raon-1 Nano` | PR `#32200` | **Still open**. |
| `OVHaiLLM Olala` (`attention.tpa_rank`) | PR `#33432` | **Still open**. |
| `ROCmFPX` quant formats | PR `#24185` | **Still open**. |
| `PrismML PQ2_0 / PTQ1_0` (`GGML_TYPE_COUNT = 44`) | Issue `#29058` | **Still open**. |
| `DiffusionGemma` | PR `#24427` | **Still open**. |
| MoE SSD host cache (`--moe-cache-host-mib`) | PR `#33248` | **Still open**. |
| `Q2_0M` / `Q2_1` KV cache | PR `#33243` | **Still open**. |
