# llama.cpp v1.1.1 / b12977 audit — AutoTuner v5.7.1

Checked 2026-12-04 against upstream **v1.1.1** (identical commit to prerelease
**b12977**, commit `1579b0254`, `ggml` v1.2.0) and four freshly compiled
Windows x64 builds across both Vulkan (MSVC `19.52.37029.0`) and HIP (Clang
`21.0.0`, ROCm 7.2, `gfx1201`). The
[b12942…v1.1.1 comparison](https://github.com/ggml-org/llama.cpp/compare/b12942...v1.1.1)
contains **35 commits**. See the [binary/CLI manifest](llama-b12977-server-flags.json).

## Fresh Windows builds (`building llama.cpp/`)

Both mainline stable (`v1.1.1`) and prerelease (`b12977`) pairs resolve to the
exact same upstream commit (`1579b02545274244eb159d204218d8dfab37baf0`) and were
built cleanly from scratch:

- **Stable Vulkan (`1.1.1`):** `L:\LAB\ai-local\1.1.1_vulkan_llama.cpp\build\bin\Release\llama-server.exe`
  (`version: 1.1.1 (build 12977, commit 1579b0254)`, MSVC `19.52.37029.0`)
- **Stable HIP (`1.1.1`, ROCm 7.2, `gfx1201`):** `L:\LAB\ai-local\1.1.1_hip_llama.cpp\build\bin\llama-server.exe`
  (`version: 1.1.1 (build 12977, commit 1579b0254)`, Clang `21.0.0`; multi-GPU
  `ROCm0: AI PRO R9700 + ROCm1: RX 9070 XT` semantic check `HIP MULTI GPU OK`)
- **Prerelease Vulkan (`b12977`):** `L:\LAB\ai-local\b12977_vulkan_llama.cpp\build\bin\Release\llama-server.exe`
  (`version: 1.1.1-dev (build 12977, commit 1579b0254)`, MSVC `19.52.37029.0`)
- **Prerelease HIP (`b12977`, ROCm 7.2, `gfx1201`):** `L:\LAB\ai-local\b12977_hip_llama.cpp\build\bin\llama-server.exe`
  (`version: 1.1.1-dev (build 12977, commit 1579b0254)`, Clang `21.0.0`; multi-GPU
  semantic check `HIP MULTI GPU OK`)

## CLI flags & upstream feature audit

All four compiled `v1.1.1` / `b12977` binaries produce **byte-identical**
`--help` output to `b12942`: **430 option names / 344 long options** (0 added /
0 removed, LF-normalized SHA-256
`d56492216fc0c9d191325276436941a8e2e19345f655f37698f7b8a1c74498bf`). Every
profile `extra_args` flag (across all 129 YAML profiles) is validated against
`llama-b12977-server-flags.json`.

Notable upstream changes in `b12942…v1.1.1`:

- **b12969 (`#33626`, `74e7f446`) — `model: qwen4`:** official Alibaba Qwen4
  support (`Qwen4MoeForCausalLM`, `Qwen4MoeForConditionalGeneration`,
  `Qwen4ForCausalLM`, `Qwen4ForConditionalGeneration`) on the shared `qwen4exp`
  loader:
  - tiktoken-encoded pre-tokenizer `tokenizer.ggml.pre = "qwen4"`
    (`LLAMA_VOCAB_PRE_TYPE_QWEN35`, `ignore_merges = true`, `clean_spaces = false`);
  - compact reasoning format `<think>...</think>` (no inner/outer newlines) and
    `<|im_start|>tool\n` tool-role delimiter in `common/parsers/qwen3-coder.cpp`;
  - `reasoning_effort = "off"` accepted alongside `"none"` in
    `tools/server/server-common.cpp` (`models/templates/Qwen4-35B-A3B.jinja`
    accepts `xhigh`, `high` [default], `low`, `off`, with `preserve_thinking = true`);
  - `LLM_TYPE_35B_A3B` size mapping for 40-layer checkpoints and dense FFN
    support (`n_expert == 0`) in `src/models/qwen4exp.cpp`;
  - vision tower reuses unmodified `Qwen3VLVisionModel` (`qwen3vl_merger`).
- **b12946 (`#33172`, `c17655bc`):** Vulkan Flash Attention `kv_rows` support
  (including RDNA4 prefill fix). Confirmed live on `qwen4exp`: Vulkan now runs
  Flash Attention over K/V rows natively on GPU, whereas HIP still logs
  `Flash Attention over K/V rows not supported, set to disabled`.
- **b12951 (`#33495`, `445d5f04`):** DeepSeek-V4.1 indexer candidate mask memory
  reduction.
- **b12958 (`#33598`, `05b9db83`):** `mcp_server` name exposed in `GET /tools`.
- **b12959 (`#25584`, `a8955954`):** `ggml-backend.cpp` view init fix after
  `buft max_size` split (note: does *not* resolve `qwen4exp` `draft-mtp`
  `GGML_ASSERT(buffer)` at `ggml-backend.cpp:346`).
- **b12960 (`#31022`, `ae81d7f0`):** Vulkan K-quant dequant hoisting in
  `mul_mat_vecq`.
- **b12961 (`#32916`, `d39c260e`):** Vulkan `SSM_SCAN` optimizations and
  coopmat2 support (directly benefits hybrid Gated DeltaNet models like Qwen4).
- **b12962 (`#33557`, `4c0ad42e`):** Laguna / AFMoe `inp_out_ids` crop moved
  before `attn_o_proj` in the last layer.
- **b12963 (`#33602`, `debcc4d9`):** CORS multi-origin list echoes only the
  requesting origin (`Vary: Origin`).
- **b12971 (`#33611`, `b9fcf77a`):** RPC stale `alloc_size` cache fix.
- **b12972 (`#33221`, `8c9895f1`):** Vulkan subgroup shader for `pool1d`.
- **b12975–b12977 (`#33672`, `1579b025`):** `ggml` bumped to `v1.2.0`;
  `llama.cpp` released as stable `v1.1.1`.

*(7 post-`v1.1.1` commits exist on `master` at audit time — none add new models
or CLI flags; `d293b7da` turns `n_batch`/`n_ubatch` overflow into a clean error
and `8b42ea7e` adds control vectors for `hy_v4`/`hy_v4_flash`.)*

## New profile, runtime rules & scanner improvements

- **`settings/qwen4.yaml` (NEW):** Official profile for Alibaba Qwen4
  (`Qwen4-35B-A3B` verified against `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q6_K_XL`
  metadata: `qwen4exp.block_count=41` [40 trunk + 1 embedded MTP],
  `context_length=1048576`, `expert_count=256`, `expert_used_count=8`,
  `tokenizer.ggml.pre="qwen4"`, 20.27 GiB `Q8_0` `per_layer_token_embd.weight`
  in shard 2). Sets `min_llama_build: 12969`, `max_context: 1048576`,
  `recommended_kv_quant: q8_0`, `performance_target: safe`, official thinking
  sampling (`temperature: 1.0`, `top_p: 0.95`, `top_k: 20`, `presence_penalty: 0.0`),
  `--jinja`, `--reasoning-preserve`, `ngram_method: ngram-map-k4v`.
- **`settings/qwen3_8_flash_next.yaml`:** Keeps `arch_fallback: [qwen4exp]` for
  opaque preview GGUFs, moves `qwen4moe` to `qwen4.yaml`, and adds
  `qwen4_exp`/`qwen4exp` so preview filenames never get hijacked by `qwen4`.
- **`tuner.py`:**
  - `_TOKENIZER_PRE_MIN_BUILD["qwen4"] = (12969, "PR #33626")` protects even
    renamed/opaque Qwen4 GGUFs against older `llama.cpp` binaries.
  - `_is_dense_qwen4exp()` prevents future dense Qwen4 models (`n_expert == 0`
    or omitted expert keys with `feed_forward_length > 0`) from being
    misclassified as MoE via `_KNOWN_MOE_ARCHS`, while enforcing `b12969+`.
  - Narrowed `qwen4exp_mtp_draft_unusable()` so official Qwen4 GGUFs
    (`tokenizer.ggml.pre == "qwen4"`) enable embedded `--spec-type draft-mtp`
    with `draft_max = 2` (measured optimal vs. 3/4/5) and `ngram-map-k4v`
    coexistence.
- **`scanner.py` & `qt_launcher.py`:** Generic precision-only Hugging Face /
  Unsloth projectors (`mmproj-F32.gguf`, `mmproj-BF16.gguf`, `mmproj-F16.gguf`)
  now normalize to `""` and auto-pair via GGUF `general.name` metadata (with
  size-label conflict rejection and lower priority than explicit filename
  matches).

## Old blockers re-checked on v1.1.1 / b12977

- **PARTIALLY LIFTED — `qwen4exp` embedded `draft-mtp` (official Qwen4):**
  Live-tested on fresh `v1.1.1` Vulkan and HIP with
  `Qwen4-35B-A3B-UD-Q6_K_XL` (`tokenizer.ggml.pre = "qwen4"`, embedded block 40
  MTP): **12/12 text configs passed** (`1.02M` ctx `safe`, `475k–481k`
  `throughput`, `-ncmoe 10` partial CPU offload, `-np 2` multi-slot, `n_max`
  sweep `2..5` with `n_max = 2` fastest at `87.6 tok/s` at 32k / `93.2 tok/s`
  at 16k `q8_0`, `88–96.8%` draft acceptance, `mean len` up to `2.72`, `0/0`
  graph reallocs). Vulkan `v1.1.1` also passed all `draft-mtp,ngram-map-k4v` +
  vision + tool-calling runs with zero errors (`74.6 tok/s` at `1.02M` ctx).
  Windows ROCm 7.2 HIP passed text-only `draft-mtp` (`65.8–68.5 tok/s`) and
  vision *without* MTP cleanly, but showed intermittent driver resets
  (`ROCm error: unspecified launch failure`) when switching from text to vision
  in the same slot with embedded `draft-mtp` enabled (1/4 passed, 3/4 reset).
  Vulkan `v1.1.1+` is therefore recommended on AMD RDNA4 for multimodal + MTP.
- **Kept — Qwen3.8-Flash-Next (`qwen4exp`, `pre != "qwen4"`) & standalone `mtp-*.gguf` sidecar:**
  live-retested on fresh `v1.1.1` / `b12977` Vulkan and HIP with
  `Qwen3.8-Flash-Next-UD-Q2_K_XL` + `mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf` at both
  `-np 4` and `-np 1`; both backends still abort at draft context init with
  `ggml-backend.cpp:346: GGML_ASSERT(buffer) failed` (exit `3221226505`).
  Bumped `_QWEN4EXP_MTP_HEAD_VERIFIED_BUILD = 12977`.
- **Kept — Multi-stream DFlash (`dflash.target_hidden_size`, Raon-1 Mini):**
  `src/models/dflash.cpp` at `v1.1.1` still has zero references to
  `target_hidden_size`. Bumped `_DFLASH_TARGET_HIDDEN_SIZE_VERIFIED_BUILD = 12977`.
- **Kept — Vulkan FP8 KV (`f8_e4m3`, issue #32315):** issue remains open;
  `ggml-vulkan.cpp` at `v1.1.1` still lacks a `pipeline_set_rows` pipeline for
  `GGML_TYPE_F8_E4M3`.
- **Kept — SenseNova-Loop (`sensenova_loop`, PR #32588), Raon-1 Nano
  (`raon1nano`, PR #32200), OVHaiLLM Olala (`olala`, PR #33432):** all three PRs
  remain open; none of their capability markers (`sensenova_loop`, `raon1nano`,
  `attention.tpa_rank`) exist in the compiled `v1.1.1` / `b12977` binaries.
- **Kept — ROCmFPX (`PR #24185`) & PrismML `PQ2_0`/`PTQ1_0` (`issue #29058`):**
  both remain open; `ggml_type` enum remains `0..43` (`GGML_TYPE_COUNT = 44`).
- **Kept — DiffusionGemma (`PR #24427`), MoE SSD host cache (`PR #33248`),
  `Q2_0M`/`Q2_1` KV cache (`PR #33243`):** all three remain open upstream
  (auto-gated cleanly by runtime capabilities / fork recipes).

## Pinned fork upstream note (informational)

Pinned fork recipes in `building llama.cpp/` were kept at their verified commits
(`d_b9781`, `ocr_b17400`, `2b_b10743`, `fpx_b11544`, `tq_b10298`). Note that
three external fork repos have moved upstream since pinning (not bumped here
without independent fork regression testing):
- `ROCmFPX/ROCmFPX`: `120141f1` (2026-10-17; merged PR #58 RDNA4 MMQ fallback)
- `PrismML-Eng/llama.cpp` (`prism`): `9470eb93` (2026-12-02)
- `TheTom/llama-cpp-turboquant`: `f7c3638e` (2026-11-23; adds `tq3_4s`)
