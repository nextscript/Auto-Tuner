# llama.cpp b12900 (1.1.0-dev) audit — AutoTuner v5.6.9

Checked 2026-12-01 against upstream **b12900** (`1.1.0-dev`, commit `441d04598`)
and the local Windows x64 Vulkan and HIP builds (zero diff in `common/arg.cpp`
and `src/llama-arch.{h,cpp}` between `b12900` and local `b12902` trees). The
[b12811…b12900 comparison](https://github.com/ggml-org/llama.cpp/compare/b12811...b12900)
contains **89 commits**. See the [binary/CLI manifest](llama-b12900-server-flags.json).

## Build recipe fix (`building llama.cpp/`)

Upstream llama.cpp's `.github/workflows/release.yml` creates and pushes raw
`bNNNN` git tags at the start of `check-release` before matrix builds complete
(tags remain even when a run fails, is skipped, or is still running — e.g.
`b12901`/`b12902` and earlier `b12866` have no published GitHub Release).

- **`windows_llama_build_common.ps1` (`Get-LatestLlamaPrereleaseTag`):** now
  queries published GitHub Releases (`repos/ggml-org/llama.cpp/releases`,
  `draft == false`) first — with `GH_TOKEN`/`GITHUB_TOKEN` auth support and
  `gh api` fallback — and only falls back to raw `git ls-remote` with a warning
  when GitHub API lookups fail. `-Tag latest` now resolves to the newest
  published `bNNNN` release (`b12900`) instead of unpublished tags (`b12902`).
- **`Get-LatestStableSemanticTag`:** now queries `/releases/latest` first so
  stable `vX.Y.Z` resolution stays accurate even after >100 `bNNNN`
  pre-releases accumulate.
- **`Invoke-LlamaPrereleaseBuild -Tag master` & `setup_llamacpp_cuda.ps1`:**
  `setup_llamacpp_cuda.ps1` now defaults to `-Tag latest` (published `bNNNN`
  release) and supports `-Tag master` / `-Tag bNNNN`; `-Tag master` only drops
  the `_dev_<sha>` suffix when the commit's tag is actually published on GitHub.
  Dropped deprecated `-DLLAMA_CURL=OFF` from mainline `setup_llamacpp_cuda.ps1`.

## CLI & feature completeness audit

Both Vulkan and HIP binaries expose **430 option names / 344 long options**
(0 added / 0 removed vs. `b12811`; identical `--help` digest).

- **Complete `b12900` value-flag & alias tables (`tuner.py`):** registered all
  158 remaining value-taking `llama-server` flags in `_ARG_FLAGS_WITH_VALUES`,
  added two-value flag support (`_ARG_FLAGS_WITH_TWO_VALUES = {"--control-vector-layer-range"}`),
  added repeatable flags (`-l`/`--logit-bias`, `--dry-sequence-breaker`,
  `-r`/`--reverse-prompt`), and added `_MERGE_ALIAS_GROUPS` so command-line
  merging never drops duplicate values across distinct flags and legacy-binary
  pruning never leaves stray values behind.
- **Expert Panel first-class controls & live Flag Browser (`qt_launcher.py`):**
  - Added first-class controls for Llama Chat agent mode (`--ui-agent` /
    `--agent`), Unified KV cache (`--kv-unified` / `--no-kv-unified`),
    `--backend-sampling`, `--swa-full`, `--no-warmup`, `--connect`,
    `--sleep-idle-seconds`, `--spec-draft-sampling`, `--spec-draft-n-ubatch`,
    `--reasoning-format` (`none` / `deepseek` / `deepseek-legacy`), and the
    canonical `xhigh` / `max` reasoning effort levels (plus `--reasoning-effort`
    parsing).
  - Added a searchable **Browse flags…** dialog (`LlamaFlagsBrowserDialog`)
    backed by `tuner.probe_server_help_options()` so every option advertised by
    the active `llama-server --help` can be searched, inspected, and inserted
    into Extra CLI flags directly in the GUI.
  - Replaced naive `extras.split()` with quote-preserving Windows-safe flag
    tokenization (`_split_extra_cli_flags`).
  - Extended diagnostics redaction (`diagnostics.py`) to redact short `-hft`
    alongside `--hf-token`, `--api-key`, and `--connect-code`.

## New architectures, model profiles & build floors

| Architecture / Feature | Build | PR | Action |
|---|---|---|---|
| `minicpm5_moe` (OpenBMB MiniCPM5 MoE) | b12847 | #32644 | Added `settings/minicpm5-moe.yaml`, `_ARCH_MIN_BUILD`, `_KNOWN_MOE_ARCHS` |
| `apertus` v1.5 (`apertus.vocab_size_out`, 8B/70B, tool parser) | b12898 | #32880 | Added `settings/apertus.yaml`, `apertus.vocab_size_out` floor in `_metadata_build_floor_reason` |
| `lfm3` + `prism.hadamard.*` folded weights | b12884 | #33387 | Added `b12884+` guard in `_prism_hadamard_block_reason` for `lfm3` |
| `mellum` 2.1 MTP (`mellum.nextn_predict_layers` / `mtp-Mellum2.1-*`) | b11695 | #30612 | Updated `settings/mellum.yaml` (`arch_fallback`, `--jinja`, MTP notes), added `b11695+` MTP floor |

## Rechecked gates on b12900

- **Vulkan FP8 KV (`f8_e4m3`):** PR #29791 (`b12882`) added Vulkan FP8/scaled
  weight matmul kernels, but `GGML_OP_SET_ROWS` in `ggml-vulkan.cpp` still does
  not include `GGML_TYPE_F8_E4M3`. Auto stays on `q8_0`.
- **Multi-stream DFlash (`dflash.target_hidden_size != embedding_length`,
  Raon-1 Mini):** `src/models/dflash.cpp` in `b12900` still ignores
  `dflash.target_hidden_size`; guard kept (`_DFLASH_TARGET_HIDDEN_SIZE_VERIFIED_BUILD = 12900`).
- **SenseNova-Loop 9B (v1 & v2 `hyper_connection.*`) & Raon-1 Nano:** neither
  `sensenova_loop` (PR #32588) nor `raon1nano` (PR #32200) is in `b12900`
  `src/llama-arch.cpp`; runtime-marker gates remain active.
- **Agnes ROCmFP4 & Ternary-Bonsai 2 `PTQ1_0`/`PQ2_0`:** `ggml_type` enum
  unchanged in `b12900`; fork gates remain active.
