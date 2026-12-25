from __future__ import annotations

import math
import re
import platform
import os
import shutil
import subprocess
import inspect
from functools import lru_cache, wraps
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from hardware import SystemInfo, GPUInfo, StorageInfo, detect_model_storage
from scanner import ModelEntry
from settings_loader import ModelProfile
from performance_target import (
    PerformanceTarget,
    PERFORMANCE_TARGETS,
    resolve_performance_target,
    DEFAULT_TARGET_NAME,
)

ctypes: Any = None
try:
    import ctypes as _ctypes

    ctypes = _ctypes
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Tunables. Kept at module scope so tests / callers can override them.
#
# These are now thin compat shims — the real values come from the active
# PerformanceTarget. Keeping the module constants means external callers
# (tests, scripts) that monkey-patched them in the past keep working, and
# reading the constants still gives the "balanced" defaults.

DEFAULT_VRAM_SAFETY_GB = PERFORMANCE_TARGETS[DEFAULT_TARGET_NAME].dense_vram_safety_gb
DEFAULT_RAM_SAFETY_GB = PERFORMANCE_TARGETS[DEFAULT_TARGET_NAME].ram_safety_gb

# MoE-specific knobs. Read from the "balanced" preset for back-compat.
MOE_VRAM_SAFETY_GB = PERFORMANCE_TARGETS[DEFAULT_TARGET_NAME].moe_vram_safety_gb
MOE_PLACEMENT_CTX_TARGET = PERFORMANCE_TARGETS[
    DEFAULT_TARGET_NAME
].moe_placement_ctx_target
MOE_KV_RESERVE_FRAC = 0.06
# When MoE experts move to the GPU to avoid host-RAM overcommit, keep at
# least this much device KV so the plan does not collapse to the 2k floor.
MOE_MIN_WORKING_CTX = 8192

# Q8_0 is the quality/memory default for long context and tool calling.
# Plan placement for Q8, never upgrade Auto to F16/BF16 just to fill memory.
# Q4 is a capacity fallback only; symmetric pairs also work with default CUDA
# FA builds (Q5/mixed pairs can require GGML_CUDA_FA_ALL_QUANTS).
# Manual pins and runner-specific compatibility exceptions remain authoritative.
DEFAULT_KV_CACHE_TYPE = "q8_0"
KV_CAPACITY_FALLBACK_TYPE = "q4_0"
Q2_KV_CANONICAL_TYPE = "q2_1"
Q2_KV_ALIAS_TYPES: frozenset[str] = frozenset({"q2_1", "q2_0m"})
# Upstream llama_moe_cache (PR #33248) falls back to mmap when ubatch > 32.
MOE_CACHE_MAX_UBATCH_TOKENS = 32

# Default host-RAM prompt-cache size in MiB (``--cache-ram``). A bounded,
# computed default replaces the previous unlimited/uncomputed value so the
# cache no longer silently consumes all available RAM. -1 keeps the legacy
# "unlimited" semantics (planned conservatively as a 2 GiB reservation).
PROMPT_CACHE_RAM_MIB_DEFAULT = 2048
# Conservative reservation used when the legacy -1 (unlimited) cache is
# requested, so the RAM budget never under-provisions against an unbounded
# host-RAM cache.
PROMPT_CACHE_UNLIMITED_RESERVE_GB = 2.0
# Minimum chunk (tokens) llama-server may salvage from a cached prompt by KV
# shifting (``--cache-reuse N``). Upstream defaults to 0 (exact-prefix reuse
# only). Coding agents and chat UIs constantly edit the middle of an otherwise
# identical prompt (tool results, file snapshots, a trimmed history), which
# invalidates the plain prefix cache and re-processes tens of thousands of
# tokens. With shifting enabled, every unchanged chunk of at least this many
# tokens is re-used after a RoPE position shift, so only the edited span is
# recomputed. 256 is the value from the llama.cpp server documentation; the
# server itself disables the feature for memory types that cannot shift (SWA,
# recurrent and MLA layouts), so emitting it is safe for every architecture.
PROMPT_CACHE_REUSE_MIN_CHUNK = 256
# Extra VRAM the DiffusionGemma diffusion-server (PR #24427) reserves for its
# diffusion-runtime buffers beyond weights + KV. The PR server parses common
# args but ignores cache_type_k/v and n_cpu_moe overrides, so this overhead
# plus a forced-F16 KV estimate hardens the config against Vulkan OOM.
DIFFUSION_GEMMA_RUNTIME_VRAM_OVERHEAD_GB = 1.5

# Compute-buffer headroom a model needs ON TOP of its weights before the
# AutoTuner will commit to a FULL GPU offload (ngl 999). llama.cpp allocates
# a flash-attention / compute workspace on top of the weights (~0.3–0.8 GB
# for a dense model). Without this reserve a model that fits the WEIGHTS but
# not weights+compute was marked full_off=True, and the GUI pre-launch check
# then refused it on low-VRAM cards (8 GB box: a 7 GB model + 1 GB margin >
# 7.4 GB free → "Not enough free VRAM" for a model that genuinely fits).
# Reserving this headroom makes such models fall through to PARTIAL offload,
# where the overflow layers spill to CPU and the server runs fine.
FULL_OFF_HEADROOM_GB = 0.5

# Qwen3.8-Flash-Next (qwen4exp) uses a context×ubatch QSA graph that is much
# larger than an ordinary FlashAttention workspace. Exact b10666 Windows/
# Vulkan measurements at 90,112 context are linear across ubatch 256/1024:
# ~64 B of device buffers and ~204 B of host buffers per ctx×ubatch element.
# Round upward for allocator drift. ubatch 256 retained 98.7% of decode speed
# and ~89.6% of prompt speed versus 1024; Safe/Balanced step down to 64/128
# before sacrificing requested context because the scaling is linear.
_QWEN4EXP_UBATCH = 256
_QWEN4EXP_GPU_COMPUTE_BYTES = 72
_QWEN4EXP_HOST_COMPUTE_BYTES = 215
_QWEN4EXP_FIXED_HOST_RUNTIME_GB = 5.5
# Calibrated on llama.cpp b13044 (valid from v1.1.1 / b12977+):
# Live dual-RDNA4 logs show Host compute is 0.8–3.0 B/(ctx*ub) (54 MiB at
# 131k×512, 178 MiB at 962k×64, 17–45 MiB at 32k×256) instead of b10666's
# 215 B/(ctx*ub), and Vulkan GPU compute grows sub-linearly past ubatch=128
# (344–520 MiB/GPU at 131k×512 = 5.4–8.1 B/(ctx*ub)/GPU).
_QWEN4EXP_CALIBRATED_MIN_BUILD = 12977
_QWEN4EXP_B12977_HOST_COMPUTE_BYTES = 8
_QWEN4EXP_B12977_FIXED_HOST_RUNTIME_GB = 2.0
# Auto-mode context sweet spot for qwen4exp on b12977+: live measurements on
# Qwen4-35B-A3B show a 2.3× prefill cliff between 131k (1,351 tok/s) and 262k
# (577 tok/s), plus single-GPU vs dual-GPU PCIe overhead. Explicit user_ctx
# pins still span the full native window (up to 1M tokens) across all GPUs.
_QWEN4EXP_AUTO_FAST_MAX_CTX = 131072
_QWEN4EXP_SINGLE_GPU_MIN_CTX = 65536
_PLE_RESIDENT_RAM_CUSHION_GB = 2.0
# Extra host RAM cushion required when the user manually raises context into
# tight VRAM/RAM territory, so PLE/n-gram tables switch to lazy-load before
# WDDM shared GPU memory or CPU-spilled layers trigger paging pressure.
_PLE_RESIDENT_TIGHT_VRAM_RAM_CUSHION_GB = 6.0

# ``--lazy-mode on`` (``--tensor-read-lazy`` before b10700) maps the complete
# row table into the process address space, but untouched file-backed pages are
# reclaimable and do not consume
# committed/physical RAM merely because MapViewOfFile/mmap spans them. Budget
# the measured active-row working set (upstream observed about 4.4%) rather
# than the full virtual mapping. Keep the full mapping visible separately so
# users can still see the paging/I/O pressure it may create.
_READ_LAZY_RESIDENT_FRACTION = 0.05
_READ_LAZY_RESIDENT_MIN_GB = 0.5


def _qwen4exp_ubatch_for_target(target_name: str) -> int:
    """Bound QSA graph memory by tier before sacrificing requested context."""
    name = str(target_name or "").strip().lower()
    if name in {"safe", "low_vram"}:
        return 64
    if name == "balanced":
        return 128
    return _QWEN4EXP_UBATCH


def qwen4exp_compute_buffers_gb(
    ctx: int, ubatch: int = _QWEN4EXP_UBATCH, n_parallel: int = 1
) -> Tuple[float, float]:
    """Return conservative b10666 qwen4exp ``(VRAM, RAM)`` graph buffers.

    ``ctx`` is llama.cpp's total KV pool (``cparams.n_ctx`` across all slots),
    so buffer sizing depends on ``ctx * ubatch`` directly and does not multiply
    by ``n_parallel`` (retained in the signature for caller compatibility).
    """
    _ = n_parallel
    elements = max(0, int(ctx)) * max(1, int(ubatch))
    return (
        elements * _QWEN4EXP_GPU_COMPUTE_BYTES / (1024.0**3),
        elements * _QWEN4EXP_HOST_COMPUTE_BYTES / (1024.0**3),
    )


# Live b13007 dual-RDNA4 (gfx1201) measurements for Qwen4-35B-A3B (`ub=64`, `-np 1`):
# * HIP quantized K (`q8_0`/`q4_0`/`q8_0+q4_0`): ~35.2 B/(ctx*ub) on *every* GPU
#   (1.10 GiB/GPU at 524k, 2.14 GiB/GPU at 1M) -> round up to 40 B/(ctx*ub)/GPU.
# * HIP F16 K + quantized V (`f16/q4_0`): ~20.1 B/(ctx*ub)/GPU -> 24 B/(ctx*ub)/GPU.
# * Vulkan (all quants) & HIP F16/F16: ~13.9 B/(ctx*ub)/GPU -> 16 B/(ctx*ub)/GPU.
# * Embedded MTP (layer 40) compute workspace on the last GPU: ~11.2 B/(ctx*ub)
#   (0.35 GiB at 524k) -> 14 B/(ctx*ub).
_QWEN4EXP_HIP_QUANT_K_BYTES_PER_GPU = 40
_QWEN4EXP_HIP_QUANT_V_BYTES_PER_GPU = 24
_QWEN4EXP_DEFAULT_BYTES_PER_GPU = 16
_QWEN4EXP_EMBEDDED_MTP_COMPUTE_BYTES = 14
# Live b13030 dual-RDNA4 (gfx1201) measurement (`Qwen4-35B-A3B`, `c=65536`,
# `ub=64`, `-np 1`, `q8_0/q8_0`, `indexer.top_k: 2048 -> 32768`, delta +30,720):
# * Vulkan: 67.87/75.05 MiB -> 67.87/75.05 MiB (+0.00 MiB/GPU delta).
# * HIP   : 148.39/146.64 MiB -> 160.44/158.69 MiB (+12.05 MiB/GPU = 6.43 B/
#   (extra_sel*ub)/GPU) -> round up conservatively to 8 B/(extra_sel*ub)/GPU.
_QWEN4EXP_HIP_INDEXER_EXTRA_BYTES_PER_GPU = 8


def _qwen4exp_host_runtime_gb(
    ctx: int,
    ubatch: int = _QWEN4EXP_UBATCH,
    n_parallel: int = 1,
    *,
    build_number: Optional[int] = None,
) -> Tuple[float, float]:
    """Return ``(fixed_host_gb, dynamic_host_gb)`` for ``qwen4exp``.

    Uses conservative b10666 figures for older or unprobed builds, and the
    b13044-measured ceiling (``8 B/(ctx*ub)`` + ``2.0 GiB`` fixed) from
    ``v1.1.1`` (``b12977``) onward.
    """
    _ = n_parallel
    elements = max(0, int(ctx)) * max(1, int(ubatch))
    if build_number is not None and build_number >= _QWEN4EXP_CALIBRATED_MIN_BUILD:
        return (
            _QWEN4EXP_B12977_FIXED_HOST_RUNTIME_GB,
            elements * _QWEN4EXP_B12977_HOST_COMPUTE_BYTES / (1024.0**3),
        )
    return (
        _QWEN4EXP_FIXED_HOST_RUNTIME_GB,
        elements * _QWEN4EXP_HOST_COMPUTE_BYTES / (1024.0**3),
    )


def _qwen4exp_device_compute_gb(
    ctx: int,
    ubatch: int,
    n_parallel: int,
    *,
    gpu_count: int = 1,
    is_hip: bool = False,
    cache_k: str = "f16",
    cache_v: str = "f16",
    has_embedded_mtp: bool = False,
    indexer_top_k: int = 0,
    indexer_top_k_default: int = 2048,
    build_number: Optional[int] = None,
) -> Tuple[float, float, float]:
    """Return ``(total_gpu_gb, per_gpu_gb, last_gpu_mtp_gb)`` for ``qwen4exp``.

    Preserves the conservative b10666 single-GPU / Vulkan baseline (72 B per
    ``ctx * ubatch * n_parallel``) on older/unprobed builds while using the
    b13044 live-calibrated sub-linear ``ubatch`` scaling from ``b12977+``,
    capturing the larger per-GPU HIP quantized-KV workspace, the embedded MTP
    compute buffer on the final device, and the measured HIP ``n_sel`` scratch
    introduced by raising ``qwen4exp.attention.indexer.top_k`` via
    ``--override-kv`` (+6.43 B/(extra_sel*ub)/GPU live on b13030, rounded to 8).
    """
    _ = n_parallel
    n_ctx = max(0, int(ctx))
    n_ub = max(1, int(ubatch))
    elements = n_ctx * n_ub
    n_dev = max(1, int(gpu_count))
    calibrated = (
        build_number is not None and build_number >= _QWEN4EXP_CALIBRATED_MIN_BUILD
    )
    extra_sel_tokens = 0
    if is_hip and indexer_top_k > 0 and indexer_top_k_default > 0 and n_ctx > 0:
        eff_sel = min(n_ctx, int(indexer_top_k))
        def_sel = min(n_ctx, int(indexer_top_k_default))
        extra_sel_tokens = max(0, eff_sel - def_sel)
    extra_sel_per_gpu_gb = (
        extra_sel_tokens
        * n_ub
        * _QWEN4EXP_HIP_INDEXER_EXTRA_BYTES_PER_GPU
        / (1024.0**3)
    )
    unquant = {"f16", "fp16", "bf16", "f32", "fp32"}
    ck = str(cache_k or "f16").strip().lower()
    cv = str(cache_v or "f16").strip().lower()
    if calibrated:
        if is_hip and ck not in unquant:
            hip_ub_bytes = max(
                _QWEN4EXP_HIP_QUANT_K_BYTES_PER_GPU * min(n_ub, 64), 12.0 * n_ub
            )
            per_gpu_gb = (
                n_ctx * hip_ub_bytes / (1024.0**3) + extra_sel_per_gpu_gb
            )
        elif is_hip and cv not in unquant:
            hip_ub_bytes = max(
                _QWEN4EXP_HIP_QUANT_V_BYTES_PER_GPU * min(n_ub, 64), 10.0 * n_ub
            )
            per_gpu_gb = (
                n_ctx * hip_ub_bytes / (1024.0**3) + extra_sel_per_gpu_gb
            )
        else:
            eff_ub = min(n_ub, 128) + 0.375 * max(0, n_ub - 128)
            per_gpu_gb = (
                n_ctx * eff_ub * _QWEN4EXP_DEFAULT_BYTES_PER_GPU / (1024.0**3)
                + extra_sel_per_gpu_gb
            )
        eff_mtp_ub = min(n_ub, 128) + 0.375 * max(0, n_ub - 128)
        mtp_gb = (
            n_ctx
            * eff_mtp_ub
            * _QWEN4EXP_EMBEDDED_MTP_COMPUTE_BYTES
            / (1024.0**3)
            if has_embedded_mtp
            else 0.0
        )
        if n_dev <= 1:
            total_gb = per_gpu_gb + mtp_gb
            return total_gb, total_gb, 0.0
        return per_gpu_gb * n_dev + mtp_gb, per_gpu_gb, mtp_gb

    base_total_gb = elements * _QWEN4EXP_GPU_COMPUTE_BYTES / (1024.0**3)
    if n_dev <= 1:
        mtp_gb = (
            elements * _QWEN4EXP_EMBEDDED_MTP_COMPUTE_BYTES / (1024.0**3)
            if (is_hip and has_embedded_mtp)
            else 0.0
        )
        total_gb = base_total_gb + mtp_gb + extra_sel_per_gpu_gb
        return total_gb, total_gb, 0.0

    if is_hip and ck not in unquant:
        per_gpu_bytes = _QWEN4EXP_HIP_QUANT_K_BYTES_PER_GPU
    elif is_hip and cv not in unquant:
        per_gpu_bytes = _QWEN4EXP_HIP_QUANT_V_BYTES_PER_GPU
    else:
        per_gpu_bytes = _QWEN4EXP_DEFAULT_BYTES_PER_GPU

    per_gpu_gb = elements * per_gpu_bytes / (1024.0**3) + extra_sel_per_gpu_gb
    mtp_gb = (
        elements * _QWEN4EXP_EMBEDDED_MTP_COMPUTE_BYTES / (1024.0**3)
        if has_embedded_mtp
        else 0.0
    )
    total_gb = max(
        base_total_gb + extra_sel_per_gpu_gb * n_dev,
        per_gpu_gb * n_dev + mtp_gb,
    )
    return total_gb, per_gpu_gb, mtp_gb


# ---------------------------------------------------------------------------
# llama.cpp CLI compatibility helpers

# Flags for which the next argv token is a value. Used only when pruning a
# command for an older llama.cpp binary whose --help output does not advertise
# a flag the current AutoTuner knows about.
_ARG_FLAGS_WITH_VALUES: Set[str] = {
    "-a",
    "-b",
    "-c",
    "-cdisk",  # b13372 disk prompt cache directory (PR #32303)
    "-cram",
    "-ctk",
    "-ctv",
    "-dev",
    "-fa",
    "-m",
    "-md",
    "-mmdev",
    "-lm",
    "-n",
    "-ngl",
    "-np",
    "-p",
    "-rea",
    "-sm",
    "-t",
    "-tb",
    "-ub",
    "--alias",
    "--batch-size",
    "--cache-disk",  # b13372 disk prompt cache directory (PR #32303)
    "--cache-disk-max-size",  # b13372 disk prompt cache max size in MiB (PR #32303)
    "--cache-disk-min-tokens",  # b13372 disk prompt cache min tokens (PR #32303)
    "--cache-ram",
    "--cache-reuse",
    "--cache-type-k",
    "--cache-type-v",
    "--chat-template",
    "--chat-template-file",
    "--connect-code",  # b12187, 40-character code for --connect (PR #28277)
    "--chat-template-kwargs",
    "--ctx-size",
    "--diffusion-algorithm",
    "--diffusion-block-length",
    "--diffusion-eps",
    "--diffusion-steps",
    "--device",
    "--dry-allowed-length",
    "--dry-base",
    "--dry-multiplier",
    "--dry-penalty-last-n",
    "--dry-sequence-breaker",
    "--fit",
    "--flash-attn",
    "--frequency-penalty",
    "--gpu-layers",
    "--host",
    "--image-max-tokens",
    "--image-min-tokens",
    "--load-mode",
    "--main-gpu",
    "--media-path",
    "--mcp-servers-config",
    "--mcp-servers-json",
    "--min-p",
    "--mmproj",
    "--mmproj-device",
    "--models-dir",
    "--models-max",
    "--models-memory-margin",  # b12187 router option (PR #21231)
    "--models-preset",
    "--moe-cache-cpu-share",  # b12191 (PR #30966)
    "--moe-cache-host-mib",  # Draft PR #33248 (disk-backed MoE host cache)
    "--moe-cache-mib",
    "--mtmd-batch-max-tokens",
    "--model",
    "--model-draft",
    "--n-cpu-moe",
    "--n-gpu-layers",
    "--numa",
    "--parallel",
    "--ple",  # b12233 alias of --shard (PR #31185)
    "--pooling",
    "--port",
    "--predict",
    "--presence-penalty",
    "--prompt",
    "--prompt-hints",  # b13625 (PR #33394): --prompt-hints [on|off]
    "--repeat-last-n",
    "--reasoning",
    "--reasoning-budget",
    "--reasoning-budget-message",
    "--reasoning-effort",
    "--repeat-penalty",
    "--rope-scale",
    "--rope-scaling",
    "--samplers",
    "--service-sock",  # b13177 socket path for llama-server service control
    "--shard",  # b12233 external GGUF shards / PLE (PR #31185)
    "--spec-draft-device",
    "--device-draft",
    "-devd",
    "--spec-draft-model",
    "--spec-draft-n-max",
    "--spec-draft-n-min",
    "--spec-draft-n-ubatch",
    "--spec-draft-ngl",
    "--spec-draft-p-min",
    "--spec-draft-p-split",
    "--spec-draft-sampling",
    "--spec-draft-type-k",
    "--spec-draft-type-v",
    "--cache-type-k-draft",
    "--cache-type-v-draft",
    "-ctkd",
    "-ctvd",
    "--spec-ngram-simple-min-hits",
    "--spec-ngram-simple-size-m",
    "--spec-ngram-simple-size-n",
    "--spec-ngram-map-k-min-hits",
    "--spec-ngram-map-k-size-m",
    "--spec-ngram-map-k-size-n",
    "--spec-ngram-map-k4v-min-hits",
    "--spec-ngram-map-k4v-size-m",
    "--spec-ngram-map-k4v-size-n",
    "--spec-ngram-mod-n-match",
    "--spec-ngram-mod-n-max",
    "--spec-ngram-mod-n-min",
    "--spec-type",
    "--slot-prompt-similarity",
    "--split-mode",
    "--temp",
    "--lazy-mode",
    "--tensor-read-lazy",
    "--tensor-split",
    "--threads",
    "--threads-batch",
    "--tools",
    "--tools-runtime",
    "--top-k",
    "--top-p",
    "--tts-lang",  # b12440+ server TTS option
    "--tts-voice",  # b12440+ server TTS option
    "--ubatch-size",
    "-lzm",
    "-ts",
    "-mg",
    "-ncmoe",
    "-fit",
    # Repeatable placement/adapter flags. Without these entries a pruned or
    # deduplicated flag left its value behind as a positional argument.
    "-ot",
    "--override-tensor",
    "-otd",
    "--override-tensor-draft",
    "--spec-draft-override-tensor",
    "--override-kv",
    "--lora",
    "--lora-scaled",
    "--control-vector",
    "--control-vector-scaled",
    "--api-key",
    "--api-key-file",
    "-ncmoed",
    "--n-cpu-moe-draft",
    "--spec-draft-n-cpu-moe",
    "--spec-draft-ncmoe",
    # Complete llama.cpp b12900 server value-taking flags (CPU affinity, KV,
    # RoPE/YaRN, sampling, speculative decoding, vision/video, router, UI/HTTP,
    # TLS/CORS, logging, HF/Docker). Keeping every value-taking flag registered
    # ensures extra-flag merging never drops duplicate numeric values across
    # distinct flags and legacy-binary pruning never strands an orphaned value.
    "-C",
    "--cpu-mask",
    "-Cr",
    "--cpu-range",
    "--cpu-strict",
    "--prio",
    "--poll",
    "-Cb",
    "--cpu-mask-batch",
    "-Crb",
    "--cpu-range-batch",
    "--cpu-strict-batch",
    "--prio-batch",
    "--poll-batch",
    "--n-predict",
    "--keep",
    "--rope-freq-base",
    "--rope-freq-scale",
    "--yarn-orig-ctx",
    "--yarn-ext-factor",
    "--yarn-attn-factor",
    "--yarn-beta-slow",
    "--yarn-beta-fast",
    "--rpc",
    "-ncffn",
    "--n-cpu-ffn",
    "-fitt",
    "--fit-target",
    "-fitc",
    "--fit-ctx",
    "-mu",
    "--model-url",
    "-dr",
    "--docker-repo",
    "-hf",
    "-hfr",
    "--hf-repo",
    "-hff",
    "--hf-file",
    "-hft",
    "--hf-token",
    "--log-file",
    "--log-colors",
    "-lv",
    "--verbosity",
    "--log-verbosity",
    "-s",
    "--seed",
    "--sampler-seq",
    "--sampling-seq",
    "--temperature",
    "--top-nsigma",
    "--top-n-sigma",
    "--xtc-probability",
    "--xtc-threshold",
    "--typical",
    "--typical-p",
    "--adaptive-target",
    "--adaptive-decay",
    "--dynatemp-range",
    "--dynatemp-exp",
    "--mirostat",
    "--mirostat-lr",
    "--mirostat-ent",
    "-l",
    "--logit-bias",
    "--grammar",
    "--grammar-file",
    "-j",
    "--json-schema",
    "-jf",
    "--json-schema-file",
    "--spec-draft-hf",
    "-hfd",
    "-hfrd",
    "--hf-repo-draft",
    "--spec-draft-threads",
    "-td",
    "--threads-draft",
    "--spec-draft-threads-batch",
    "-tbd",
    "--threads-batch-draft",
    "--spec-draft-cpu-mask",
    "-Cd",
    "--cpu-mask-draft",
    "--spec-draft-cpu-range",
    "-Crd",
    "--cpu-range-draft",
    "--spec-draft-cpu-strict",
    "--cpu-strict-draft",
    "--spec-draft-prio",
    "--prio-draft",
    "--spec-draft-poll",
    "--poll-draft",
    "--spec-draft-cpu-mask-batch",
    "-Cbd",
    "--cpu-mask-batch-draft",
    "--spec-draft-cpu-strict-batch",
    "--cpu-strict-batch-draft",
    "--spec-draft-prio-batch",
    "--prio-batch-draft",
    "--spec-draft-poll-batch",
    "--poll-batch-draft",
    "--spec-synth-len",
    "--spec-synth-rates",
    "--draft-p-split",
    "--draft-p-min",
    "-ngld",
    "--gpu-layers-draft",
    "--n-gpu-layers-draft",
    "--draft",
    "--draft-n",
    "--draft-max",
    "--draft-min",
    "--draft-n-min",
    "--spec-ngram-size-n",
    "--spec-ngram-size-m",
    "--spec-ngram-min-hits",
    "-lcs",
    "--lookup-cache-static",
    "-lcd",
    "--lookup-cache-dynamic",
    "--kv-unified-per-slot",
    "-ctxcp",
    "--ctx-checkpoints",
    "--swa-checkpoints",
    "-cms",
    "--checkpoint-min-step",
    "-r",
    "--reverse-prompt",
    "-mm",
    "-mmu",
    "--mmproj-url",
    "--video-fps",
    "--video-timestamp-interval",
    "--video-ffmpeg-dir",
    "--tags",
    "--embd-normalize",
    "--path",
    "--cors-origins",
    "--cors-methods",
    "--cors-headers",
    "--api-prefix",
    "--ui-config",
    "--webui-config",
    "--ui-config-file",
    "--webui-config-file",
    "--ssl-key-file",
    "--ssl-cert-file",
    "-to",
    "--timeout",
    "--sse-ping-interval",
    "--threads-http",
    "--slot-save-path",
    "--kv-offload-dir",  # b13576 mapped-file host KV offload for sparse attention (PR #34174)
    "--reasoning-format",
    "-sps",
    "--sleep-idle-seconds",
    "--log-prompts-dir",
}

#: Flags that consume TWO following positional arguments (``START END``).
_ARG_FLAGS_WITH_TWO_VALUES: Set[str] = {
    "--control-vector-layer-range",
}

# llama-server appends every occurrence of these flags instead of keeping the
# last one, so Extras may legitimately repeat them with different values.
# Merging dedupes them on (flag, value) rather than on the flag name alone.
_REPEATABLE_VALUE_FLAGS: Set[str] = {
    "-ot",
    "--override-tensor",
    "-otd",
    "--override-tensor-draft",
    "--spec-draft-override-tensor",
    "--override-kv",
    "--lora",
    "--lora-scaled",
    "--control-vector",
    "--control-vector-scaled",
    "--api-key",
    "--ple",
    "--shard",
    "-l",
    "--logit-bias",
    "--dry-sequence-breaker",
    "-r",
    "--reverse-prompt",
}

_FLAG_ALIAS_GROUPS: Tuple[Set[str], ...] = (
    {"-a", "--alias"},
    {"-b", "--batch-size"},
    {"-c", "--ctx-size"},
    {"-ctk", "--cache-type-k"},
    {"-ctv", "--cache-type-v"},
    {"--spec-draft-type-k", "-ctkd", "--cache-type-k-draft"},
    {"--spec-draft-type-v", "-ctvd", "--cache-type-v-draft"},
    {"-dev", "--device"},
    {"-fa", "--flash-attn"},
    {"-m", "--model"},
    {"-md", "--model-draft", "--spec-draft-model"},
    {"-mm", "--mmproj"},
    {"-mmdev", "--mmproj-device"},
    {"-lm", "--load-mode"},
    {"-lzm", "--lazy-mode"},
    {"-devd", "--device-draft", "--spec-draft-device"},
    {"-n", "--predict", "--n-predict"},
    {"-ngl", "--gpu-layers", "--n-gpu-layers"},
    {"-np", "--parallel"},
    {"-p", "--prompt"},
    {"--ple", "--shard"},
    {"-sm", "--split-mode"},
    {"-t", "--threads"},
    {"-tb", "--threads-batch"},
    {"-ub", "--ubatch-size"},
    {"-cram", "--cache-ram"},
    {"-cdisk", "--cache-disk"},
    {"-rea", "--reasoning"},
    {"-ts", "--tensor-split"},
    {"-mg", "--main-gpu"},
    {"-ncmoe", "--n-cpu-moe"},
    {"-fit", "--fit"},
    {"-fitt", "--fit-target"},
    {"-fitc", "--fit-ctx"},
    {"-cmoe", "--cpu-moe"},
    {"-ncffn", "--n-cpu-ffn"},
    {"-ctxcp", "--ctx-checkpoints", "--swa-checkpoints"},
    {"-cms", "--checkpoint-min-step"},
    {"-sps", "--slot-prompt-similarity"},
    {"-to", "--timeout"},
    {"-bs", "--backend-sampling"},
    {"-kvu", "--kv-unified"},
    {"-no-kvu", "--no-kv-unified"},
    {"-kvo", "--kv-offload"},
    {"-nkvo", "--no-kv-offload"},
    {"-nr", "--no-repack"},
    {"-cb", "--cont-batching"},
    {"-nocb", "--no-cont-batching"},
    {"-ag", "--agent"},
    {"-no-ag", "--no-agent"},
    {"-C", "--cpu-mask"},
    {"-Cr", "--cpu-range"},
    {"-Cb", "--cpu-mask-batch"},
    {"-Crb", "--cpu-range-batch"},
    {"-ot", "--override-tensor"},
    {"-s", "--seed"},
    {"--temp", "--temperature"},
    {"--top-nsigma", "--top-n-sigma"},
    {"--typical", "--typical-p"},
    {"--sampler-seq", "--sampling-seq"},
    {"-l", "--logit-bias"},
    {"-j", "--json-schema"},
    {"-jf", "--json-schema-file"},
    {"-lcs", "--lookup-cache-static"},
    {"-lcd", "--lookup-cache-dynamic"},
    {"-mmu", "--mmproj-url"},
    {"--no-mmproj", "--no-mmproj-auto"},
    {"-mu", "--model-url"},
    {"-dr", "--docker-repo"},
    {"-hf", "-hfr", "--hf-repo"},
    {"-hff", "--hf-file"},
    {"-hft", "--hf-token"},
    {"-v", "--verbose", "--log-verbose"},
    {"-lv", "--verbosity", "--log-verbosity"},
    {"--embedding", "--embeddings"},
    {"--rerank", "--reranking"},
)

#: Additional legacy-to-modern synonym groups used ONLY for deduplicating
#: merged command lines (never for expanding ``--help`` capability sets, so an
#: older binary that only advertises ``--webui-config`` or ``--draft-p-min`` is
#: never misclassified as supporting the newer spelling).
_MERGE_ALIAS_GROUPS: Tuple[Set[str], ...] = _FLAG_ALIAS_GROUPS + (
    {"--ui", "--webui"},
    {"--no-ui", "--no-webui"},
    {"--ui-config", "--webui-config"},
    {"--ui-config-file", "--webui-config-file"},
    {"--ui-mcp-proxy", "--webui-mcp-proxy"},
    {"--no-ui-mcp-proxy", "--no-webui-mcp-proxy"},
    {"--spec-draft-hf", "-hfd", "-hfrd", "--hf-repo-draft"},
    {"--spec-draft-threads", "-td", "--threads-draft"},
    {"--spec-draft-threads-batch", "-tbd", "--threads-batch-draft"},
    {"--spec-draft-cpu-mask", "-Cd", "--cpu-mask-draft"},
    {"--spec-draft-cpu-range", "-Crd", "--cpu-range-draft"},
    {"--spec-draft-cpu-strict", "--cpu-strict-draft"},
    {"--spec-draft-prio", "--prio-draft"},
    {"--spec-draft-poll", "--poll-draft"},
    {"--spec-draft-cpu-mask-batch", "-Cbd", "--cpu-mask-batch-draft"},
    {"--spec-draft-cpu-strict-batch", "--cpu-strict-batch-draft"},
    {"--spec-draft-prio-batch", "--prio-batch-draft"},
    {"--spec-draft-poll-batch", "--poll-batch-draft"},
    {"--spec-draft-override-tensor", "-otd", "--override-tensor-draft"},
    {"--spec-draft-cpu-moe", "-cmoed", "--cpu-moe-draft"},
    {"--spec-draft-n-cpu-moe", "--spec-draft-ncmoe", "-ncmoed", "--n-cpu-moe-draft"},
    {"--spec-draft-p-split", "--draft-p-split"},
    {"--spec-draft-p-min", "--draft-p-min"},
    {"--spec-draft-ngl", "-ngld", "--gpu-layers-draft", "--n-gpu-layers-draft"},
    {"--draft", "--draft-n", "--draft-max"},
    {"--draft-min", "--draft-n-min"},
    {"-kvu", "--kv-unified", "-no-kvu", "--no-kv-unified"},
    {"--chat-input-special", "--no-chat-input-special"},
)

_FLAG_RE = re.compile(r"(?<![\w-])-{1,2}[A-Za-z][A-Za-z0-9_-]*")


def _expand_supported_flag_aliases(flags: Set[str]) -> Set[str]:
    """Add known llama.cpp short/long aliases to a parsed --help flag set."""
    expanded = set(flags)
    changed = True
    while changed:
        changed = False
        for group in _FLAG_ALIAS_GROUPS:
            if expanded & group and not group <= expanded:
                expanded.update(group)
                changed = True
    return expanded


def _flag_name(token: str) -> str:
    """Return the flag part of an argv token, stripping an inline '=value'."""
    return token.split("=", 1)[0]


def _filter_command_for_supported_flags(
    cmd: List[str], supported_flags: Set[str]
) -> Tuple[List[str], List[str]]:
    """Drop argv flags absent from a llama.cpp binary's advertised --help.

    New AutoTuner releases intentionally use recent llama.cpp flags
    (``--fit``, ``--cache-ram``, ``--perf``, ``--metrics``, newer
    speculative-decoding knobs). Older or forked binaries abort on unknown
    flags before they even load the model, which looks like a launch crash on
    Ubuntu/macOS where there may be no separate terminal. This helper keeps the
    command runnable by removing only arguments the selected binary does not
    advertise. The caller logs the removed chunks so the user knows when an old
    build is limiting features.
    """
    if not cmd or not supported_flags:
        return list(cmd), []

    supported = _expand_supported_flag_aliases(supported_flags)
    # If help parsing failed badly (not even -m/--model appeared), do not risk
    # mangling the command. Returning it unchanged is safer than stripping core
    # model-loading arguments.
    if "-m" not in supported and "--model" not in supported:
        return list(cmd), []

    def _is_flag_token(token: str) -> bool:
        # A value can start with "-" too (e.g. --cache-ram -1, -n -1), so only
        # treat tokens that look like a named option as flags.
        return bool(token not in ("-", "--") and _FLAG_RE.match(token))

    filtered: List[str] = [cmd[0]]
    removed: List[str] = []
    i = 1
    while i < len(cmd):
        tok = cmd[i]
        if _is_flag_token(tok):
            flag = _flag_name(tok)
            takes_two = "=" not in tok and flag in _ARG_FLAGS_WITH_TWO_VALUES
            takes_value = "=" not in tok and flag in _ARG_FLAGS_WITH_VALUES
            # KV precision/FA are a memory contract, not optional features.
            # Lazy row tables and draft-device placement are equally binding:
            # preserve unsupported controls so the runtime rejects the launch
            # rather than silently allocating an unbudgeted KV/table/device.
            required_memory_flag = flag in {
                "-ctk",
                "--cache-type-k",
                "-ctv",
                "--cache-type-v",
                "-fa",
                "--flash-attn",
                "--lazy-mode",
                "-lzm",
                "--tensor-read-lazy",
                "--spec-draft-device",
                "--device-draft",
                "-devd",
            }
            if flag not in supported and not required_memory_flag:
                chunk = [tok]
                i += 1
                if takes_two:
                    for _ in range(2):
                        if i < len(cmd):
                            chunk.append(cmd[i])
                            i += 1
                # Consume the flag's value as well: for known value-flags
                # always, otherwise when the next token is not a flag itself
                # (llama-server has no positional arguments, so a left-behind
                # value would abort the launch just like the unknown flag).
                elif (
                    "=" not in tok
                    and i < len(cmd)
                    and (takes_value or not _is_flag_token(cmd[i]))
                ):
                    chunk.append(cmd[i])
                    i += 1
                removed.append(" ".join(chunk))
                continue
            filtered.append(tok)
            i += 1
            # Keep the kept flag's value(s) verbatim — never scan them as flags
            # (they may be negative, e.g. --cache-ram -1).
            if takes_two:
                for _ in range(2):
                    if i < len(cmd):
                        filtered.append(cmd[i])
                        i += 1
            elif takes_value and i < len(cmd):
                filtered.append(cmd[i])
                i += 1
            continue
        filtered.append(tok)
        i += 1
    return filtered, removed


def _resolve_probe_binary(binary: str) -> Optional[str]:
    """Resolve a command's argv[0] to something we can safely run --help on."""
    if not binary:
        return None
    p = Path(binary).expanduser()
    if p.is_file():
        if os.name != "nt" and not os.access(p, os.X_OK):
            return None
        return str(p)
    return shutil.which(binary)


@lru_cache(maxsize=32)
def _probe_help_output_cached(
    binary_path: str, mtime_ns: int, size: int
) -> Optional[str]:
    """Return raw ``--help`` text for a resolved binary, cached by file identity."""
    del mtime_ns, size  # cache key only; values are intentionally unused
    kwargs: Dict[str, Any] = {}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        cp = subprocess.run(
            [binary_path, "--help"],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=6,
            errors="replace",
            **kwargs,
        )
    except (FileNotFoundError, PermissionError, OSError, subprocess.TimeoutExpired):
        return None
    if cp.returncode != 0:
        # Error/partial usage text is not an authoritative capability list.
        return None
    return cp.stdout or ""


@lru_cache(maxsize=32)
def _probe_supported_flags_cached(
    binary_path: str, mtime_ns: int, size: int
) -> Optional[frozenset[str]]:
    out = _probe_help_output_cached(binary_path, mtime_ns, size)
    if not out:
        return None
    flags = set(_FLAG_RE.findall(out))
    return frozenset(flags) if flags else None


def _probe_supported_flags(binary: str) -> Optional[Set[str]]:
    resolved = _resolve_probe_binary(binary)
    if not resolved:
        return None
    try:
        st = Path(resolved).stat()
        probed = _probe_supported_flags_cached(resolved, st.st_mtime_ns, st.st_size)
    except OSError:
        return None
    return set(probed) if probed is not None else None


@dataclass(frozen=True)
class ServerHelpOption:
    """Single CLI option parsed from a ``llama-server --help`` dump."""

    section: str
    flags: Tuple[str, ...]
    value_hint: str
    description: str
    is_removed: bool = False

    @property
    def primary_flag(self) -> str:
        """Prefer the canonical long ``--...`` flag when available."""
        for f in self.flags:
            if f.startswith("--") and not f.startswith("--no-"):
                return f
        for f in self.flags:
            if f.startswith("--"):
                return f
        return self.flags[0] if self.flags else ""

    @property
    def takes_value(self) -> bool:
        return bool(self.value_hint.strip())


def parse_server_help_options(help_text: str) -> List[ServerHelpOption]:
    """Parse ``llama-server --help`` output into structured option entries.

    Enables the GUI's live flag browser to list, search, and insert every
    flag advertised by the currently selected ``llama-server`` binary —
    including new flags added in future llama.cpp builds.
    """
    if not help_text:
        return []
    options: List[ServerHelpOption] = []
    section = "common params"
    cur_flags: Tuple[str, ...] = ()
    cur_val = ""
    cur_desc: List[str] = []

    def _flush() -> None:
        nonlocal cur_flags, cur_val, cur_desc
        if not cur_flags:
            return
        desc = " ".join(part.strip() for part in cur_desc if part.strip())
        removed = "the argument has been removed" in desc.lower()
        options.append(
            ServerHelpOption(
                section=section,
                flags=cur_flags,
                value_hint=cur_val,
                description=desc,
                is_removed=removed,
            )
        )
        cur_flags = ()
        cur_val = ""
        cur_desc = []

    section_re = re.compile(r"^-{3,}\s*(.+?)\s*-{3,}$")
    for raw_line in help_text.splitlines():
        line = raw_line.rstrip()
        if not line:
            continue
        sec_m = section_re.match(line.strip())
        if sec_m:
            _flush()
            section = sec_m.group(1).strip()
            continue
        if line[0].isspace():
            if cur_flags:
                cur_desc.append(line.strip())
            continue
        if not line.startswith("-"):
            continue
        _flush()
        # Normalize padding after commas between short/long aliases
        # (e.g. "-t,    --threads N   desc" -> "-t, --threads N   desc").
        norm = re.sub(r",\s+", ", ", line)
        parts = re.split(r"\s{2,}", norm, maxsplit=1)
        spec = parts[0].strip()
        desc_first = parts[1].strip() if len(parts) > 1 else ""
        tokens = [t.rstrip(",") for t in spec.split()]
        flags = tuple(t for t in tokens if t.startswith("-"))
        non_flags = [t for t in tokens if not t.startswith("-")]
        if not flags:
            continue
        cur_flags = flags
        cur_val = " ".join(non_flags)
        cur_desc = [desc_first] if desc_first else []

    _flush()
    return options


def probe_server_help_options(binary: str) -> List[ServerHelpOption]:
    """Return structured CLI options parsed from ``binary --help``."""
    resolved = _resolve_probe_binary(binary)
    if not resolved:
        return []
    try:
        st = Path(resolved).stat()
        help_text = _probe_help_output_cached(resolved, st.st_mtime_ns, st.st_size)
    except OSError:
        return []
    return parse_server_help_options(help_text or "")


def _parse_allowed_kv_types_from_help(
    help_text: str, option_markers: Tuple[str, ...]
) -> frozenset[str]:
    """Extract allowed KV cache type tokens from a llama-server ``--help`` dump.

    Handles single-line and wrapped ``allowed values: f32, f16, ...`` blocks up
    to the ``(default: ...)`` or next option header.
    """
    if not help_text:
        return frozenset()
    lines = help_text.splitlines()
    for idx, line in enumerate(lines):
        if not any(marker in line for marker in option_markers):
            continue
        block: List[str] = [line]
        for nxt in lines[idx + 1 :]:
            stripped = nxt.strip()
            if not stripped:
                break
            if re.match(r"^-{1,2}[A-Za-z]", stripped):
                break
            block.append(nxt)
        joined = " ".join(block)
        m = re.search(
            r"allowed\s+values\s*:\s*(.+?)(?:\(\s*default\s*:|\(\s*env\s*:|$)",
            joined,
            re.IGNORECASE,
        )
        if not m:
            continue
        tokens: Set[str] = set()
        for raw_tok in re.split(r"[\s,|]+", m.group(1)):
            tok = raw_tok.strip().strip(".,;()[]").lower()
            if tok and re.fullmatch(r"[a-z][a-z0-9_]*", tok):
                tokens.add(tok)
        if tokens:
            return frozenset(tokens)
    return frozenset()


@dataclass(frozen=True)
class RuntimeCapabilities:
    """Verified CLI/feature capabilities probed from a concrete ``llama-server`` binary."""

    probed: bool = False
    binary_path: str = ""
    build_number: Optional[int] = None
    commit: Optional[str] = None
    supported_flags: frozenset[str] = field(default_factory=frozenset)
    supported_kv_types: frozenset[str] = field(default_factory=frozenset)
    supported_draft_kv_types: frozenset[str] = field(default_factory=frozenset)
    supports_moe_cache_mib: bool = False
    supports_moe_cache_host_mib: bool = False
    supports_moe_cache_cpu_share: bool = False
    supports_moe_cache_fit: bool = False
    supports_kv_unified_preempt: bool = False
    supports_kv_offload_dir: bool = False
    supports_override_kv: bool = False
    supports_reasoning_budget: bool = False
    supports_reasoning_budget_message: bool = False
    supports_reasoning_budget_min: bool = False
    supports_yarn_attn_factor: bool = False
    supports_cache_disk: bool = False
    supports_prompt_hints: bool = False
    q2_kv_token: Optional[str] = None
    draft_q2_kv_token: Optional[str] = None
    q2_build_classification: str = "unprobeable"

    @property
    def supports_q2_kv(self) -> bool:
        return self.q2_kv_token is not None

    @property
    def moe_cache_summary(self) -> str:
        if not self.probed:
            return "Runtime binary unprobeable — experimental MoE cache flags disabled."
        dev = "supported" if self.supports_moe_cache_mib else "unavailable"
        host = (
            "supported"
            if self.supports_moe_cache_host_mib
            else "unavailable (requires PR #33248)"
        )
        share = "supported" if self.supports_moe_cache_cpu_share else "unavailable"
        return (
            f"GPU cache (--moe-cache-mib): {dev} | "
            f"SSD host cache (--moe-cache-host-mib): {host} | "
            f"CPU share: {share}"
        )


def _classify_q2_build(
    probed: bool,
    build_number: Optional[int],
    q2_token: Optional[str],
) -> str:
    """Distinguish mainline, older mainline, experimental PR, and unprobeable builds."""
    if not probed:
        return "unprobeable"
    if q2_token == "q2_1":
        return "experimental-pr-q2_1"
    if q2_token == "q2_0m":
        return "experimental-pr-q2_0m"
    if build_number is not None and build_number < 11538:
        return "legacy-no-q2"
    return "mainline-no-q2"


def parse_runtime_capabilities_from_help(
    help_text: str,
    *,
    binary_path: str = "",
    build_number: Optional[int] = None,
    commit: Optional[str] = None,
) -> RuntimeCapabilities:
    """Pure parser building ``RuntimeCapabilities`` from raw ``--help`` text."""
    if not help_text:
        return RuntimeCapabilities(
            probed=False,
            binary_path=binary_path,
            build_number=build_number,
            commit=commit,
        )
    flags = frozenset(_expand_supported_flag_aliases(set(_FLAG_RE.findall(help_text))))
    if "-m" not in flags and "--model" not in flags:
        return RuntimeCapabilities(
            probed=False,
            binary_path=binary_path,
            build_number=build_number,
            commit=commit,
        )
    kv_types = _parse_allowed_kv_types_from_help(help_text, ("--cache-type-k", "-ctk"))
    draft_kv_types = _parse_allowed_kv_types_from_help(
        help_text, ("--spec-draft-type-k", "--cache-type-k-draft", "-ctkd")
    )
    q2_token: Optional[str] = (
        "q2_1" if "q2_1" in kv_types else ("q2_0m" if "q2_0m" in kv_types else None)
    )
    draft_q2_token: Optional[str] = (
        "q2_1"
        if "q2_1" in draft_kv_types
        else ("q2_0m" if "q2_0m" in draft_kv_types else None)
    )
    supports_dev = "--moe-cache-mib" in flags
    supports_host = supports_dev and ("--moe-cache-host-mib" in flags)
    supports_share = supports_dev and ("--moe-cache-cpu-share" in flags)
    supports_fit = supports_dev and ("--moe-cache-fit" in flags)
    return RuntimeCapabilities(
        probed=True,
        binary_path=binary_path,
        build_number=build_number,
        commit=commit,
        supported_flags=flags,
        supported_kv_types=kv_types,
        supported_draft_kv_types=draft_kv_types,
        supports_moe_cache_mib=supports_dev,
        supports_moe_cache_host_mib=supports_host,
        supports_moe_cache_cpu_share=supports_share,
        supports_moe_cache_fit=supports_fit,
        supports_kv_unified_preempt="--kv-unified-preempt" in flags,
        supports_kv_offload_dir="--kv-offload-dir" in flags,
        supports_override_kv="--override-kv" in flags,
        supports_reasoning_budget="--reasoning-budget" in flags,
        supports_reasoning_budget_message="--reasoning-budget-message" in flags,
        supports_reasoning_budget_min="--reasoning-budget-min" in flags,
        supports_yarn_attn_factor="--yarn-attn-factor" in flags,
        supports_cache_disk="--cache-disk" in flags,
        supports_prompt_hints="--prompt-hints" in flags,
        q2_kv_token=q2_token,
        draft_q2_kv_token=draft_q2_token,
        q2_build_classification=_classify_q2_build(True, build_number, q2_token),
    )


def probe_runtime_capabilities(binary: Optional[str]) -> RuntimeCapabilities:
    """Probe the concrete ``llama-server`` binary for MoE cache and KV capabilities."""
    if not binary:
        return RuntimeCapabilities()
    resolved = _resolve_probe_binary(binary)
    if not resolved:
        return RuntimeCapabilities(binary_path=str(binary))
    try:
        st = Path(resolved).stat()
        help_text = _probe_help_output_cached(resolved, st.st_mtime_ns, st.st_size)
        ver_out = (
            _probe_version_output_cached(resolved, st.st_mtime_ns, st.st_size) or ""
        )
    except OSError:
        return RuntimeCapabilities(binary_path=resolved)
    build_num = _parse_llama_build_number(ver_out)
    commit = _parse_llama_commit(ver_out)
    return parse_runtime_capabilities_from_help(
        help_text or "",
        binary_path=resolved,
        build_number=build_num,
        commit=commit,
    )


def clear_runtime_capability_caches() -> None:
    """Reset cached binary capability probes (used by refresh and unit tests)."""
    _probe_help_output_cached.cache_clear()
    _probe_supported_flags_cached.cache_clear()
    _probe_version_output_cached.cache_clear()
    _probe_build_number_cached.cache_clear()
    _runtime_markers_present_cached.cache_clear()


def is_q2_kv_type(quant: Optional[str]) -> bool:
    """True when *quant* is an experimental Q2 KV format (``q2_1`` or ``q2_0m``)."""
    return str(quant or "").strip().lower() in Q2_KV_ALIAS_TYPES


def detect_execution_backend(system: SystemInfo, ngl: int) -> str:
    """Return normalized execution backend: ``cpu``, ``vulkan``, ``cuda``, ``hip``,
    ``metal``, ``sycl``, or ``unknown`` (fail-closed for experimental GPU gating)."""
    if not system.gpus or ngl <= 0:
        return "cpu"
    backends: Set[str] = set()
    for gpu in system.gpus:
        raw = str(getattr(gpu, "runtime_backend", "") or "").strip().lower()
        if raw == "rocm":
            raw = "hip"
        if not raw:
            return "unknown"
        backends.add(raw)
    if len(backends) == 1:
        only = next(iter(backends))
        if only in {"vulkan", "cuda", "hip", "metal", "sycl"}:
            return only
    return "unknown"


def model_supports_q2_kv_alignment(
    model: ModelEntry, flash_attn: bool
) -> Tuple[bool, str]:
    """Check ggml ``QK2_1 = 64`` head-dimension divisibility and Flash Attention."""
    if not flash_attn:
        return (
            False,
            "Flash Attention is disabled; Q2 KV cache requires Flash Attention",
        )
    md = model.metadata or {}
    arch = model.architecture
    for side in ("key", "value"):
        for suffix in (f"attention.{side}_length", f"attention.{side}_length_swa"):
            value = _metadata_arch_value(md, arch, (suffix,))
            values = value if isinstance(value, list) else [value]
            if value is None and suffix.endswith("_length"):
                heads = _metadata_arch_int(md, arch, "attention.head_count")
                embd = _metadata_arch_int(md, arch, "embedding_length")
                values = [embd // heads] if heads > 0 and embd > 0 else []
            for dim in values:
                try:
                    n = int(dim)
                except (TypeError, ValueError):
                    continue
                if n > 0 and n % 64 != 0:
                    return (
                        False,
                        f"{suffix}={n} is not aligned to Q2_1/Q2_0M's 64-element blocks (QK2_1=64)",
                    )
    return True, ""


def q2_auto_eligible(
    backend: str,
    binary_supports_q2: bool,
    flash_attn: bool,
    head_dims_64_aligned: bool,
    experimental_opt_in: bool,
    is_turbo: bool,
) -> bool:
    """Exact mirror of Lean 4 ``CommandInvariants.q2AutoEligible``."""
    return bool(
        str(backend or "").strip().lower() in {"cpu", "vulkan"}
        and binary_supports_q2
        and flash_attn
        and head_dims_64_aligned
        and experimental_opt_in
        and not is_turbo
    )


def resolve_q2_kv_capability(
    binary: Optional[str],
    system: SystemInfo,
    model: ModelEntry,
    flash_attn: bool,
    ngl: int,
    *,
    experimental_opt_in: bool = False,
    is_turbo: bool = False,
    capabilities: Optional[RuntimeCapabilities] = None,
) -> Dict[str, Any]:
    """Evaluate full runtime/backend/model eligibility for experimental Q2 KV cache."""
    caps = (
        capabilities if capabilities is not None else probe_runtime_capabilities(binary)
    )
    backend = detect_execution_backend(system, ngl)
    aligned, align_reason = model_supports_q2_kv_alignment(model, flash_attn)
    binary_ok = caps.probed and caps.supports_q2_kv
    backend_ok = backend in {"cpu", "vulkan"}
    auto_ok = q2_auto_eligible(
        backend=backend,
        binary_supports_q2=binary_ok,
        flash_attn=flash_attn,
        head_dims_64_aligned=aligned,
        experimental_opt_in=experimental_opt_in,
        is_turbo=is_turbo,
    )
    reason = ""
    if not caps.probed:
        reason = "Selected llama-server binary could not be probed for Q2 KV support."
    elif not caps.supports_q2_kv:
        reason = (
            "Selected llama-server build does not advertise q2_1/q2_0m in --help "
            "(requires experimental PR #33243 / RFC #33261)."
        )
    elif not backend_ok:
        reason = (
            f"Backend '{backend}' does not support experimental Q2_1/Q2_0M KV cache "
            "(PR #33243 supports CPU and Vulkan only)."
        )
    elif not aligned:
        reason = align_reason
    elif is_turbo:
        reason = "TurboQuant KV mode is active."
    elif not experimental_opt_in:
        reason = "Experimental Q2 KV opt-in is disabled."
    return {
        "available": bool(binary_ok and backend_ok and aligned),
        "auto_eligible": auto_ok,
        "token": caps.q2_kv_token,
        "draft_token": caps.draft_q2_kv_token,
        "backend": backend,
        "classification": caps.q2_build_classification,
        "reason": reason,
    }


def _resolve_draft_kv_config(
    draft_model: Optional[ModelEntry],
    cache_k: str,
    cache_v: str,
    flash_attn: bool,
    q2_cap: Dict[str, Any],
    runtime_caps: Optional[RuntimeCapabilities],
    force_draft_cache_k: Optional[str] = None,
    force_draft_cache_v: Optional[str] = None,
) -> Tuple[str, str, List[str]]:
    """Resolve drafter KV-cache quantization (``--spec-draft-type-k/v``).

    When speculative decoding is active:
    - Explicit ``force_draft_cache_k/v`` pins are always respected verbatim
      (with warnings emitted if a manual Q2 pin is incompatible with the
      drafter or runtime).
    - When the target uses experimental Q2 KV (``q2_1`` / ``q2_0m``), the
      drafter only inherits Q2 if the runtime advertises Q2 for draft KV
      (``-ctkd``/``-ctvd``), the backend supports it, and the drafter's head
      dimensions are 64-element aligned (``QK2_1 = 64``). Otherwise the
      drafter stays on ``q8_0`` / ``f16`` and records a clear explanation.
    - When the target uses ordinary KV types and no draft KV pin is given,
      returns ``("", "", [])`` so existing CLI invocations remain unchanged.
    """
    if draft_model is None:
        return "", "", []
    notes: List[str] = []
    if force_draft_cache_k is not None or force_draft_cache_v is not None:
        dk = str(force_draft_cache_k or "").strip().lower()
        dv = str(force_draft_cache_v or "").strip().lower()
        if is_q2_kv_type(dk) or is_q2_kv_type(dv):
            draft_aligned, draft_align_reason = model_supports_q2_kv_alignment(
                draft_model, flash_attn
            )
            if not q2_cap.get("available"):
                notes.append(
                    f"Manual drafter Q2 KV pin ({dk or 'default'}/{dv or 'default'}): "
                    f"{q2_cap.get('reason') or 'runtime/backend does not support Q2 KV.'}"
                )
            elif (
                runtime_caps is not None
                and runtime_caps.probed
                and not runtime_caps.draft_q2_kv_token
            ):
                notes.append(
                    "Selected llama-server does not advertise q2_1/q2_0m for "
                    "--spec-draft-type-k/--spec-draft-type-v."
                )
            elif not draft_aligned:
                notes.append(f"Manual drafter Q2 KV pin warning: {draft_align_reason}.")
        return dk, dv, notes

    if is_q2_kv_type(cache_k) or is_q2_kv_type(cache_v):
        draft_aligned, draft_align_reason = model_supports_q2_kv_alignment(
            draft_model, flash_attn
        )
        draft_q2_tok = (
            runtime_caps.draft_q2_kv_token
            if (runtime_caps is not None and runtime_caps.probed)
            else ""
        )
        draft_can_q2 = bool(
            q2_cap.get("available")
            and draft_q2_tok
            and draft_aligned
            and not getattr(draft_model, "is_standalone_drafter", False)
        )
        if draft_can_q2:
            dk = draft_q2_tok if is_q2_kv_type(cache_k) else cache_k
            dv = draft_q2_tok if is_q2_kv_type(cache_v) else cache_v
            return dk, dv, notes
        # Safe fallback for drafter KV when target uses Q2: keep drafter on
        # Q8_0 (if FA + compatible + advertised) or F16 (upstream default).
        draft_f16_reason = _auto_kv_requires_f16(draft_model, flash_attn)
        draft_supports_q8 = (
            flash_attn
            and not draft_f16_reason
            and (
                runtime_caps is None
                or not runtime_caps.probed
                or "q8_0" in runtime_caps.supported_draft_kv_types
            )
        )
        fallback_quant = "q8_0" if draft_supports_q8 else "f16"
        reason_detail = (
            draft_align_reason
            if not draft_aligned
            else (
                "standalone MTP head"
                if getattr(draft_model, "is_standalone_drafter", False)
                else "runtime does not advertise Q2 for draft KV"
            )
        )
        notes.append(
            f"Drafter KV cache kept at {fallback_quant} instead of Q2 ({reason_detail})."
        )
        return fallback_quant, fallback_quant, notes

    return "", "", notes


def adjust_system_for_running_servers(
    system: SystemInfo,
    running_servers: Optional[List[Dict[str, Any]]],
) -> SystemInfo:
    """Subtract planned memory of still-loading servers without double-counting ready ones.

    Exact mirror of Lean 4 ``CommandInvariants.effectiveFreeAfterLoading``:
    already-ready servers (``ready=True``) are already reflected in OS free
    VRAM/RAM counters and are never deducted a second time.
    """
    if not running_servers:
        return system
    pending_ram_gb = 0.0
    gpu_free_mb = [max(0, int(g.free_vram_mb)) for g in system.gpus]
    any_vram = False
    for srv in running_servers:
        if not isinstance(srv, dict) or bool(srv.get("ready", True)):
            continue
        pending_ram_gb += max(0.0, float(srv.get("ram_gb", 0.0) or 0.0))
        vram_mb = max(
            0, int(round(max(0.0, float(srv.get("vram_gb", 0.0) or 0.0)) * 1024.0))
        )
        if vram_mb <= 0 or not gpu_free_mb:
            continue
        any_vram = True
        target_idx = srv.get("gpu_index")
        order = list(range(len(gpu_free_mb)))
        if isinstance(target_idx, int) and 0 <= target_idx < len(gpu_free_mb):
            order.remove(target_idx)
            order.insert(0, target_idx)
        rem = vram_mb
        for idx in order:
            if rem <= 0:
                break
            deduct = min(gpu_free_mb[idx], rem)
            gpu_free_mb[idx] -= deduct
            rem -= deduct
    if pending_ram_gb <= 0.0 and not any_vram:
        return system
    new_free_ram = max(0.0, system.free_ram_gb - pending_ram_gb)
    new_gpus = [
        replace(gpu, free_vram_mb=mb) for gpu, mb in zip(system.gpus, gpu_free_mb)
    ]
    return replace(system, free_ram_gb=new_free_ram, gpus=new_gpus)


_MIN_VISION_PROMPT_CACHE_BUILD = 10045
# b10151 split the old mmap-backed ``mlock`` mode into two explicit choices:
# ``mlock`` (normal reads + lock) and ``mmap+mlock`` (mapped + lock).
_MIN_DISTINCT_MLOCK_BUILD = 10151
# DSpark landed in b10164. Older binaries advertise --spec-type but reject
# the new enum value, so ordinary flag-name probing cannot catch this case.
_MIN_DSPARK_BUILD = 10164
# DFlash2 reached stock mainline in b10658. Retain the reviewed PR commits as
# compatible legacy fallbacks for users who deliberately keep an older fork.
_DFLASH2_PR_COMMITS = ("5ecbe1ac", "1deefcca")
_MIN_MAINLINE_DFLASH2_BUILD = 10658
# b11132 (PR #29226) taught the shared dflash graph Gemma 4 backbones: GELU,
# embedding scale, post norms, layer output scale and shared K/V. Older
# builds reject those DSpark/DFlash sidecars (missing attn_v, extra tensors).
_MIN_GEMMA_DFLASH_BUILD = 11132
# The same PR made the shared dflash loader fall back to ``token_embd`` as the
# LM head when a draft ships embeddings but no ``output.weight``. Such drafts
# (Nemotron-3.5-Lightning DFlash, for example) then accept ~0 % of their
# tokens; b11512 (PR #30111) borrows the target's head instead.
_DFLASH_EMBD_AS_HEAD_BUILDS = range(11132, 11512)
# b11195 (PR #29294) lets the mimo2 loader accept an MTP-only GGUF, the file
# the converter's new ``--mtp`` export writes for MiMo-V2. Older builds
# require every trunk block in each mimo2 file and abort on such a head.
_MIN_MIMO2_MTP_SIDECAR_BUILD = 11195
# b11156 (PR #29151) reads bailingmoe3 M-RoPE sections (Ling-3.0-flash-VL).
# Older builds still load such a GGUF, but with plain NORM rope, so text and
# image positions are silently wrong; refuse them instead.
_MIN_LING3_VL_BUILD = 11156
# b10741 hoisted NextN metadata before per-layer array loading, but the matching
# array-length and all-NextN fixes did not land until b10749. Builds in between
# abort on Qwen MTP graphs and Gemma 4 assistant heads (PRs #28173/#28183).
_BROKEN_NEXTN_BUILD_START = 10741
_FIXED_NEXTN_BUILD = 10749


def _parse_llama_build_number(version_output: str) -> Optional[int]:
    """Parse legacy and semantic-version llama.cpp build identifiers safely.

    Current llama.cpp prints ``version: 0.2.0-dev (build 10572, commit ...)``;
    older builds printed ``version: 10056 (...)``.  Prefer the explicit build
    field so the semantic major version is never mistaken for build ``b0``.
    Keeping both matches anchored to the version line also avoids compiler
    versions such as ``MSVC 19.51``.
    """
    output = version_output or ""
    match = re.search(r"(?im)^\s*version:[^\r\n]*?\(\s*build\s+b?(\d+)\b", output)
    if match is None:
        match = re.search(r"(?im)^\s*version:\s*b?(\d+)(?=\s|$)", output)
    return int(match.group(1)) if match else None


def _parse_llama_commit(version_output: str) -> Optional[str]:
    """Return the hexadecimal commit token from current/legacy banners."""
    output = version_output or ""
    match = re.search(r"(?i)\bcommit\s+([0-9a-f]{7,40})\b", output)
    if match is None:
        # Legacy banners used ``version: N (abcdef123)`` without the word
        # "commit". Anchor this fallback to the version line so compiler or
        # backend hashes elsewhere in the output are never mistaken for it.
        match = re.search(r"(?im)^\s*version:[^\r\n]*?\(([0-9a-f]{7,40})\)\s*$", output)
    return match.group(1).lower() if match else None


@lru_cache(maxsize=32)
def _probe_version_output_cached(
    binary_path: str, mtime_ns: int, size: int
) -> Optional[str]:
    """Return the selected binary's bounded ``--version`` output."""
    del mtime_ns, size  # cache key only; values are intentionally unused
    kwargs: Dict[str, Any] = {}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        cp = subprocess.run(
            [binary_path, "--version"],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=6,
            errors="replace",
            **kwargs,
        )
    except (FileNotFoundError, PermissionError, OSError, subprocess.TimeoutExpired):
        return None
    return (cp.stdout or "")[:4096]


@lru_cache(maxsize=32)
def _probe_build_number_cached(
    binary_path: str, mtime_ns: int, size: int
) -> Optional[int]:
    """Return the numeric llama.cpp build reported by ``--version``."""
    return _parse_llama_build_number(
        _probe_version_output_cached(binary_path, mtime_ns, size) or ""
    )


def _probe_binary_version_output(binary: str) -> Optional[str]:
    resolved = _resolve_probe_binary(binary)
    if not resolved:
        return None
    try:
        st = Path(resolved).stat()
        return _probe_version_output_cached(resolved, st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _probe_binary_build_number(binary: str) -> Optional[int]:
    """Best-effort llama.cpp build number, or ``None`` when unprobeable."""
    resolved = _resolve_probe_binary(binary)
    if not resolved:
        return None
    try:
        st = Path(resolved).stat()
        return _probe_build_number_cached(resolved, st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def probe_binary_build_number(binary: str) -> Optional[int]:
    """Public, cached build probe shared by GUI/TUI feature workflows."""
    return _probe_binary_build_number(binary)


def probe_binary_build_info(binary: str) -> str:
    """Return ``b<build>-<commit>`` (or ``b<build>``) for external clients.

    Uses the same bounded, cached ``--version`` probe as the build gate, so
    the control API never spawns an extra process per request.
    """
    output = _probe_binary_version_output(binary) or ""
    build = _parse_llama_build_number(output)
    commit = _parse_llama_commit(output)
    if build is None:
        return ""
    return f"b{build}-{commit}" if commit else f"b{build}"


@lru_cache(maxsize=32)
def _runtime_markers_present_cached(
    files: Tuple[Tuple[str, int, int], ...], markers: Tuple[bytes, ...]
) -> bool:
    remaining = set(markers)
    max_marker = max((len(marker) for marker in remaining), default=1)
    for filename, _mtime_ns, _size in files:
        try:
            with Path(filename).open("rb") as handle:
                overlap = b""
                while remaining:
                    chunk = handle.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    data = (overlap + chunk).lower()
                    remaining = {marker for marker in remaining if marker not in data}
                    overlap = data[-max_marker:]
        except OSError:
            continue
        if not remaining:
            return True
    return not remaining


def _runtime_has_required_markers(binary: str, markers: List[str]) -> bool:
    resolved = _resolve_probe_binary(binary)
    if not resolved:
        return False
    executable = Path(resolved)
    candidates = [executable]
    try:
        for candidate in executable.parent.iterdir():
            name = candidate.name.lower()
            if not candidate.is_file() or candidate == executable:
                continue
            if (
                (name.startswith("llama") and name.endswith(".dll"))
                or (name.startswith("libllama") and ".so" in name)
                or (name.startswith("libllama") and name.endswith(".dylib"))
            ):
                candidates.append(candidate)
    except OSError:
        pass
    signatures: List[Tuple[str, int, int]] = []
    for candidate in candidates:
        try:
            stat = candidate.stat()
        except OSError:
            continue
        signatures.append((str(candidate), stat.st_mtime_ns, stat.st_size))
    encoded = tuple(
        marker.strip().lower().encode("ascii", errors="ignore")
        for marker in markers
        if marker.strip().encode("ascii", errors="ignore")
    )
    return bool(encoded) and _runtime_markers_present_cached(tuple(signatures), encoded)


def check_profile_build(
    profile: ModelProfile, binary: str
) -> Tuple[bool, str, Optional[int]]:
    """Validate explicit runtime blocks, numeric and fork requirements.

    Returns ``(allowed, message, detected_build)``. Numeric-only profiles keep
    allowing unprobeable wrappers with a warning. Fork-only architecture
    markers fail closed because a stock runtime is known not to load them.
    This is shared by GUI, TUI, and OCR launch paths.
    """
    blocked = getattr(profile, "runtime_block_reason", "")
    if blocked:
        return False, f"{profile.display_name}: {blocked}", None
    required = max(0, int(getattr(profile, "min_llama_build", 0) or 0))
    markers = [
        str(marker).strip().lower()
        for marker in getattr(profile, "required_runtime_markers", [])
        if str(marker).strip()
    ]
    detected: Optional[int] = None
    build_warning = ""
    if required > 0:
        detected = probe_binary_build_number(binary)
        if detected is None:
            build_warning = (
                f"Could not verify the selected binary's llama.cpp build; "
                f"{profile.display_name} requires b{required}+."
            )
        elif detected < required:
            return (
                False,
                f"{profile.display_name} requires llama.cpp b{required}+; "
                f"the selected binary reports b{detected}.",
                detected,
            )
    if markers and not _runtime_has_required_markers(binary, markers):
        return (
            False,
            f"{profile.display_name} requires a patched llama runtime with "
            f"capability marker(s): {', '.join(markers)}. The selected binary "
            "and its sibling llama library do not contain them.",
            detected,
        )
    return True, build_warning, detected


def _model_runtime_block_reason(model: ModelEntry) -> str:
    """Reject recognized but unvalidated architectures and TTS components."""
    md = model.metadata or {}
    arch = str(md.get("general.architecture") or "").lower()
    if any(
        re.search(r"voxcpm[-_]?2(?=[\s._-]|$)", str(value), re.IGNORECASE)
        for value in (model.name, md.get("general.name", ""))
    ):
        return (
            "VoxCPM2-BaseLM is a Voice Lab TTS component, not a standalone "
            "llama-server chat model. Use voxcpm2-cli or llama-tts-server "
            "with the complete VoxCPM2 assets."
        )
    # DeepSeek-V4.1-Flash runs on mainline since b11870 (PR #31086) with the
    # ``deepseek41`` architecture; that floor sits in _ARCH_MIN_BUILD. Files
    # from the earlier conversion-only PR #28696 (``deepseek_v41*`` names, or
    # ``deepseek4`` with Engram keys) are a different layout that no released
    # loader reads.
    is_v41_name = re.search(
        r"deepseek[-_]?v?4[._]?1(?=[\s._-]|$)", model.name, re.IGNORECASE
    )
    if arch != "deepseek41" and (
        arch in {"deepseek_v41", "deepseek_v41_text"}
        or (
            arch == "deepseek4"
            and any(str(key).startswith("deepseek4.engram.") for key in md)
        )
        or (is_v41_name and arch == "deepseek4")
    ):
        return (
            "This DeepSeek-V4.1-Flash GGUF predates mainline support: it uses "
            f"the '{arch or 'unknown'}' layout of the conversion-only PR #28696, "
            "which no released llama.cpp loads. llama.cpp b11870+ (PR #31086) "
            "reads V4.1 as architecture 'deepseek41'; download or convert a "
            "current GGUF."
        )
    # Early pre-PR Inkling 2 Mini conversions (e.g. Unsloth's first upload)
    # wrote architecture ``inkling2`` with ``inkling2.num_loops`` /
    # ``inkling2.loop.core_start`` and ``block_count=48`` over only 24 physical
    # blocks. Mainline llama.cpp b12600+ (PR #32694) loads Inkling 2 Mini as
    # architecture ``inkling2_loop`` (``loop.start``/``loop.end``/``loop.count``)
    # and aborts on the early layout with "tensor 'blk.24.attn_q.weight' not
    # found".
    if arch == "inkling2" and (
        "inkling2.num_loops" in md or "inkling2.loop.core_start" in md
    ):
        return (
            "This Inkling 2 Mini GGUF predates mainline support: it uses the "
            "early 'inkling2' + 'inkling2.num_loops' layout, which llama.cpp "
            "aborts on ('tensor blk.24.attn_q.weight not found'). llama.cpp "
            "b12600+ (PR #32694) reads Inkling 2 Mini as architecture "
            "'inkling2_loop'; download or convert a current GGUF."
        )
    return ""


#: PR #29018 (first tagged in b11025) registers the optional
#: ``ffn_latent_down`` / ``ffn_latent_up`` projections of the ``nemotron_h_moe``
#: MTP block. Nemotron 3 Super GGUFs (latent MoE, ``moe_latent_size`` 1024)
#: that carry their MTP block therefore fail the loader's tensor count on
#: older builds ("wrong number of tensors; expected 781, got 779"), whether
#: speculation is enabled or not: skipped MTP tensors are still counted.
#: Lightning/Nano (PR #26725 MTP without the latent step) are unaffected.
_NEMOTRON_LATENT_MTP_BUILD = 11025


def _nemotron_latent_mtp_block_reason(
    model: ModelEntry, detected: Optional[int]
) -> str:
    """Explain why a latent-MoE Nemotron MTP GGUF cannot load on ``detected``."""
    if detected is None or detected >= _NEMOTRON_LATENT_MTP_BUILD:
        return ""
    metadata = model.metadata or {}
    arch = str(metadata.get("general.architecture", "") or "").strip()
    if arch.replace("-", "_").lower() != "nemotron_h_moe":
        return ""
    latent = _metadata_arch_int(metadata, arch, "moe_latent_size")
    if latent <= 0:
        return ""
    return (
        f"{model.name} cannot load on llama.cpp b{detected}: its nemotron_h_moe "
        f"MTP block carries latent-MoE projections (moe_latent_size {latent}) "
        f"that the loader registers only from b{_NEMOTRON_LATENT_MTP_BUILD} on "
        "(PR #29018); older builds abort with 'wrong number of tensors' even "
        f"with speculation disabled. Use b{_NEMOTRON_LATENT_MTP_BUILD}+."
    )


#: PR #29761 (first tagged in b11330) adds the ``qwen4exp`` NextN block
#: (``blk.N.nextn.{eh_proj,enorm,hnorm,hc_head_*}``) and its MTP draft graph.
#: Older builds register no NextN tensor for the architecture: a Qwen3.8
#: Flash Next GGUF that embeds the block aborts with "wrong number of
#: tensors", and a separate head fails ``check_tensor_dims`` on the trunk
#: tensors it does not carry.
_MIN_QWEN4EXP_MTP_BUILD = 11330

#: Legacy ``qwen4exp`` preview MTP (``Qwen3.8-Flash-Next``,
#: ``tokenizer.ggml.pre != "qwen4"``) still cannot use ``draft-mtp``: b11371
#: through b12977 (v1.1.1; HIP and Vulkan, one and two GPUs, ``-np 1`` and
#: ``-np 4``) loads the model and its NextN block, reserves the MTP graph and
#: then aborts in ``ggml-backend.cpp:346`` with ``GGML_ASSERT(buffer)`` while
#: the draft context is initialised. This holds for the separate
#: ``mtp-Qwen3.8-Flash-Next-*.gguf`` sidecar and for the same block embedded
#: with ``merge_mtp_head.py``. By contrast, official Qwen4 GGUFs carrying
#: ``tokenizer.ggml.pre == "qwen4"`` (``Qwen4-35B-A3B``) were live-verified on
#: v1.1.1 / b12977 Vulkan and HIP across 12/12 configurations (1.02M ctx +
#: ``mmproj-F32``, ``throughput``, ``-ncmoe 10``, ``-np 2``, 88–95% draft
#: acceptance) and therefore enable embedded ``draft-mtp``.
_QWEN4EXP_MTP_HEAD_VERIFIED_BUILD = 13710

#: Minimum llama.cpp build supporting external PLE/n-gram shard loading via
#: ``--ple`` / ``--shard`` (PR #31185, commit 5f490d7bf, b12233+).
_MIN_PLE_SHARD_BUILD = 12233

#: Temporary HIP/ROCm stability workaround for official Qwen4 checkpoints
#: (``qwen4exp`` with ``tokenizer.ggml.pre == "qwen4"``): Windows ROCm/HIP
#: builds (verified through llama.cpp b13581 on dual-RDNA4; ``graph.cuh``
#: unchanged since b13075) can suffer intermittent ``amdhip64_7.dll+0x11897f``
#: crashes under default HIP graph capture/replay. Setting
#: ``GGML_CUDA_DISABLE_GRAPHS=1`` eliminates those crashes completely (103,314
#: tokens / 34.8 min continuous run with 0 crashes vs 11 crashes with HIP
#: graphs enabled). Not needed on Vulkan, CUDA, or CPU.
_QWEN4_HIP_DISABLE_GRAPHS_VERIFIED_BUILD = 13710


def _is_official_qwen4_model(model: ModelEntry) -> bool:
    """True for official Alibaba Qwen4 checkpoints on the ``qwen4exp`` loader.

    Distinguishes Qwen4 (``tokenizer.ggml.pre == "qwen4"`` or explicit Qwen4
    filename) from legacy ``Qwen3.8-Flash-Next`` preview checkpoints that share
    ``general.architecture == "qwen4exp"``.
    """
    if str(model.architecture or "").strip().lower() != "qwen4exp":
        return False
    md = model.metadata or {}
    tok_pre = str(md.get("tokenizer.ggml.pre") or "").strip().lower()
    if tok_pre == "qwen4":
        return True
    name_low = str(model.name or "").lower()
    return any(
        tok in name_low for tok in ("qwen4-", "qwen4_", "qwen4.", "qwen-4")
    )


def qwen4_hip_disable_graphs_needed(
    model: ModelEntry, backend: str, ngl: int
) -> bool:
    """True when AutoTuner should inject ``GGML_CUDA_DISABLE_GRAPHS=1`` on HIP.

    Applies strictly to ROCm/HIP GPU runs (``backend == "hip"`` and ``ngl > 0``)
    of official Qwen4 checkpoints; Vulkan, CUDA, Metal, SYCL and CPU runs are
    unaffected.
    """
    return (
        ngl > 0
        and str(backend or "").strip().lower() == "hip"
        and _is_official_qwen4_model(model)
    )


def qwen4exp_mtp_draft_unusable(model: ModelEntry) -> bool:
    """True when ``model`` is a legacy ``qwen4exp`` preview GGUF whose embedded
    MTP head must stay unused (see ``_QWEN4EXP_MTP_HEAD_VERIFIED_BUILD``).

    Official Qwen4 checkpoints (``tokenizer.ggml.pre == "qwen4"``) return
    ``False`` so embedded ``--spec-type draft-mtp`` stays active.
    """
    if str(model.architecture or "").strip().lower() != "qwen4exp":
        return False
    if not model.has_embedded_mtp:
        return False
    tok_pre = (
        str((model.metadata or {}).get("tokenizer.ggml.pre") or "").strip().lower()
    )
    return tok_pre != "qwen4"


#: Architectures whose llama.cpp tensor loader explicitly marks trailing
#: ``i >= n_layer`` NextN/MTP blocks with ``TENSOR_SKIP`` and implements NO
#: ``LLM_GRAPH_TYPE_DECODER_MTP`` graph (verified against mainline b13044
#: ``src/models/{bailingmoe2,dots3note,exaone-moe,exaone4,glm4}.cpp``).
#: Passing ``--spec-type draft-mtp`` on these GGUFs (e.g. ``GLM-OCR-Q8_0.gguf``,
#: ``glm4.nextn_predict_layers = 1``) fails context init with
#: ``invalid unordered_map<K, T> key`` on both Vulkan and HIP.
_SKIP_ONLY_NEXTN_ARCHS: frozenset[str] = frozenset(
    {"bailingmoe2", "dots3note", "exaone-moe", "exaone4", "glm4"}
)


def embedded_mtp_draft_unusable(model: ModelEntry) -> bool:
    """True when ``model`` carries NextN metadata/tensors that llama.cpp cannot
    execute via ``--spec-type draft-mtp`` (either legacy ``qwen4exp`` preview
    MTP or an architecture whose loader skips trailing NextN tensors without a
    ``LLM_GRAPH_TYPE_DECODER_MTP`` graph).
    """
    if not model.has_embedded_mtp:
        return False
    if qwen4exp_mtp_draft_unusable(model):
        return True
    arch = str(model.architecture or "").strip().lower()
    return arch in _SKIP_ONLY_NEXTN_ARCHS


def _sensenova_legacy_mhc_block_reason(model: ModelEntry, binary: str) -> str:
    """Reject pre-PR-#32588-b7146929e SenseNova-Loop v1 GGUFs on canonical-only builds."""
    md = model.metadata or {}
    arch = str(model.architecture or md.get("general.architecture") or "").strip().lower()
    if arch != "sensenova_loop":
        return ""
    if "sensenova_loop.mhc.start" not in md or "sensenova_loop.hyper_connection.start" in md:
        return ""
    if (
        _runtime_has_required_markers(binary, ["sensenova_loop", "hyper_connection.start"])
        and not _runtime_has_required_markers(binary, ["mhc.start"])
    ):
        return (
            f"{model.name} is a legacy SenseNova-Loop v1 GGUF using "
            "sensenova_loop.mhc.* metadata keys, which PR #32588 commit "
            "b7146929e replaced with canonical sensenova_loop.hyper_connection.* "
            "keys (key not found: sensenova_loop.hyper_connection.start). "
            "Use a v2 GGUF conversion (e.g. SenseNova-Loop-9B-v2-BF16.gguf) or "
            "a build from PR #32588 commit 8056233bc."
        )
    return ""


def _raon1nano_mtp_block_reason(
    model: ModelEntry, binary: str, detected: Optional[int]
) -> str:
    """Reject pre-MTP PR #32200 raon1nano builds on *_MTP.gguf (520 vs 497 tensors)."""
    arch = str(model.architecture or "").strip().lower()
    if arch != "raon1nano" or not model.has_embedded_mtp:
        return ""
    if detected is None or detected > _QWEN4EXP_MTP_HEAD_VERIFIED_BUILD:
        return ""
    if (
        _runtime_has_required_markers(binary, ["raon1nano"])
        and not _runtime_has_required_markers(
            binary, ["raon-1 nano mtp has a single block"]
        )
    ):
        return (
            f"{model.name} embeds a trailing Raon-1 Nano MTP block (blk.24, "
            "520 tensors), which upstream PR #32200 does not register yet "
            "(done_getting_tensors: expected 520, got 497). Use KRAFTON's "
            "official fork (krafton-ai/llama.cpp, raon-1-nano branch; recipes "
            "raon1nano_{vulkan,hip}_llama_build.ps1) or a non-MTP GGUF."
        )
    return ""


def _qwen4exp_mtp_block_reason(model: ModelEntry, detected: Optional[int]) -> str:
    """Explain why a qwen4exp GGUF with an embedded MTP block needs b11330+."""
    if detected is None or detected >= _MIN_QWEN4EXP_MTP_BUILD:
        return ""
    if str(model.architecture or "").strip().lower() != "qwen4exp":
        return ""
    return (
        f"{model.name} cannot load on llama.cpp b{detected}: its qwen4exp MTP "
        f"block is registered only from b{_MIN_QWEN4EXP_MTP_BUILD} on "
        "(PR #29761); older builds abort with 'wrong number of tensors' even "
        f"with speculation disabled. Use b{_MIN_QWEN4EXP_MTP_BUILD}+ or a "
        "Qwen3.8 Flash Next GGUF without the MTP block."
    )


#: PrismML Ternary-Bonsai 2 GGUFs fold a Hadamard transform into their
#: weights and describe it with ``prism.hadamard.*`` metadata. Mainline
#: llama.cpp loads that transform since b11556 (PR #29600), but only for the
#: mainline Q1_0/Q2_0 tensor types (41/42). The GGUFs PrismML published first
#: use the Prism-private types PTQ1_0 (143) and PQ2_0 (142), which only the
#: PrismML ``prism`` fork loads (recipes ``ternary_bonsai_*``, ``2b_`` trees);
#: mainline rejects them as unknown types (upstream issue #29058). A runtime
#: without the Hadamard fold would decode garbage even if it accepted the
#: types, so the check keys on loader strings in the selected binary's llama
#: library rather than on a build number: ``prism.hadamard`` for the
#: transform, plus the fork's file-type name for each private tensor type.
_PRISM_HADAMARD_MARKER = "prism.hadamard"
_MIN_MAINLINE_PRISM_HADAMARD_BUILD = 11556
#: llama.cpp b12884 (PR #33387) added LLM_ARCH_LFM3 and its shortconv
#: projections to the architectures allowed to load Hadamard-folded weights.
_MIN_LFM3_PRISM_HADAMARD_BUILD = 12884
#: llama.cpp b13323 (PR #34647) added LLM_ARCH_QWEN4EXP (including fused
#: attn_qkv_gate) to the architectures allowed to load Hadamard-folded weights.
_MIN_QWEN4EXP_PRISM_HADAMARD_BUILD = 13323
#: llama.cpp b13279 (PR #29672) merged PTQ1_0 ternary group-128 quantization
#: (GGML_TYPE_PTQ1_0 = 143, GGML_FTYPE_MOSTLY_PTQ1_0 = 129, loader name
#: "PTQ1_0 - 1.75 bpw ternary") into mainline (CPU backend).
_MIN_MAINLINE_PTQ1_0_BUILD = 13279
_PTQ1_0_TENSOR_TYPE = 143
_PTQ1_0_FILE_TYPES = frozenset({129, 143})
_PTQ1_0_LOADER_MARKER = "PTQ1_0 - 1.75 bpw"
#: Prism-private ggml tensor types -> (name, loader marker). PTQ1_0 (143)
#: merged into mainline in b13279 (PR #29672) and is checked separately via
#: ``_ptq1_0_block_reason``; PQ2_0 (142) remains PrismML-fork-only.
_PRISM_FORK_TENSOR_TYPES: Dict[int, Tuple[str, str]] = {
    142: ("PQ2_0", "PQ2_0 - 2.13 bpw"),
}
#: Fork file types (141 = PQ2_0, 142 = its pre-rename value) ->
#: tensor type, for a header-only read without the tensor-type scan.
_PRISM_FORK_FILE_TYPES: Dict[int, int] = {141: 142, 142: 142}


def _prism_fork_tensor_types(metadata: Dict[str, Any]) -> List[int]:
    """Return the Prism-private tensor types a GGUF uses (sorted)."""
    seen: Set[int] = set()
    raw = metadata.get("__ggml_types__") or []
    if isinstance(raw, (list, tuple)):
        for value in raw:
            try:
                type_id = int(value)
            except (TypeError, ValueError):
                continue
            if type_id in _PRISM_FORK_TENSOR_TYPES:
                seen.add(type_id)
    if not raw:
        try:
            file_type = int(metadata.get("general.file_type"))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            file_type = None
        if file_type in _PRISM_FORK_FILE_TYPES:
            seen.add(_PRISM_FORK_FILE_TYPES[file_type])
    return sorted(seen)


def _prism_hadamard_block_reason(model: ModelEntry, binary: str) -> str:
    """Explain why a Hadamard-folded PrismML GGUF cannot load on ``binary``."""
    metadata = model.metadata or {}
    if not any(str(key).startswith(_PRISM_HADAMARD_MARKER + ".") for key in metadata):
        return ""
    fork_types = _prism_fork_tensor_types(metadata)
    uses_ptq1 = _model_uses_ptq1_0(metadata)
    markers = [_PRISM_HADAMARD_MARKER] + [
        _PRISM_FORK_TENSOR_TYPES[type_id][1] for type_id in fork_types
    ]
    if uses_ptq1 and _PTQ1_0_LOADER_MARKER not in markers:
        markers.append(_PTQ1_0_LOADER_MARKER)
    if _runtime_has_required_markers(binary, markers):
        arch = str(metadata.get("general.architecture", "") or "").strip().lower()
        if not fork_types and arch == "lfm3":
            detected = probe_binary_build_number(binary)
            if detected is not None and detected < _MIN_LFM3_PRISM_HADAMARD_BUILD:
                return (
                    f"{model.name} uses Hadamard-folded LFM3 weights "
                    "(prism.hadamard.* metadata). Mainline llama.cpp allows "
                    f"prism.hadamard on lfm3 from b{_MIN_LFM3_PRISM_HADAMARD_BUILD}+ "
                    f"(PR #33387); the selected binary reports b{detected}."
                )
        if not fork_types and arch == "qwen4exp":
            detected = probe_binary_build_number(binary)
            if detected is not None and detected < _MIN_QWEN4EXP_PRISM_HADAMARD_BUILD:
                return (
                    f"{model.name} uses Hadamard-folded Qwen4-Exp weights "
                    "(prism.hadamard.* metadata). Mainline llama.cpp allows "
                    f"prism.hadamard on qwen4exp from b{_MIN_QWEN4EXP_PRISM_HADAMARD_BUILD}+ "
                    f"(PR #34647); the selected binary reports b{detected}."
                )
        return ""
    if not fork_types and not uses_ptq1:
        return (
            f"{model.name} carries PrismML Hadamard-folded weights "
            "(prism.hadamard.* metadata). Mainline llama.cpp loads them from "
            f"b{_MIN_MAINLINE_PRISM_HADAMARD_BUILD} on (PR #29600), the PrismML "
            "prism fork (Ternary/Bonsai recipes, 2b_ builds) as well; the "
            "selected binary and its llama library have no prism.hadamard "
            "loader."
        )
    if not fork_types and uses_ptq1:
        return (
            f"{model.name} uses PTQ1_0 (ggml type {_PTQ1_0_TENSOR_TYPE}, "
            "originally a Prism-private type under upstream issue #29058) with "
            "Hadamard-folded weights. Mainline llama.cpp b"
            f"{_MIN_MAINLINE_PRISM_HADAMARD_BUILD}+ (PR #29600) covers only "
            "Q1_0/Q2_0 until mainline b"
            f"{_MIN_MAINLINE_PTQ1_0_BUILD}+ (PR #29672, CPU backend) adds "
            "PTQ1_0; the PrismML prism fork (Ternary/Bonsai recipes, 2b_ builds, "
            "prism-b10687 or newer) also loads it. The selected binary and its "
            "llama library lack the PTQ1_0 / prism.hadamard loader."
        )
    packing = "/".join(
        f"{_PRISM_FORK_TENSOR_TYPES[type_id][0]} (ggml type {type_id})"
        for type_id in fork_types
    )
    return (
        f"{model.name} uses the Prism-private tensor type {packing} with "
        "Hadamard-folded weights. Only the PrismML prism fork of llama.cpp "
        "loads it (Ternary/Bonsai recipes, 2b_ builds, prism-b10687 or "
        "newer). Mainline llama.cpp rejects these types as unknown (upstream "
        "issue #29058); its prism.hadamard loader (b"
        f"{_MIN_MAINLINE_PRISM_HADAMARD_BUILD}+, PR #29600) covers only GGUFs "
        "converted to the mainline Q1_0/Q2_0/PTQ1_0 types."
    )


def _model_uses_ptq1_0(metadata: Dict[str, Any]) -> bool:
    """True when a GGUF contains ``GGML_TYPE_PTQ1_0`` (143) or PTQ1_0 ftype (129/143)."""
    raw = metadata.get("__ggml_types__") or []
    if isinstance(raw, (list, tuple)):
        for value in raw:
            try:
                if int(value) == _PTQ1_0_TENSOR_TYPE:
                    return True
            except (TypeError, ValueError):
                continue
    try:
        file_type = int(metadata.get("general.file_type"))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        file_type = None
    return file_type in _PTQ1_0_FILE_TYPES


def _ptq1_0_block_reason(model: ModelEntry, binary: str) -> str:
    """Explain when a PTQ1_0 GGUF (type 143, ftype 129/143) needs b13279+ or Prism fork."""
    metadata = model.metadata or {}
    if not _model_uses_ptq1_0(metadata):
        return ""
    if _runtime_has_required_markers(binary, [_PTQ1_0_LOADER_MARKER]):
        return ""
    detected = probe_binary_build_number(binary)
    if detected is not None and detected >= _MIN_MAINLINE_PTQ1_0_BUILD:
        return ""
    ver_text = f" (selected binary reports b{detected})" if detected is not None else ""
    return (
        f"{model.name} uses PTQ1_0 ternary group-128 quantization (ggml type "
        f"{_PTQ1_0_TENSOR_TYPE}). Mainline llama.cpp loads PTQ1_0 from "
        f"b{_MIN_MAINLINE_PTQ1_0_BUILD}+ (PR #29672, CPU backend), and the "
        f"PrismML prism fork (Ternary/Bonsai recipes, 2b_ builds) also "
        f"supports it{ver_text}."
    )


#: ROCmFPX (charlie12345/ROCmFPX, continued as ROCmFPX/ROCmFPX) keeps its AMD
#: FP4/FPx weight formats in a reserved ggml type range (100..111 at its
#: main-b11100 tag) and numbers their file types 100..124 so upstream can keep
#: appending to its own compact sequence. Mainline llama.cpp b12187 knows
#: types 0..43 (F8_E4M3 = 43 since b12000, PR #27512) and aborts in
#: ``gguf_init_from_reader`` with "invalid ggml type 100. should be in
#: [0, 44)"; the CPU-only upstream PR #24185 is
#: still open. kingjones777's Agnes-3.0-Flash / Qwen3.8 "MTP-ROCmFP4" and
#: "ROCmFPX" GGUFs (file_type 106 = ROCmFP4 Strix Lean, 102 = Coherent,
#: 111 = ROCmFP8) are the shipped examples. A fork runtime names every such
#: file type "ROCmFP4 ..." / "ROCmFP8 ..." in its llama library, so the check
#: keys on that string exactly like the prism.hadamard gate.
_ROCMFPX_TYPE_RANGE = range(100, 140)
_ROCMFPX_TENSOR_TYPES = {
    100: "Q4_0_ROCMFP4",
    101: "Q4_0_ROCMFP4_FAST",
    102: "Q6_0_ROCMFPX",
    103: "Q8_0_ROCMFPX",
    104: "Q3_0_ROCMFPX",
    105: "TURBO3_0",
    106: "TURBO4_0",
    107: "Q2_0_ROCMFPX_LEGACY",
    108: "Q4_0_ROCMI4",
    109: "Q5_0_ROCMFPX",
    110: "Q7_0_ROCMFPX",
    111: "Q2_0_ROCMFPX",
}
_ROCMFPX_FILE_TYPES = {
    100: "ROCmFP4",
    101: "ROCmFP4 Lean",
    102: "ROCmFP4 Coherent",
    103: "ROCmFP4 Fast",
    104: "ROCmFP4 Fast Coherent",
    105: "ROCmFP4 Strix",
    106: "ROCmFP4 Strix Lean",
    110: "ROCmFP6",
    111: "ROCmFP8",
    112: "ROCmFP3",
    113: "ROCmFP3 Agent",
    114: "ROCmFP6 Agent",
    115: "ROCmFP8 Agent",
    116: "ROCmFP6 Lean",
    117: "ROCmFP6 Agent Lean",
    118: "ROCmI4",
    119: "ROCmFP2",
    120: "ROCmFP5",
    121: "ROCmFP5 Agent",
    122: "ROCmFP7",
    123: "ROCmFP7 Agent",
    124: "ROCmFP2 Agent",
}
_ROCMFPX_MARKER = "rocmfp"


def _rocmfpx_fork_types(
    metadata: Dict[str, Any],
) -> Tuple[List[int], Optional[int]]:
    """Return the ROCmFPX tensor type ids seen and the ROCmFPX file type.

    The tensor list comes from the scanner's bounded ``__ggml_types__`` scan
    (empty on a shard or an unreadable tensor section); ``general.file_type``
    is the fallback that still identifies such a file from its header alone.
    """
    seen: Set[int] = set()
    raw = metadata.get("__ggml_types__") or []
    if isinstance(raw, (list, tuple)):
        for value in raw:
            try:
                type_id = int(value)
            except (TypeError, ValueError):
                continue
            if type_id in _ROCMFPX_TYPE_RANGE:
                seen.add(type_id)
    file_type: Optional[int]
    try:
        file_type = int(metadata.get("general.file_type"))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        file_type = None
    if file_type is not None and (
        file_type not in _ROCMFPX_TYPE_RANGE or file_type in _PTQ1_0_FILE_TYPES
    ):
        file_type = None
    return sorted(seen), file_type


def _rocmfpx_block_reason(model: ModelEntry, binary: str) -> str:
    """Explain why a ROCmFPX-quantized GGUF cannot load on ``binary``."""
    metadata = model.metadata or {}
    fork_types, file_type = _rocmfpx_fork_types(metadata)
    if not fork_types and file_type is None:
        return ""
    if _runtime_has_required_markers(binary, [_ROCMFPX_MARKER]):
        return ""
    if fork_types:
        packing = ", ".join(
            f"{_ROCMFPX_TENSOR_TYPES.get(type_id, 'ROCmFPX')} (ggml type {type_id})"
            for type_id in fork_types
        )
    else:
        packing = f"file_type {file_type}"
    tier = _ROCMFPX_FILE_TYPES.get(file_type) if file_type is not None else None
    tier_text = f", tier '{tier}'" if tier else ""
    # Mainline names whichever offending tensor it meets first (the real
    # STRIX_LEAN file reports 101 from blk.0.attn_gate.weight before 100).
    offending = "/".join(str(t) for t in fork_types) if fork_types else str(file_type)
    return (
        f"{model.name} is quantized with ROCmFPX tensor types ({packing}"
        f"{tier_text}) that only the ROCmFPX fork of llama.cpp loads "
        "(github.com/ROCmFPX/ROCmFPX, legacy charlie12345/ROCmFPX). The "
        "selected binary and its llama library carry no ROCmFP loader: "
        f"mainline llama.cpp rejects the file as 'invalid ggml type {offending}. "
        "should be in [0, 44)' (upstream PR #24185 is still open). Select a "
        "ROCmFPX llama-server build, or use a standard quantization of the "
        "same model (Q4_K_M / Q8_0 and similar) on mainline."
    )


#: EschaLabs W2 checkpoints (Qwen3.8-27B-Escha-W2, Qwen3.6-35B-A3B-Escha-W2)
#: keep their native 2/3-bit Escha code in ``blk.N.<proj>.escha_{code,rin,
#: rout}`` tensors next to the root codec tables ``escha_lut`` /
#: ``escha_dep_k2`` / ``escha_dep_k3`` and declare ``<arch>.escha.version``.
#: Only the Escha fork of llama.cpp (github.com/Ajay9o9/llama.cpp-escha,
#: branch ``escha-w2-dense`` for the dense 27B, ``escha-w2`` for the MoE)
#: implements the matching GGML_OP_ESCHA_MUL_MAT / GGML_OP_ESCHA_MOE ops;
#: mainline llama.cpp (b11538) has no Escha loader. The fork's llama library
#: names the codec table, so the check keys on that loader string exactly
#: like the prism.hadamard and ROCmFPX gates.
_ESCHA_MARKER = "escha_lut"
_ESCHA_CODEC_TENSORS = frozenset({"escha_lut", "escha_dep_k2", "escha_dep_k3"})
#: Root tensors the Escha fork's loader creates as optional for an MTP-only
#: GGUF (no ``blk.0`` trunk block), per architecture. Its qwen35 loader marks
#: ``token_embd`` and ``output_norm`` ``TENSOR_NOT_REQUIRED`` there (the head's
#: own ``nextn.shared_head_norm`` replaces the final norm); its qwen35moe
#: loader still requires both. Mainline requires both for every head.
_ESCHA_MTP_ONLY_OPTIONAL_ROOTS: Dict[str, frozenset] = {
    "qwen35": frozenset({"token_embd.weight", "output_norm.weight"}),
}


def _escha_codec_version(metadata: Dict[str, Any]) -> int:
    arch = str(metadata.get("general.architecture", "") or "").strip()
    if not arch:
        return 0
    try:
        return int(metadata.get(f"{arch}.escha.version", 0) or 0)
    except (TypeError, ValueError):
        return 0


def is_escha_model(model: Optional[ModelEntry]) -> bool:
    """True for an EschaLabs W2 GGUF that keeps the native Escha code."""
    if model is None:
        return False
    metadata = model.metadata or {}
    if _escha_codec_version(metadata) != 0:
        return True
    roots = metadata.get("__root_tensors__")
    return isinstance(roots, (list, tuple)) and _ESCHA_MARKER in roots


def runtime_has_escha_loader(binary: str) -> bool:
    """True when ``binary`` (or its llama library) carries the Escha loader."""
    return _runtime_has_required_markers(binary, [_ESCHA_MARKER])


def _escha_block_reason(model: ModelEntry, binary: str) -> str:
    """Explain why an Escha W2 GGUF cannot load on ``binary``."""
    if not is_escha_model(model):
        return ""
    if runtime_has_escha_loader(binary):
        return ""
    metadata = model.metadata or {}
    arch = str(metadata.get("general.architecture", "") or "").strip()
    try:
        moe = int(metadata.get(f"{arch}.expert_count", 0) or 0) > 0
    except (TypeError, ValueError):
        moe = False
    branch = "escha-w2" if moe else "escha-w2-dense"
    return (
        f"{model.name} is an EschaLabs W2 checkpoint: its native 2/3-bit "
        "Escha code (escha_lut codec table, escha_code weight tensors, "
        f"{arch or '<arch>'}.escha.version) loads only on the Escha fork of "
        "llama.cpp (github.com/Ajay9o9/llama.cpp-escha, branch "
        f"{branch}). The selected binary and its llama library carry no "
        "Escha loader; mainline llama.cpp stops at the first Escha-coded "
        'projection (b11538: "check_tensor_dims: tensor '
        "'blk.0.ssm_out.weight' not found\"). Select an Escha llama-server "
        "build; the fork ships CUDA GPU kernels and a CPU reference path."
    )


def _escha_runtime_missing_root_tensors(
    draft_model: ModelEntry, missing: List[str]
) -> List[str]:
    """Drop the root tensors an Escha runtime does not need from a head.

    A head without its own ``<arch>.escha.version`` never loads the codec
    tables (its MTP layer is plain F16), and the fork's MTP-only loader mode
    makes the trunk tensors in :data:`_ESCHA_MTP_ONLY_OPTIONAL_ROOTS`
    optional. Anything else a head lacks still aborts the fork's loader.
    """
    from scanner import metadata_is_mtp_only_head

    metadata = draft_model.metadata or {}
    optional: Set[str] = set()
    if _escha_codec_version(metadata) == 0:
        optional |= _ESCHA_CODEC_TENSORS
    if metadata_is_mtp_only_head(metadata):
        arch = str(draft_model.architecture or "").strip().lower()
        optional |= _ESCHA_MTP_ONLY_OPTIONAL_ROOTS.get(arch, frozenset())
    return [name for name in missing if name not in optional]


#: First llama.cpp build that serves each ``<arch>.decision.type`` through
#: ``/v1/systemone``. The newer types reuse existing architectures (qwen35,
#: lfm2), so an older build loads the backbone and then fails on the unknown
#: decision type. Unknown future types are not gated.
_DECISION_TYPE_MIN_BUILD: Dict[str, Tuple[int, str]] = {
    "openjev": (11361, "PR #29818"),
    "lev": (11361, "PR #29818"),
    "laya": (11361, "PR #29818"),  # also Julia-1 (modern-bert encoder)
    "kev": (11361, "PR #29818"),
    "nimble": (11364, "PR #29844"),
    "clef": (11371, "PR #29831"),
    "pplx-decider": (11447, "PR #30044"),
    "lfm2-d1": (11483, "PR #30110"),
    "lfm2-d1-omni": (11488, "PR #30114"),
    "vllm-decision2": (11571, "PR #30378"),
    # b11572 (PR #30383) adds vllm-d3; b11577 (PR #30408) keeps each
    # non-causal sequence in one ubatch, which -np > 1 needs.
    "vllm-d3": (11577, "PR #30383/#30408"),
    # b11700 (PR #30676) adds the Granite Switch decision adapter; b11707
    # (PR #30693) the 256-option marker table the converter writes.
    "granite-switch": (11707, "PR #30676/#30693"),
    "h2o-lightning": (11773, "PR #30361"),
    "openbmb-minicpm-ocr-jev": (11928, "PR #30980"),
    "lfm3-d1": (11945, "PR #31275"),
    "lfm3-d1-omni": (11945, "PR #31275"),
    "cloudflare-clef-omni": (12920, "PR #33354"),
    "nvidia-nemotron-decision": (13205, "PR #33620"),
}
#: The vllm-sr "Decision-2.0-*" GGUFs use a fork format (decision type
#: ``decision2``, ``decision2.*`` tensors) that only the converter's fork
#: (github.com/Xunzhuo/llama.cpp, branch decision2-gguf) serves; mainline
#: answers "unsupported decision model type: decision2".
_FORK_ONLY_DECISION_TYPES: Dict[str, str] = {
    "decision2": "github.com/Xunzhuo/llama.cpp (branch decision2-gguf)",
}
#: Multimodal projector types a build must know before the mmproj loads at
#: all; an older build aborts while reading the projector.
_MMPROJ_PROJECTOR_MIN_BUILD: Dict[str, Tuple[int, str]] = {
    "glm5v": (11279, "PR #27773"),
    "minicpmv4_7": (11551, "PR #29416"),
    "nemotron_omni": (11668, "PR #30520"),
    "muse-spark-audio": (11671, "PR #30616"),
    "voxtral_rt": (11675, "PR #30629"),
    "sensenova_u1": (11801, "PR #28919"),
    "minicpm_ocr_1_0": (11826, "PR #30979"),
    "soprano": (11850, "PR #28607"),
    "deepseek41v": (11870, "PR #31086"),
    "lfm3vl": (11938, "PR #31252"),
    "lfm3a": (11941, "PR #31257"),
    "lfm3a_gen": (11941, "PR #31257"),
    "nemotron_transcribe": (12087, "PR #31471"),
    "chatterbox": (12097, "PR #30993"),
    "chatterbox_spkenc": (12097, "PR #30993"),
    "drama3_gen": (12116, "PR #31613"),
    "magevl": (12192, "PR #31819"),
    "kimik31": (12259, "PR #31980"),
    "inkling2v": (12406, "PR #32217"),
    "zonos3_gen": (12424, "PR #32020"),
    "zonos3_spkenc": (12424, "PR #32020"),
    "higgs_audio": (12426, "PR #32329"),
    "vibevoice_asr": (12426, "PR #32329"),
    "fish_s2_gen": (12452, "PR #32330"),
    "fish_s2_spkenc": (12452, "PR #32330"),
    "yue2_gen": (12458, "PR #32369"),
    "minimax_music3_gen": (12479, "PR #32435"),
    "kokoro": (12494, "PR #32413"),
    "tiny_voca": (12497, "PR #32427"),
    "voxcpm2_gen": (12531, "PR #32443"),
    "voxcpm2_spkenc": (12531, "PR #32443"),
    "moshi": (12619, "PR #32491"),
    "moshi_gen": (12619, "PR #32491"),
    "hy_v4_flash": (12755, "PR #32960"),
    "cohere_asr_v2": (13189, "PR #34034"),
    "reverb_gen": (13289, "PR #34638"),
    "reverb_spkenc": (13289, "PR #34638"),
    "fish_rt_a": (13319, "PR #34738"),
    "muse-glimmer-1.5": (13489, "PR #35153"),
}
#: Architectures added to mainline after b11669. An older build stops with
#: "unknown model architecture"; this names the first build that loads them.
#: kolibri1 (b11709, PR #30673) and raon1 (b12758, PR #32176) stay on their
#: runtime-marker checks because earlier fork builds report lower build numbers.
_ARCH_MIN_BUILD: Dict[str, Tuple[int, str]] = {
    "glm5-next": (11279, "PR #27773"),
    "muse-spark": (11671, "PR #30616"),
    "beam": (11701, "PR #30670"),
    "sensenova_u1": (11801, "PR #28919"),
    "flint": (11803, "PR #30928"),
    "deepseek41": (11870, "PR #31086"),
    "lfm3": (11938, "PR #31252"),
    "limite": (11988, "PR #29433"),
    "mistral-large4": (11998, "PR #31376"),
    "clover_moe": (12060, "PR #31306"),
    "metis16": (12089, "PR #31134"),
    "xing4_0": (12156, "PR #31589"),
    "ricursive": (12158, "PR #31692"),
    "kimi-k31": (12180, "PR #31779"),
    "inkling2": (12406, "PR #32217"),
    "zonos3": (12424, "PR #32020"),
    "kokoro": (12494, "PR #32413"),
    "tiny-voca": (12497, "PR #32427"),
    "zaya1": (12519, "PR #32071"),
    "domynedge": (12568, "PR #32559"),
    "inkling2_loop": (12600, "PR #32694"),
    "moshi": (12619, "PR #32491"),
    "hy_v4_flash": (12755, "PR #32960"),
    "minicpm5_moe": (12847, "PR #32644"),
    "clef-omni": (12920, "PR #33354"),
    "ergo": (12938, "PR #33485"),
    "bienenelfe1": (13172, "PR #34301"),
    "cohere_asr_v2": (13189, "PR #34034"),
    "clef2": (13276, "PR #34533"),
    "aion": (13433, "PR #34205"),
    "nemochonk": (13444, "PR #35028"),
    "quark": (13559, "PR #34041"),
    "glm-loop": (13688, "PR #35707"),
}
#: Built-in NemoChonk MTP head loading (``--spec-type draft-mtp`` without
#: ``-md``) landed in b13448 (PR #35052); base NemoChonk support landed in
#: b13444 (PR #35028).
_MIN_NEMOCHONK_MTP_BUILD = 13448
#: Mainline GLM-5.3-Flash (``glm5-next``) embedded MTP landed in b11474
#: (PR #29928); text + ``glm5v`` vision landed earlier in b11279 (PR #27773).
_MIN_GLM5_NEXT_MTP_BUILD = 11474
#: Apertus v1.5 (b12898, PR #32880) sets ``apertus.vocab_size_out`` for models
#: whose output projection is narrower than the multimodal tokenizer vocab.
_MIN_APERTUS_V15_BUILD = 12898
#: JetBrains Mellum 2.1 MTP (``mellum.nextn_predict_layers`` / standalone MTP
#: head) landed in b11695 (PR #30612).
_MIN_MELLUM_MTP_BUILD = 11695
#: ``tokenizer.ggml.model`` values a build must know before it can load the
#: vocabulary at all (b11455 / PR #30045 added the PLaMo-3 pre-segmentation).
_TOKENIZER_MODEL_MIN_BUILD: Dict[str, Tuple[int, str]] = {
    "plamo3": (11455, "PR #30045"),
}
#: ``tokenizer.ggml.pre`` pre-tokenizer names a build must know before it can
#: load the vocabulary (b12969 / PR #33626 added tiktoken-style ``qwen4`` with
#: ``ignore_merges = true`` for Qwen4 checkpoints sharing ``qwen4exp``).
_TOKENIZER_PRE_MIN_BUILD: Dict[str, Tuple[int, str]] = {
    "qwen4": (12969, "PR #33626"),
    "bilge": (13192, "PR #34408"),
}
#: Official Qwen4 support on the shared ``qwen4exp`` loader landed in b12969
#: (PR #33626, included in stable v1.1.1 / b12977), including dense FFN layers
#: (``n_expert == 0`` for Qwen4ForCausalLM / Qwen4ForConditionalGeneration).
_MIN_QWEN4_BUILD = 12969


def _is_dense_qwen4exp(metadata: Optional[Dict[str, Any]]) -> bool:
    """True when metadata declares a dense ``qwen4exp`` model (``n_expert == 0``).

    Returns ``False`` for stripped stubs that omit both expert keys and
    ``feed_forward_length``, preserving MoE fallback for legacy ``qwen4exp``
    fixtures while keeping dense Qwen4 checkpoints out of MoE placement.
    """
    if not metadata:
        return False
    arch = str(metadata.get("general.architecture") or "").strip()
    if arch.lower() != "qwen4exp":
        return False
    for suffix in _MOE_ALT_KEY_SUFFIXES:
        key = f"{arch}{suffix}"
        if key in metadata:
            try:
                return int(metadata[key]) <= 0
            except (TypeError, ValueError):
                continue
    if (
        _metadata_arch_int(metadata, arch, "expert_feed_forward_length") > 0
        or _metadata_arch_int(metadata, arch, "expert_used_count") > 0
    ):
        return False
    return _metadata_arch_int(metadata, arch, "feed_forward_length") > 0


#: Mainline loads kolibri1 from b11709 (PR #30673). GGUFs converted with the
#: earlier hob-llama.cpp patch (Hob-forge/Kolibri-1-GGUF) write two values
#: that mainline does not know: the pre-tokenizer name ``kolibri1`` (the patch
#: maps it to the qwen2 split regex) and expert gating type 5
#: ``sigmoid_logit_add`` (select on logits + bias, weight with the sigmoid of
#: the logits). Mainline's kolibri1 graph does that selection itself and
#: expects gating type 2 (sigmoid) and the qwen2 pre-tokenizer; without the
#: overrides it stops with "unknown pre-tokenizer type: 'kolibri1'".
_MIN_MAINLINE_KOLIBRI_BUILD = 11709
_HOB_KOLIBRI_GATING_FUNC = 5


def is_kolibri11_model(model: ModelEntry) -> bool:
    """True for Kolibri-1.1 / Bienenelfe-1.1 checkpoints on the ``kolibri1`` arch.

    Kolibri-1.1 extends Kolibri-1 with a dense FFN prefix
    (``kolibri1.leading_dense_block_count > 0``), sparse lightning-indexer full
    attention (``kolibri1.attention.indexer.*``), and cross-layer K/V sharing
    (``kolibri1.attention.kv_source_map``). Upstream support is tracked in
    llama.cpp PR #32891 (``hirschsn:sh/kolibri-1.1``); mainline ``b11709+``
    (PR #30673) only loads Kolibri-1 and aborts on Kolibri-1.1 with
    ``check_tensor_dims: tensor 'blk.0.ffn_gate_inp.weight' not found``.
    """
    md = model.metadata or {}
    arch = str(model.architecture or md.get("general.architecture") or "").strip().lower()
    if arch not in {"kolibri1", "bienenelfe1"}:
        return False
    for prefix in dict.fromkeys((arch, "kolibri1")):
        try:
            dense_lead = int(md.get(f"{prefix}.leading_dense_block_count", 0) or 0)
        except (TypeError, ValueError):
            dense_lead = 0
        if dense_lead > 0:
            return True
        for key in (
            f"{prefix}.attention.indexer.types",
            f"{prefix}.attention.kv_source_map",
            f"{prefix}.attention.indexer.candidate_block_size",
            f"{prefix}.attention.indexer.candidate_top_k_blocks",
        ):
            if md.get(key) is not None:
                return True
    return False


def is_enc_dec_model(model: ModelEntry) -> bool:
    """Return True for encoder-decoder models (single-stream KV constraint).

    In ``llama-context.cpp``, encoder-decoder architectures such as
    ``cohere_asr_v2`` (b13189) and ``t5`` / ``t5encoder`` do not support
    multi-slot parallel KV streaming.
    """
    md = model.metadata or {}
    arch = str(model.architecture or md.get("general.architecture") or "").strip().lower()
    return arch in {"cohere_asr_v2", "t5", "t5encoder"}


def _kolibri11_block_reason(model: ModelEntry, binary: str) -> str:
    """Require a Kolibri-1.1 / PR #32891 runtime for Bienenelfe-1.1 GGUFs."""
    if not is_kolibri11_model(model):
        return ""
    if _runtime_has_required_markers(binary, ["kolibri-1.1"]):
        return ""
    detected = probe_binary_build_number(binary)
    ver_tag = f"b{detected}" if detected is not None else "the selected build"
    return (
        f"{model.name} uses Kolibri-1.1 / Bienenelfe-1.1 extensions "
        "(dense FFN prefix, cross-layer K/V sharing, sparse indexer + NVFP4 QAT) "
        f"which {ver_tag} does not include. Use a PR #32891 build "
        "(hirschsn/llama.cpp sh/kolibri-1.1, e.g. k11_b*_hip_llama.cpp or "
        "k11_b*_vulkan_llama.cpp)."
    )


def kolibri_mainline_overrides(model: ModelEntry, build: Optional[int]) -> List[str]:
    """``--override-kv`` that lets a hob-converted Kolibri 1 GGUF load on
    mainline b11709+ unchanged in meaning; empty for every other case
    (mainline conversions, the hob runtime itself, unknown builds)."""
    if build is None or build < _MIN_MAINLINE_KOLIBRI_BUILD:
        return []
    metadata = model.metadata or {}
    arch = str(metadata.get("general.architecture", "") or "").strip()
    if arch.lower() not in {"kolibri1", "bienenelfe1"}:
        return []
    overrides = []
    if str(metadata.get("tokenizer.ggml.pre", "") or "").strip() == "kolibri1":
        overrides.append("tokenizer.ggml.pre=str:qwen2")
    try:
        gating = int(metadata.get(f"{arch}.expert_gating_func", 0) or 0)
    except (TypeError, ValueError):
        gating = 0
    if gating == _HOB_KOLIBRI_GATING_FUNC:
        overrides.append(f"{arch}.expert_gating_func=int:2")
    return ["--override-kv", ",".join(overrides)] if overrides else []


def _extract_metadata(model_or_md: Any) -> Dict[str, Any]:
    if isinstance(model_or_md, dict):
        return model_or_md
    md = getattr(model_or_md, "metadata", None)
    return md if isinstance(md, dict) else {}


def model_expert_override_info(model_or_md: Any) -> Dict[str, Any]:
    """Describe whether ``--override-kv <arch>.expert_used_count=int:<N>`` works.

    Upstream ``llama_model_loader::get_key_or_arr`` (verified in ``b13030``)
    applies scalar ``--override-kv`` entries only when the GGUF stores
    ``<arch>.expert_used_count`` as a scalar integer. When stored as a
    per-layer array (e.g. ``nemotron_h_moe``), ``get_arr()`` ignores scalar
    overrides, so ``overridable`` is reported as ``False`` with an explicit
    explanation.
    """
    md = _extract_metadata(model_or_md)
    arch = str(md.get("general.architecture", "") or "").strip()
    kv_key = f"{arch}.expert_used_count" if arch else ""
    expert_count = _metadata_arch_int(md, arch, "expert_count") if arch else 0
    if expert_count <= 0 and not isinstance(model_or_md, dict):
        try:
            expert_count = int(_moe_expert_count(model_or_md) or 0)
        except Exception:
            expert_count = 0
    if not arch or kv_key not in md:
        return {
            "arch": arch,
            "kv_key": kv_key,
            "expert_count": max(0, int(expert_count)),
            "default": 0,
            "min": 0,
            "max": 0,
            "overridable": False,
            "is_array": False,
            "reason": "No expert_used_count metadata (dense or unindexed model).",
        }
    raw = md.get(kv_key)
    if isinstance(raw, (list, tuple)) or raw is None:
        default_val = 0
        if isinstance(raw, (list, tuple)):
            vals = []
            for item in raw:
                try:
                    iv = int(item)
                    if iv > 0:
                        vals.append(iv)
                except (TypeError, ValueError):
                    continue
            default_val = max(vals) if vals else 0
        return {
            "arch": arch,
            "kv_key": kv_key,
            "expert_count": max(0, int(expert_count)),
            "default": default_val,
            "min": 0,
            "max": 0,
            "overridable": False,
            "is_array": True,
            "reason": (
                f"{kv_key} is a per-layer GGUF array; llama.cpp ignores "
                "scalar --override-kv on array keys."
            ),
        }
    try:
        default_used = int(raw)
    except (TypeError, ValueError):
        default_used = 0
    if default_used <= 0 or expert_count <= 1:
        return {
            "arch": arch,
            "kv_key": kv_key,
            "expert_count": max(0, int(expert_count)),
            "default": max(0, default_used),
            "min": 0,
            "max": 0,
            "overridable": False,
            "is_array": False,
            "reason": "Model reports <= 1 routed expert.",
        }
    return {
        "arch": arch,
        "kv_key": kv_key,
        "expert_count": int(expert_count),
        "default": int(default_used),
        "min": 1,
        "max": int(expert_count),
        "overridable": True,
        "is_array": False,
        "reason": "",
    }


def align_indexer_top_k(
    value: int,
    kpool: int = 1,
    minimum: int = 1,
    maximum: Optional[int] = None,
) -> int:
    """Align a positive sparse-attention ``indexer.top_k`` to ``kpool``.

    Returns ``0`` for non-positive inputs (= keep model default). Pooled sparse
    attention loaders (``qwen4exp``, ``glm5-next``, ``hy-v4-flash``) require
    ``indexer_top_k % kpool == 0`` and fail model load otherwise.
    """
    v = int(value or 0)
    if v <= 0:
        return 0
    step = max(1, int(kpool or 1))
    lo = max(step, int(minimum or 1))
    if lo % step != 0:
        lo = ((lo + step - 1) // step) * step
    hi: Optional[int] = None
    if maximum is not None and int(maximum) > 0:
        hi = max(lo, (int(maximum) // step) * step)
    rounded = max(lo, int(round(v / step)) * step)
    if hi is not None:
        rounded = min(hi, rounded)
    return rounded


def model_indexer_top_k_info(model_or_md: Any) -> Dict[str, Any]:
    """Describe ``--override-kv <arch>.attention.indexer.top_k=int:<N>`` bounds.

    Applies across all 11 sparse-attention indexer architectures in llama.cpp
    ``b13030`` (``qwen4exp``, ``deepseek32``, ``deepseek4``, ``glm-dsa``,
    ``glm5-next``, ``kimi-k31``, ``minimax-m3``, ``hy-v4``, ``hy-v4-flash``,
    ``mistral-large4``, ``dots3note``).
    """
    md = _extract_metadata(model_or_md)
    arch = str(md.get("general.architecture", "") or "").strip()
    kv_key = f"{arch}.attention.indexer.top_k" if arch else ""
    native_ctx = _metadata_arch_int(md, arch, "context_length") if arch else 0
    if not arch or kv_key not in md:
        return {
            "arch": arch,
            "kv_key": kv_key,
            "supported": False,
            "default": 0,
            "kpool": 1,
            "select_tail": False,
            "step": 1,
            "min": 0,
            "max": 0,
            "native_ctx": native_ctx,
            "is_block_count": False,
        }
    try:
        default_top_k = int(md.get(kv_key) or 0)
    except (TypeError, ValueError):
        default_top_k = 0
    if default_top_k <= 0:
        return {
            "arch": arch,
            "kv_key": kv_key,
            "supported": False,
            "default": 0,
            "kpool": 1,
            "select_tail": False,
            "step": 1,
            "min": 0,
            "max": 0,
            "native_ctx": native_ctx,
            "is_block_count": False,
        }
    kpool = _metadata_arch_int(md, arch, "attention.indexer.kpool")
    if kpool <= 1:
        raw_cr = md.get(f"{arch}.attention.compress_ratios")
        if isinstance(raw_cr, (list, tuple)):
            for item in raw_cr:
                try:
                    rv = int(item)
                    if rv > 1:
                        kpool = rv
                        break
                except (TypeError, ValueError):
                    continue
        elif raw_cr is not None:
            try:
                rv = int(raw_cr)
                if rv > 1:
                    kpool = rv
            except (TypeError, ValueError):
                pass
    kpool = max(1, int(kpool or 1))
    arch_low = arch.lower()
    select_tail = bool(md.get(f"{arch}.attention.indexer.kpool_select_tail", False))
    if arch_low in {"hy-v4-flash", "hy_v4_flash"} and select_tail and kpool > 1:
        min_valid = 2 * kpool
    else:
        min_valid = kpool
    is_block_count = arch_low in {"minimax-m3", "minimax_m3"}
    max_valid = max(
        default_top_k * 16,
        native_ctx if (native_ctx > 0 and not is_block_count) else default_top_k * 16,
    )
    if kpool > 1:
        max_valid = max(min_valid, (max_valid // kpool) * kpool)
    return {
        "arch": arch,
        "kv_key": kv_key,
        "supported": True,
        "default": int(default_top_k),
        "kpool": int(kpool),
        "select_tail": select_tail,
        "step": int(kpool),
        "min": int(min_valid),
        "max": int(max_valid),
        "native_ctx": int(native_ctx),
        "is_block_count": is_block_count,
    }


def normalize_yarn_attn_factor(value: Any) -> float:
    """Normalize ``--yarn-attn-factor`` (``<= 0`` -> ``-1.0`` = auto/default)."""
    if value is None:
        return -1.0
    try:
        fv = float(value)
    except (TypeError, ValueError):
        return -1.0
    if fv != fv or fv <= 0.0:  # NaN or <= 0 -> auto
        return -1.0
    return round(min(10.0, max(0.1, fv)), 4)


def _format_clean_float(value: float) -> str:
    text = f"{float(value):.4f}".rstrip("0").rstrip(".")
    return text if text else "0"


def _existing_override_kv_keys(*flag_lists: Optional[List[str]]) -> Set[str]:
    keys: Set[str] = set()
    for seq in flag_lists:
        if not seq:
            continue
        i = 0
        n = len(seq)
        while i < n:
            tok = str(seq[i])
            payload = ""
            if tok == "--override-kv" and i + 1 < n:
                payload = str(seq[i + 1])
                i += 2
            elif tok.startswith("--override-kv="):
                payload = tok.split("=", 1)[1]
                i += 1
            else:
                i += 1
                continue
            for part in payload.split(","):
                if "=" in part:
                    k = part.split("=", 1)[0].strip()
                    if k:
                        keys.add(k)
    return keys


def model_kv_override_args(
    model: ModelEntry,
    config: "TunedConfig",
    *,
    existing_keys: Optional[Set[str]] = None,
) -> List[str]:
    """Build ``--override-kv`` arguments for modeled expert/attention overrides."""
    skip = existing_keys or set()
    entries: List[str] = []
    raw_exp = getattr(config, "expert_used_count", None)
    if raw_exp is not None:
        try:
            exp_val = int(raw_exp)
        except (TypeError, ValueError):
            exp_val = 0
        if exp_val > 0:
            info = model_expert_override_info(model)
            if info["overridable"] and info["kv_key"] not in skip:
                clamped = max(info["min"], min(info["max"], exp_val))
                entries.append(f"{info['kv_key']}=int:{clamped}")
    raw_topk = getattr(config, "indexer_top_k", None)
    if raw_topk is not None:
        try:
            topk_val = int(raw_topk)
        except (TypeError, ValueError):
            topk_val = 0
        if topk_val > 0:
            info = model_indexer_top_k_info(model)
            if info["supported"] and info["kv_key"] not in skip:
                aligned = align_indexer_top_k(
                    topk_val,
                    kpool=info["kpool"],
                    minimum=info["min"],
                )
                if aligned > 0:
                    entries.append(f"{info['kv_key']}=int:{aligned}")
    out: List[str] = []
    for item in entries:
        out += ["--override-kv", item]
    return out


def memory_breakdown_dict(
    cfg: "TunedConfig", system: Optional[SystemInfo] = None
) -> Dict[str, Any]:
    """Return a structured VRAM / RAM / Unified memory breakdown in GiB.

    Shared single source of truth for the GUI graphical memory bars, text
    preview totals, and Control API ``/api/v1/status`` + ``/settings`` JSON.
    """
    model_vram = max(0.0, float(getattr(cfg, "estimated_model_vram_gb", 0.0) or 0.0))
    moe_cache_vram = max(0.0, float(getattr(cfg, "moe_cache_vram_gb", 0.0) or 0.0))
    vision_vram = max(0.0, float(getattr(cfg, "vision_vram_gb", 0.0) or 0.0))
    draft_vram = max(0.0, float(getattr(cfg, "draft_vram_gb", 0.0) or 0.0))
    draft_kv_vram = max(0.0, float(getattr(cfg, "draft_kv_vram_gb", 0.0) or 0.0))
    lora_vram = max(0.0, float(getattr(cfg, "lora_vram_gb", 0.0) or 0.0))
    kv_vram = max(0.0, float(getattr(cfg, "kv_vram_gb", 0.0) or 0.0))
    recurrent_vram = max(
        0.0, float(getattr(cfg, "recurrent_state_vram_gb", 0.0) or 0.0)
    )
    runtime_vram = max(
        0.0, float(getattr(cfg, "runtime_vram_overhead_gb", 0.0) or 0.0)
    )
    compute_vram = max(0.0, float(getattr(cfg, "compute_vram_gb", 0.0) or 0.0))
    batch_vram = max(0.0, float(getattr(cfg, "batch_vram_overhead_gb", 0.0) or 0.0))

    model_ram = max(0.0, float(getattr(cfg, "estimated_model_ram_gb", 0.0) or 0.0))
    moe_cache_ram = max(0.0, float(getattr(cfg, "moe_cache_host_ram_gb", 0.0) or 0.0))
    mapped_virtual = max(0.0, float(getattr(cfg, "mapped_model_ram_gb", 0.0) or 0.0))
    mapped_resident = max(
        0.0,
        float(
            getattr(cfg, "mapped_model_resident_gb", mapped_virtual) or 0.0
        ),
    )
    vision_ram = max(0.0, float(getattr(cfg, "vision_ram_gb", 0.0) or 0.0))
    kv_ram = max(0.0, float(getattr(cfg, "kv_ram_gb", 0.0) or 0.0))
    recurrent_ram = max(
        0.0, float(getattr(cfg, "recurrent_state_ram_gb", 0.0) or 0.0)
    )
    runtime_ram = max(
        0.0, float(getattr(cfg, "runtime_ram_overhead_gb", 0.0) or 0.0)
    )
    compute_ram = max(0.0, float(getattr(cfg, "compute_ram_gb", 0.0) or 0.0))
    prompt_cache_ram = max(
        0.0, float(getattr(cfg, "prompt_cache_ram_gb", 0.0) or 0.0)
    )
    disk_backed = max(0.0, float(getattr(cfg, "moe_disk_backed_gb", 0.0) or 0.0))

    total_vram_used = (
        model_vram
        + moe_cache_vram
        + vision_vram
        + draft_vram
        + draft_kv_vram
        + lora_vram
        + kv_vram
        + recurrent_vram
        + runtime_vram
        + compute_vram
        + batch_vram
    )
    total_ram_used = (
        model_ram
        + moe_cache_ram
        + mapped_resident
        + vision_ram
        + kv_ram
        + recurrent_ram
        + runtime_ram
        + compute_ram
        + prompt_cache_ram
    )

    free_vram = (
        max(0.0, float(getattr(system, "free_vram_gb", 0.0) or 0.0))
        if system is not None
        else 0.0
    )
    total_vram_hw = (
        max(0.0, float(getattr(system, "total_vram_gb", 0.0) or 0.0))
        if system is not None
        else 0.0
    )
    free_ram = (
        max(0.0, float(getattr(system, "free_ram_gb", 0.0) or 0.0))
        if system is not None
        else 0.0
    )
    total_ram_hw = (
        max(0.0, float(getattr(system, "total_ram_gb", 0.0) or 0.0))
        if system is not None
        else 0.0
    )
    unified = bool(getattr(cfg, "unified_memory", False))
    r = lambda x: round(float(x), 3)  # noqa: E731
    unified_cap = min(free_ram, free_vram) if (free_ram > 0 and free_vram > 0) else max(free_ram, free_vram)
    return {
        "unified_memory": unified,
        "vram": {
            "model_gb": r(model_vram),
            "kv_gb": r(kv_vram),
            "recurrent_gb": r(recurrent_vram),
            "moe_cache_gb": r(moe_cache_vram),
            "vision_gb": r(vision_vram),
            "draft_gb": r(draft_vram),
            "draft_kv_gb": r(draft_kv_vram),
            "lora_gb": r(lora_vram),
            "compute_gb": r(compute_vram + runtime_vram + batch_vram),
            "total_used_gb": r(total_vram_used),
            "free_capacity_gb": r(free_vram),
            "hardware_total_gb": r(total_vram_hw),
            "headroom_gb": r(free_vram - total_vram_used),
            "overflow": bool(free_vram > 0 and total_vram_used > free_vram),
        },
        "ram": {
            "model_gb": r(model_ram),
            "lazy_resident_gb": r(mapped_resident),
            "lazy_virtual_gb": r(mapped_virtual),
            "kv_gb": r(kv_ram),
            "recurrent_gb": r(recurrent_ram),
            "moe_cache_gb": r(moe_cache_ram),
            "prompt_cache_gb": r(prompt_cache_ram),
            "vision_gb": r(vision_ram),
            "compute_gb": r(compute_ram + runtime_ram),
            "total_used_gb": r(total_ram_used),
            "free_capacity_gb": r(free_ram),
            "hardware_total_gb": r(total_ram_hw),
            "headroom_gb": r(free_ram - total_ram_used),
            "overflow": bool(free_ram > 0 and total_ram_used > free_ram),
        },
        "unified_total_used_gb": r(total_vram_used + total_ram_used),
        "unified_capacity_gb": r(unified_cap),
        "disk_backed_moe_gb": r(disk_backed),
    }


def _mmproj_projector_type(model: ModelEntry) -> str:
    """Return the attached mmproj's ``clip.projector_type`` (lower case)."""
    if model.mmproj is None:
        return ""
    try:
        from scanner import read_gguf_metadata

        metadata = read_gguf_metadata(Path(model.mmproj)) or {}
    except Exception:
        return ""
    for key in ("clip.projector_type", "clip.vision.projector_type"):
        value = str(metadata.get(key) or "").strip().lower()
        if value:
            return value
    return ""


def _metadata_build_floor_reason(model: ModelEntry, binary: str) -> str:
    """Refuse decision types, tokenizers and projectors the build predates."""
    metadata = model.metadata or {}
    floors: List[Tuple[int, str, str]] = []
    arch = str(metadata.get("general.architecture", "") or "").strip().lower()
    if arch in _ARCH_MIN_BUILD:
        build, pr = _ARCH_MIN_BUILD[arch]
        floors.append((build, pr, f"architecture '{arch}'"))
    if arch == "apertus":
        try:
            vocab_out = int(metadata.get("apertus.vocab_size_out") or 0)
        except (TypeError, ValueError):
            vocab_out = 0
        if vocab_out > 0:
            floors.append(
                (
                    _MIN_APERTUS_V15_BUILD,
                    "PR #32880",
                    "Apertus v1.5 output vocabulary (apertus.vocab_size_out)",
                )
            )
    if arch == "glm5next" and not _runtime_has_required_markers(binary, ["glm5next"]):
        return (
            f"{model.name} uses the pre-mainline 'glm5next' architecture from "
            "unmerged PR #27752, which mainline llama.cpp does not load. "
            "Mainline b11279+ (PR #27773) loads GLM-5.3-Flash as architecture "
            "'glm5-next' (with hyphen); use a mainline 'glm5-next' GGUF or a "
            "matching PR #27752 fork build."
        )
    if arch == "glm5-next" and model.has_embedded_mtp:
        floors.append(
            (
                _MIN_GLM5_NEXT_MTP_BUILD,
                "PR #29928",
                "GLM-5.3-Flash (glm5-next) embedded MTP block",
            )
        )
    if arch == "mellum" and model.has_embedded_mtp:
        floors.append(
            (
                _MIN_MELLUM_MTP_BUILD,
                "PR #30612",
                "Mellum 2.1 embedded MTP block",
            )
        )
    if arch == "nemochonk" and model.has_embedded_mtp:
        floors.append(
            (
                _MIN_NEMOCHONK_MTP_BUILD,
                "PR #35052",
                "Mistral 5 NemoChonk built-in MTP block",
            )
        )
    decision = decision_model_type(model)
    if decision in _DECISION_TYPE_MIN_BUILD:
        build, pr = _DECISION_TYPE_MIN_BUILD[decision]
        floors.append((build, pr, f"decision type '{decision}'"))
    tokenizer = str(metadata.get("tokenizer.ggml.model", "") or "").strip().lower()
    if tokenizer in _TOKENIZER_MODEL_MIN_BUILD:
        build, pr = _TOKENIZER_MODEL_MIN_BUILD[tokenizer]
        floors.append((build, pr, f"tokenizer '{tokenizer}'"))
    tokenizer_pre = str(metadata.get("tokenizer.ggml.pre", "") or "").strip().lower()
    if tokenizer_pre in _TOKENIZER_PRE_MIN_BUILD:
        build, pr = _TOKENIZER_PRE_MIN_BUILD[tokenizer_pre]
        floors.append((build, pr, f"pre-tokenizer '{tokenizer_pre}'"))
    if _is_dense_qwen4exp(metadata):
        floors.append(
            (
                _MIN_QWEN4_BUILD,
                "PR #33626",
                "dense Qwen4 (qwen4exp, n_expert=0) FFN loader",
            )
        )
    projector = _mmproj_projector_type(model)
    if projector in _MMPROJ_PROJECTOR_MIN_BUILD:
        build, pr = _MMPROJ_PROJECTOR_MIN_BUILD[projector]
        floors.append((build, pr, f"multimodal projector '{projector}'"))
    if not floors:
        return ""
    detected = probe_binary_build_number(binary)
    if detected is None:
        return ""
    for build, pr, what in floors:
        if detected < build:
            return (
                f"{model.name} needs llama.cpp b{build}+ for its {what} "
                f"({pr}); the selected binary reports b{detected}."
            )
    return ""


#: b11418 (PR #29969) reads images for Clef. ggml-org re-converted the Clef
#: GGUFs on 2026-10-05 so their ``tokenizer.chat_template.systemone`` has an
#: image slot; the earlier conversions render no media marker, and b11538
#: answers every image request with HTTP 500 "unexpected layout of the
#: decision prompt". Older builds load the mmproj but ignore the images.
_MIN_CLEF_VISION_BUILD = 11418
#: Physical batch of the draft context for external DFlash/DSpark-family
#: drafters (DFlash, DFlash2, DSpark, LiLiCorr) and standalone MTP heads
#: (``--spec-draft-n-ubatch``, b11629+). Live-verified on b13435 HIP with
#: DeepSeek-V4.1-Flash + dspark-DeepSeek-V4.1-Flash-1214-Q8_0: shrinks draft
#: compute buffers from 5,978 MiB to 93 MiB (64x) while preserving 75–79%
#: code draft acceptance. Plain sibling drafters keep the target's -ub because
#: they process the whole prompt themselves; EAGLE-3 stays unmeasured.
_SMALL_DRAFT_UBATCH_TYPES = frozenset({"dflash", "dspark", "mtp"})
_DRAFT_CONTEXT_UBATCH = 64
#: NVIDIA LiLiCorr drafters: added in b11641 (PR #30506), lattice walk and
#: n_tokens condition fixed in b11668 (PR #30520).
_MIN_LILICORR_BUILD = 11668
#: Inkling 2 / Inkling 2 Mini DSpark drafters with ``dflash.has_markov_context``:
#: added in b12720 (PR #32218).
_MIN_INKLING2_DSPARK_BUILD = 12720
#: Inkling 2 Mini DFlash2 drafters with ``dflash.selector_softcap_after_correction``:
#: added in b12785 (PR #33073).
_MIN_INKLING2_DFLASH2_BUILD = 12785
_MIN_SPARK25_DSPARK_BUILD = 13178
#: Qwen4-35B-A3B DFlash2 drafts (RadixArk / incoai) declare
#: ``dflash.target_feature_tap = "attn_input"`` (PR #33695, b13382), tapping
#: mixed attention inputs via ``llama_set_embeddings_layer_inp_attn`` instead
#: of hyper-connection residual means. Older builds ignore the key and suffer
#: severely degraded acceptance (~24%).
_MIN_QWEN4_DFLASH_ATTN_TAP_BUILD = 13382
#: Multi-stream DFlash drafters (e.g. KRAFTON Raon-1 Mini, 4 mHC streams ->
#: ``dflash.target_hidden_size = 10240`` vs ``dflash.embedding_length = 2560``)
#: widen ``fc.weight`` to ``n_target_layers * target_hidden_size``. Mainline
#: ``src/models/dflash.cpp`` (verified through b13581) does not read
#: ``target_hidden_size`` and aborts in ``check_tensor_dims`` on
#: ``fc.weight`` (expected 12800, got 51200). Lift once upstream reads
#: ``dflash.target_hidden_size`` in ``dflash.cpp``.
_DFLASH_TARGET_HIDDEN_SIZE_VERIFIED_BUILD = 13710


def _ple_shard_block_reason(model: ModelEntry, binary: str) -> str:
    """Validate external PLE shard pairing (``--ple``) and missing split PLE shards."""
    from scanner import _model_declares_read_lazy_table

    ple_shard = getattr(model, "ple_shard", None)
    if ple_shard is not None:
        caps = probe_runtime_capabilities(binary)
        detected = caps.build_number if caps.probed else probe_binary_build_number(binary)
        supports_ple = (
            ("--ple" in caps.supported_flags or "--shard" in caps.supported_flags)
            if caps.probed and caps.supported_flags
            else (
                detected is None
                or detected >= _MIN_PLE_SHARD_BUILD
                or _runtime_has_required_markers(binary, ["LLAMA_ARG_SHARD"])
            )
        )
        if not supports_ple:
            ver_tag = f"b{detected}" if detected is not None else "this build"
            return (
                f"{model.name} pairs external PLE/n-gram shard '{ple_shard.name}' "
                f"via --ple, which {ver_tag} does not support. Use llama.cpp "
                f"b{_MIN_PLE_SHARD_BUILD}+ (PR #31185) or rename/symlink the shard "
                f"to '{model.name}-00002-of-00002.gguf'."
            )
        return ""

    # Catch split models that declare a PLE table (e.g. ISTA-DASLab Qwen4
    # *-00001-of-00002.gguf) whose second shard is completely missing on disk.
    md = model.metadata or {}
    try:
        split_count = int(md.get("split.count", 0) or 0)
    except (TypeError, ValueError):
        split_count = 0
    if (
        split_count > len(model.part_paths or [model.path])
        and _model_declares_read_lazy_table(md)
        and model.read_lazy_size_bytes == 0
    ):
        return (
            f"{model.name} is shard 1 of {split_count} and is missing its "
            f"per-layer n-gram/engram embedding shard (e.g. '*-engram-Q8_0.gguf' / "
            f"'*-ngram-BF16.gguf' / '*-ngram-Q8_0.gguf' or "
            f"'*-00002-of-{split_count:05d}.gguf'). "
            "Place the shared engram/n-gram GGUF in the same folder (or an "
            "'engram/' / 'ngram/' subfolder) and rescan."
        )
    return ""


def _clef_image_note(model: ModelEntry, binary: str) -> str:
    """Warn when a Clef mmproj cannot take part in decisions."""
    if model.mmproj is None:
        return ""
    if str(model.architecture or "").strip().lower() != "clef":
        return ""
    template = str((model.metadata or {}).get("tokenizer.chat_template.systemone", ""))
    if template and "images" not in template:
        return (
            f"{model.name}: this Clef GGUF predates image input; its systemone "
            "template has no image slot, so image requests fail with HTTP 500 "
            "('unexpected layout of the decision prompt'). Text questions work. "
            "Download the current conversion (ggml-org/Clef-Flash-GGUF, "
            "2026-10-05 or later) for images."
        )
    detected = probe_binary_build_number(binary)
    if detected is not None and detected < _MIN_CLEF_VISION_BUILD:
        return (
            f"{model.name}: llama.cpp b{detected} loads the Clef mmproj but "
            f"ignores images; image input needs b{_MIN_CLEF_VISION_BUILD}+ "
            "(PR #29969)."
        )
    return ""


def _ling3_vl_mrope_block_reason(model: ModelEntry, binary: str) -> str:
    """Refuse M-RoPE BailingMoE3 (Ling-3.0-flash-VL) GGUFs before b11156."""
    metadata = model.metadata or {}
    if str(metadata.get("general.architecture", "")).strip() != "bailingmoe3":
        return ""
    sections = metadata.get("bailingmoe3.rope.dimension_sections")
    if not isinstance(sections, (list, tuple)) or not any(
        isinstance(v, (int, float)) and v > 0 for v in sections
    ):
        return ""
    detected = probe_binary_build_number(binary)
    if detected is None or detected >= _MIN_LING3_VL_BUILD:
        return ""
    return (
        f"{model.name} is a Ling-3.0-flash-VL (M-RoPE bailingmoe3) GGUF. "
        f"llama.cpp b{detected} would load it with plain rope and produce "
        f"wrong output; use b{_MIN_LING3_VL_BUILD}+ (PR #29151)."
    )


def check_model_build(
    model: ModelEntry, binary: str
) -> Tuple[bool, str, Optional[int]]:
    """Reject unimplemented architectures, PrismML Hadamard-folded GGUFs on
    runtimes without the prism loader, ROCmFPX-quantized GGUFs on runtimes
    without the ROCmFP loader, EschaLabs W2 GGUFs on runtimes without the
    Escha loader, latent-MoE Nemotron MTP GGUFs on
    pre-b11025 builds and unsafe b10741-b10748 GGUFs.

    PR #28159 made ``n_layer()`` exclude NextN before the generic per-layer
    arrays were read. Standard GGUFs that store FF/head metadata as arrays of
    ``block_count`` entries then fail during hparam loading because those builds
    expect only the main-layer count. Scalar-metadata Qwen targets remain usable
    with MTP disabled by :func:`prepare_command_for_binary`; array-backed
    targets must use b10749+ (PRs #28173/#28183) or a pre-regression build.
    """
    blocked = _model_runtime_block_reason(model)
    if blocked:
        return False, blocked, None
    prism_block = _prism_hadamard_block_reason(model, binary)
    if prism_block:
        return False, prism_block, None
    ptq1_block = _ptq1_0_block_reason(model, binary)
    if ptq1_block:
        return False, ptq1_block, probe_binary_build_number(binary)
    rocmfpx_block = _rocmfpx_block_reason(model, binary)
    if rocmfpx_block:
        return False, rocmfpx_block, None
    escha_block = _escha_block_reason(model, binary)
    if escha_block:
        return False, escha_block, None
    ling3_vl_block = _ling3_vl_mrope_block_reason(model, binary)
    if ling3_vl_block:
        return False, ling3_vl_block, None
    sensenova_block = _sensenova_legacy_mhc_block_reason(model, binary)
    if sensenova_block:
        return False, sensenova_block, probe_binary_build_number(binary)
    kolibri11_block = _kolibri11_block_reason(model, binary)
    if kolibri11_block:
        return False, kolibri11_block, probe_binary_build_number(binary)
    ple_block = _ple_shard_block_reason(model, binary)
    if ple_block:
        return False, ple_block, probe_binary_build_number(binary)
    floor_block = _metadata_build_floor_reason(model, binary)
    if floor_block:
        return False, floor_block, probe_binary_build_number(binary)
    fork_decision = _FORK_ONLY_DECISION_TYPES.get(decision_model_type(model))
    if fork_decision:
        return (
            True,
            f"{model.name} uses the fork-only decision type "
            f"'{decision_model_type(model)}'; mainline llama.cpp answers "
            "'unsupported decision model type'. It needs the converter's fork, "
            f"{fork_decision}. The mainline format is 'vllm-decision2' "
            "(b11571+, PR #30378).",
            probe_binary_build_number(binary),
        )
    clef_note = _clef_image_note(model, binary)
    if clef_note:
        return True, clef_note, probe_binary_build_number(binary)
    if not model.has_embedded_mtp:
        return True, "", None

    detected = probe_binary_build_number(binary)
    latent_block = _nemotron_latent_mtp_block_reason(model, detected)
    if latent_block:
        return False, latent_block, detected
    qwen4exp_block = _qwen4exp_mtp_block_reason(model, detected)
    if qwen4exp_block:
        return False, qwen4exp_block, detected
    raon_mtp_block = _raon1nano_mtp_block_reason(model, binary, detected)
    if raon_mtp_block:
        return False, raon_mtp_block, detected
    if qwen4exp_mtp_draft_unusable(model):
        return (
            True,
            f"{model.name}: the embedded qwen4exp MTP head is not used. "
            "llama.cpp aborts with GGML_ASSERT(buffer) while the draft-mtp "
            "context is initialised (reproduced on "
            f"b{_QWEN4EXP_MTP_HEAD_VERIFIED_BUILD} HIP and Vulkan); the model "
            "runs without MTP and n-gram speculation stays available.",
            detected,
        )
    if embedded_mtp_draft_unusable(model):
        arch_name = str(model.architecture or "").strip().lower()
        return (
            True,
            f"{model.name}: embedded {arch_name} NextN/MTP tensors are skipped "
            "by llama.cpp (no LLM_GRAPH_TYPE_DECODER_MTP graph; passing "
            "--spec-type draft-mtp fails with invalid unordered_map<K, T> key). "
            "The model runs without draft-mtp.",
            detected,
        )
    if (
        detected is None
        or detected < _BROKEN_NEXTN_BUILD_START
        or detected >= _FIXED_NEXTN_BUILD
    ):
        return True, "", detected

    metadata = model.metadata or {}
    arch = str(metadata.get("general.architecture", "") or "").strip()
    if not arch:
        return True, "", detected
    try:
        block_count = int(metadata.get(f"{arch}.block_count", 0) or 0)
        nextn_count = int(metadata.get(f"{arch}.nextn_predict_layers", 0) or 0)
    except (TypeError, ValueError):
        return True, "", detected
    main_count = block_count - nextn_count
    if block_count <= 0 or nextn_count <= 0 or main_count < 0:
        return True, "", detected

    for suffix in (
        "feed_forward_length",
        "attention.head_count",
        "attention.head_count_kv",
    ):
        key = f"{arch}.{suffix}"
        value = metadata.get(key)
        if isinstance(value, list) and len(value) != main_count:
            return (
                False,
                f"{model.name} cannot load on llama.cpp b{detected}: its "
                f"{key} array has {len(value)} entries while that regressed "
                f"runtime expects {main_count}. Use b{_FIXED_NEXTN_BUILD}+ or "
                f"b{_BROKEN_NEXTN_BUILD_START - 1} and earlier (upstream PRs "
                "#28159/#28173).",
                detected,
            )
    return True, "", detected


def _profile_draft_p_min(profile: ModelProfile) -> float:
    """Return the profile's ``draft_p_min`` with an explicit ``0.0`` honoured.

    ``float(value or 0.75)`` used to turn a deliberate ``draft_p_min: 0.0``
    (Nemotron 3.5 DSpark heads without a confidence head, the Agnes-3.0-Flash
    in-file MTP head that its model card measured at p-min 0) back into the
    0.75 confidence gate. Only a missing, unparsable or out-of-range value
    falls back to 0.75 now.
    """
    try:
        value = float(getattr(profile, "draft_p_min", 0.75))
    except (TypeError, ValueError):
        return 0.75
    if not 0.0 <= value <= 1.0:
        return 0.75
    return value


def _metadata_bool(md: Dict[str, Any], key: str, default: bool) -> bool:
    raw = md.get(key)
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return bool(raw)
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in {"true", "1", "yes", "on"}:
            return True
        if low in {"false", "0", "no", "off"}:
            return False
    return default


def dspark_lacks_confidence_head(draft_model: Optional[ModelEntry]) -> bool:
    """True when a DSpark drafter explicitly declares no confidence head.

    Upstream ``common/speculative.cpp`` throws
    ``DSpark draft has no confidence head: please set --spec-draft-p-min 0``
    whenever ``--spec-draft-p-min > 0`` and ``dflash.has_confidence_head`` is
    false (for example both official ``dspark-Inkling-2-Mini-*.gguf`` files).
    """
    if draft_model is None or getattr(draft_model, "drafter_spec_type", None) != "dspark":
        return False
    md = draft_model.metadata or {}
    if md.get("dflash.has_confidence_head") is None:
        return False
    return not _metadata_bool(md, "dflash.has_confidence_head", True)


def resolve_draft_p_min(
    profile: ModelProfile,
    draft_model: Optional[ModelEntry] = None,
) -> float:
    """Resolve effective ``--spec-draft-p-min`` for *profile* and *draft_model*.

    Forces ``0.0`` for DFlash2 / LiLiCoRR drafters (their candidate selector
    performs its own lattice pruning) and for DSpark drafters whose GGUF sets
    ``dflash.has_confidence_head = false`` so llama-server never disables
    speculative decoding during model load.
    """
    if draft_model is not None and (
        draft_model.is_dflash2_drafter
        or draft_model.is_lilicorr_drafter
        or dspark_lacks_confidence_head(draft_model)
    ):
        return 0.0
    return _profile_draft_p_min(profile)


def resolve_draft_n_max(
    profile: ModelProfile,
    draft_model: Optional[ModelEntry] = None,
    forced: Optional[int] = None,
) -> int:
    """Resolve an effective speculative depth from override/model/profile.

    DFlash checkpoints train a fixed noise block.  llama.cpp's documented
    value is one less than ``dflash.block_size`` because the block includes
    the anchor token (for Qwen3.8 DFlash2: 8 -> ``n-max 7``).  Falling back to
    Qwen3.8's generic MTP profile value of 2 both wastes the DFlash2 head and
    hits known early-PR loader paths.  DSpark checkpoints cap at
    ``block_size`` when ``dflash.sample_from_anchor`` is true or
    ``block_size - 1`` otherwise (``common/speculative.cpp``); anchorless
    Markov heads without a confidence head (e.g. Inkling-2-Mini) default to 3
    when the profile left ``draft_max`` at the generic fallback of 16.
    Explicit Expert/benchmark overrides remain authoritative.
    """
    if forced is not None and int(forced) > 0:
        return max(1, int(forced))
    if draft_model is not None and draft_model.drafter_spec_type == "dflash":
        try:
            block_size = int(
                (draft_model.metadata or {}).get("dflash.block_size", 0) or 0
            )
        except (TypeError, ValueError):
            block_size = 0
        if block_size > 1:
            return block_size - 1
    if draft_model is not None and draft_model.drafter_spec_type == "dspark":
        md = draft_model.metadata or {}
        base = max(1, int(getattr(profile, "draft_max", 0) or 2))
        sample_from_anchor = _metadata_bool(md, "dflash.sample_from_anchor", False)
        has_markov = _metadata_bool(md, "dflash.has_markov_context", False)
        if base == 16 and has_markov and (
            dspark_lacks_confidence_head(draft_model) or not sample_from_anchor
        ):
            base = 3
        try:
            block_size = int(md.get("dflash.block_size", 0) or 0)
        except (TypeError, ValueError):
            block_size = 0
        if block_size > 1:
            cap = block_size if sample_from_anchor else (block_size - 1)
            return max(1, min(base, cap))
        return base
    return max(1, int(getattr(profile, "draft_max", 0) or 2))


# Root tensors llama.cpp creates as optional (``TENSOR_NOT_REQUIRED`` or a
# tied fallback), so a standalone MTP sidecar may legitimately omit them.
_OPTIONAL_ROOT_TENSORS = frozenset({"output.weight", "rope_freqs.weight"})


def _entry_root_tensors(entry: ModelEntry) -> Optional[Set[str]]:
    """Return every root tensor name of *entry* across all of its shards.

    ``None`` means the header could not be scanned, in which case callers must
    not veto anything. Split GGUFs keep their root tensors in arbitrary
    shards (Qwen3.8 Flash Next's first shard carries metadata only), so every
    part header is combined; only the small header section is read.
    """
    metadata = entry.metadata or {}
    names: Set[str] = set()
    complete = bool(metadata.get("__tensor_scan_complete__"))
    roots = metadata.get("__root_tensors__")
    if isinstance(roots, (list, tuple)):
        names.update(str(name) for name in roots)
    elif not complete:
        return None
    parts = [Path(part) for part in (entry.part_paths or []) if part]
    for part in parts:
        try:
            if part.resolve(strict=False) == Path(entry.path).resolve(strict=False):
                continue
        except (OSError, RuntimeError):
            if part == entry.path:
                continue
        try:
            from scanner import read_gguf_metadata

            part_md = read_gguf_metadata(part)
        except Exception:
            return None
        part_roots = part_md.get("__root_tensors__")
        if not isinstance(part_roots, (list, tuple)) or not part_md.get(
            "__tensor_scan_complete__"
        ):
            return None
        names.update(str(name) for name in part_roots)
        complete = True
    return names if complete else None


def _is_mtp_style_sidecar(draft_model: ModelEntry) -> bool:
    """True for a separate NextN/MTP head file, however it was converted.

    Assistant-architecture heads report ``drafter_spec_type == "mtp"``.
    Community sidecars that keep the target's architecture (Qwen3.8 Flash
    Next ``mtp-*.gguf``) are paired as plain ``-md`` siblings by filename, so
    detect them through their own ``<arch>.nextn_predict_layers`` metadata.
    """
    if draft_model.drafter_spec_type == "mtp":
        return True
    metadata = draft_model.metadata or {}
    arch = str(draft_model.architecture or "").strip()
    try:
        nextn = int(metadata.get(f"{arch}.nextn_predict_layers", 0) or 0)
    except (TypeError, ValueError):
        nextn = 0
    return nextn > 0


def mtp_sidecar_missing_root_tensors(
    target: Optional[ModelEntry], draft_model: Optional[ModelEntry]
) -> List[str]:
    """Return target root tensors a same-architecture MTP sidecar lacks.

    Mainline llama.cpp loads ``-md`` MTP heads with the target's architecture
    loader (there is no separate "head only" loader), so an all-NextN sidecar
    must still carry ``token_embd``, ``output_norm`` and every other required
    root tensor of the family, e.g. Qwen3.8 Flash Next's ``output_hc_norm``.
    Community "shared"/"embedding-free" sidecars omit them and abort at
    ``check_tensor_dims`` after the full target has already been loaded.
    An empty list means "no evidence of incompatibility".
    """
    if target is None or draft_model is None:
        return []
    if not _is_mtp_style_sidecar(draft_model):
        return []
    draft_arch = str(draft_model.architecture or "").strip().lower()
    target_arch = str(target.architecture or "").strip().lower()
    if not draft_arch or draft_arch != target_arch:
        return []
    draft_roots = _entry_root_tensors(draft_model)
    target_roots = _entry_root_tensors(target)
    if draft_roots is None or target_roots is None or not target_roots:
        return []
    required = {name for name in target_roots if name not in _OPTIONAL_ROOT_TENSORS}
    return sorted(required - draft_roots)


def is_gemma_backbone_dflash(draft_model: Optional[ModelEntry]) -> bool:
    """True for a DFlash/DSpark sidecar converted from a Gemma 4 backbone."""
    if draft_model is None:
        return False
    metadata = draft_model.metadata or {}
    if str(metadata.get("general.architecture", "")).strip().lower() != "dflash":
        return False
    act = str(metadata.get("dflash.hidden_activation", "") or "").strip().lower()
    return act in {"gelu", "gelu_pytorch_tanh"} or bool(
        metadata.get("dflash.embedding_scale")
    )


def is_mellum_mtp_sidecar(draft_model: Optional[ModelEntry]) -> bool:
    """True for a separate JetBrains Mellum 2.1 NextN/MTP head (``-md``)."""
    if draft_model is None:
        return False
    arch = str(draft_model.architecture or "").strip().lower()
    if arch != "mellum" or not _is_mtp_style_sidecar(draft_model):
        return False
    return (draft_model.metadata or {}).get("__mtp_scan__") != "absent"


def is_mimo2_mtp_sidecar(draft_model: Optional[ModelEntry]) -> bool:
    """True for a separate MiMo-V2 NextN/MTP head used as ``-md`` draft."""
    if draft_model is None:
        return False
    arch = str(draft_model.architecture or "").strip().lower()
    if arch != "mimo2" or not _is_mtp_style_sidecar(draft_model):
        return False
    # A stale nextn key over a scan-proven trunk-only file is no MTP head.
    return (draft_model.metadata or {}).get("__mtp_scan__") != "absent"


def is_qwen4exp_mtp_sidecar(draft_model: Optional[ModelEntry]) -> bool:
    """True for a separate Qwen3.8 Flash Next NextN/MTP head (``-md``)."""
    if draft_model is None:
        return False
    arch = str(draft_model.architecture or "").strip().lower()
    if arch != "qwen4exp" or not _is_mtp_style_sidecar(draft_model):
        return False
    # A stale nextn key over a scan-proven trunk-only file is no MTP head.
    return (draft_model.metadata or {}).get("__mtp_scan__") != "absent"


def check_draft_model_build(
    draft_model: Optional[ModelEntry],
    binary: str,
    target: Optional[ModelEntry] = None,
) -> Tuple[bool, str, Optional[int]]:
    """Preflight draft formats whose support is not visible in ``--help``.

    b10741-b10748 contain an upstream NextN loader regression that aborts on
    standalone MTP heads. DFlash2 also intentionally reuses the ``dflash``
    architecture and ``draft-dflash`` enum, so pre-b10658 stock builds
    advertise the right CLI while instantiating the older 58-tensor graph.
    Reject either known-incompatible runtime before it can crash; retain the
    existing warning-only behavior for wrappers whose version cannot be read.

    When *target* is given, a same-architecture MTP sidecar is additionally
    checked for the root tensors the architecture loader requires. An
    EschaLabs W2 target on a runtime without the Escha loader is left to
    :func:`check_model_build`, which names the fork it needs; on an Escha
    runtime the head only has to carry what the fork's loader requires.
    """
    if draft_model is None:
        return True, "", None

    if target is not None and _escha_block_reason(target, binary):
        return True, "", None
    missing = mtp_sidecar_missing_root_tensors(target, draft_model)
    escha_runtime = bool(missing) and runtime_has_escha_loader(binary)
    if escha_runtime:
        missing = _escha_runtime_missing_root_tensors(draft_model, missing)
    if is_qwen4exp_mtp_sidecar(draft_model):
        qwen4exp_head_build = probe_binary_build_number(binary)
        if qwen4exp_head_build is not None:
            if qwen4exp_head_build < _MIN_QWEN4EXP_MTP_BUILD:
                why = (
                    f"b{qwen4exp_head_build} has no qwen4exp MTP graph "
                    f"(added in b{_MIN_QWEN4EXP_MTP_BUILD}, PR #29761) and "
                    "aborts while loading the head"
                )
            else:
                why = (
                    f"b{qwen4exp_head_build} loads the head through its "
                    "MTP-only mode but aborts with GGML_ASSERT(buffer) while "
                    "the draft-mtp context is initialised (reproduced on "
                    f"b{_QWEN4EXP_MTP_HEAD_VERIFIED_BUILD} HIP and Vulkan)"
                )
            return (
                False,
                "The separate Qwen3.8 Flash Next MTP head "
                f"{draft_model.path.name} cannot be used: {why}. Use a "
                "Qwen3.8 Flash Next GGUF with the MTP block embedded "
                f"(llama.cpp b{_MIN_QWEN4EXP_MTP_BUILD}+) or n-gram "
                "speculation instead.",
                qwen4exp_head_build,
            )
    if missing:
        shown = ", ".join(missing[:6]) + (" …" if len(missing) > 6 else "")
        runtime_name = "the Escha fork of" if escha_runtime else "mainline"
        return (
            False,
            f"The MTP sidecar {draft_model.path.name} cannot load on "
            f"{runtime_name} llama.cpp: it lacks {shown}. llama-server loads a standalone MTP "
            f"head with the full {draft_model.architecture} loader, so the "
            "sidecar must carry the same root tensors as the target model "
            "(only output.weight may be omitted). Re-convert the head with a "
            "current converter or use n-gram speculation instead.",
            None,
        )

    if is_mellum_mtp_sidecar(draft_model):
        detected = probe_binary_build_number(binary)
        if detected is not None and detected < _MIN_MELLUM_MTP_BUILD:
            return (
                False,
                f"The Mellum 2.1 MTP head {draft_model.path.name} needs "
                f"llama.cpp b{_MIN_MELLUM_MTP_BUILD}+ (PR #30612); "
                f"b{detected} has no Mellum MTP graph. Update llama.cpp "
                "or use n-gram speculation instead.",
                detected,
            )

    if draft_model.drafter_spec_type == "mtp":
        detected = probe_binary_build_number(binary)
        if (
            detected is not None
            and _BROKEN_NEXTN_BUILD_START <= detected < _FIXED_NEXTN_BUILD
        ):
            return (
                False,
                "This MTP draft head cannot load on llama.cpp "
                f"b{detected}: b{_BROKEN_NEXTN_BUILD_START}-b{_FIXED_NEXTN_BUILD - 1} "
                "contain the upstream NextN loader regression from PR #28159. "
                f"Use b{_FIXED_NEXTN_BUILD}+ or b{_BROKEN_NEXTN_BUILD_START - 1} "
                "and earlier.",
                detected,
            )

    if draft_model.is_lilicorr_drafter:
        detected = probe_binary_build_number(binary)
        if detected is not None and detected < _MIN_LILICORR_BUILD:
            return (
                False,
                f"The LiLiCorr draft {draft_model.path.name} needs llama.cpp "
                f"b{_MIN_LILICORR_BUILD}+: b11641 (PR #30506) added the "
                "lilicorr drafter and b11668 fixed its lattice walk; "
                f"b{detected} cannot use it. Update llama.cpp or use n-gram "
                "speculation instead.",
                detected,
            )

    draft_md = draft_model.metadata or {}
    if draft_model.architecture.lower().strip() == "dflash":
        if bool(draft_md.get("dflash.has_markov_context")):
            detected = probe_binary_build_number(binary)
            if detected is not None and detected < _MIN_INKLING2_DSPARK_BUILD:
                return (
                    False,
                    f"The Inkling 2 DSpark draft {draft_model.path.name} needs "
                    f"llama.cpp b{_MIN_INKLING2_DSPARK_BUILD}+ (PR #32218); "
                    f"b{detected} lacks dflash.has_markov_context support. "
                    "Update llama.cpp or disable the external drafter.",
                    detected,
                )
        if bool(draft_md.get("dflash.selector_softcap_after_correction")):
            detected = probe_binary_build_number(binary)
            if detected is not None and detected < _MIN_INKLING2_DFLASH2_BUILD:
                return (
                    False,
                    f"The Inkling 2 Mini DFlash2 draft {draft_model.path.name} "
                    f"needs llama.cpp b{_MIN_INKLING2_DFLASH2_BUILD}+ "
                    f"(PR #33073); b{detected} lacks post-correction softcap "
                    "support. Update llama.cpp or disable the external drafter.",
                    detected,
                )
        if "fc_norm.weight" in (draft_md.get("__root_tensors__") or ()):
            detected = probe_binary_build_number(binary)
            if detected is not None and detected < _MIN_SPARK25_DSPARK_BUILD:
                return (
                    False,
                    f"The Spark 2.5 / X2.6 DSpark draft {draft_model.path.name} "
                    f"needs llama.cpp b{_MIN_SPARK25_DSPARK_BUILD}+ "
                    f"(PR #34316); b{detected} lacks fc_norm support. "
                    "Update llama.cpp or disable the external drafter.",
                    detected,
                )
        dflash_feature_tap = str(
            draft_md.get("dflash.target_feature_tap") or ""
        ).strip().lower()
        if dflash_feature_tap == "attn_input":
            detected = probe_binary_build_number(binary)
            if detected is not None and detected < _MIN_QWEN4_DFLASH_ATTN_TAP_BUILD:
                return (
                    False,
                    f"The Qwen4 DFlash2 draft {draft_model.path.name} requires "
                    f"dflash.target_feature_tap='attn_input' (llama.cpp "
                    f"b{_MIN_QWEN4_DFLASH_ATTN_TAP_BUILD}+, PR #33695); "
                    f"b{detected} taps hyper-connection means instead. "
                    "Update llama.cpp or disable the external drafter.",
                    detected,
                )
        try:
            dflash_target_hidden = int(draft_md.get("dflash.target_hidden_size") or 0)
            dflash_embd = int(draft_md.get("dflash.embedding_length") or 0)
        except (TypeError, ValueError):
            dflash_target_hidden = 0
            dflash_embd = 0
        if (
            dflash_target_hidden > 0
            and dflash_embd > 0
            and dflash_target_hidden != dflash_embd
            and not _runtime_has_required_markers(
                binary, ["dflash 'target_hidden_size' must be positive"]
            )
        ):
            detected = probe_binary_build_number(binary)
            if detected is not None:
                return (
                    False,
                    f"The DFlash draft {draft_model.path.name} expects a multi-stream "
                    f"target projection (dflash.target_hidden_size={dflash_target_hidden} "
                    f"vs embedding_length={dflash_embd}). Mainline llama.cpp "
                    f"(reproduced through b{_DFLASH_TARGET_HIDDEN_SIZE_VERIFIED_BUILD} "
                    "HIP and Vulkan) ignores target_hidden_size in dflash.cpp and "
                    "aborts with a fc.weight shape mismatch. Run the target model "
                    "without this draft or use a fork that supports multi-stream "
                    "DFlash target_hidden_size (e.g. krafton-ai/llama.cpp).",
                    detected,
                )

    # Guard against DFlash drafts declaring a custom decoder architecture
    # (e.g. dflash.decoder_arch = "laguna" in laguna-s-2.1-DFlash-Q4_K_M.gguf,
    # which adds per-layer attn_gate and enc.aux_norm -> 76 vs 69 tensors).
    # Mainline llama.cpp through b13044 lacks dflash.decoder_arch handling and
    # aborts with done_getting_tensors: wrong number of tensors after loading
    # the entire target model.
    if draft_model.drafter_spec_type in {"dflash", "dspark"}:
        draft_md_da = draft_model.metadata or {}
        dflash_decoder_arch = str(
            draft_md_da.get("dflash.decoder_arch") or ""
        ).strip().lower()
        if (
            dflash_decoder_arch
            and dflash_decoder_arch not in {"dflash", "qwen", "qwen3", "qwen35", "default"}
            and not _runtime_has_required_markers(binary, ["decoder_arch"])
        ):
            detected_da = probe_binary_build_number(binary)
            if detected_da is not None:
                return (
                    False,
                    f"The DFlash draft {draft_model.path.name} requires custom "
                    f"decoder architecture dflash.decoder_arch='{dflash_decoder_arch}' "
                    "(e.g. extra attn_gate / enc.aux_norm tensors). The selected "
                    f"llama.cpp build (b{detected_da}) lacks decoder_arch support "
                    "and fails with 'wrong number of tensors'. Run without this "
                    "draft or use a build that supports it.",
                    detected_da,
                )

    # Guard against DFlash/DSpark/EAGLE-3 drafts whose target_layers metadata
    # references layer IDs outside the target model's [0, n_layer] range
    # (for example sentinel 1000 in SenseNova-Loop-9B-DFlash2-Q8_0.gguf against
    # n_layer=56). llama_context::set_embeddings_layer_inp asserts
    # lid <= model.hparams.n_layer() and aborts with 0xC0000409 (SIGABRT).
    if target is not None and draft_model.drafter_spec_type in {
        "dflash",
        "dspark",
        "eagle3",
    }:
        draft_md_tl = draft_model.metadata or {}
        draft_arch_tl = str(draft_md_tl.get("general.architecture") or "").strip()
        raw_layers = (
            draft_md_tl.get(f"{draft_arch_tl}.target_layers")
            or draft_md_tl.get("dflash.target_layers")
            or draft_md_tl.get("eagle3.target_layers")
        )
        if isinstance(raw_layers, (list, tuple)) and raw_layers:
            tgt_md = target.metadata or {}
            tgt_arch = str(
                target.architecture or tgt_md.get("general.architecture") or ""
            ).strip()
            try:
                tgt_blocks = int(tgt_md.get(f"{tgt_arch}.block_count") or target.n_layers or 0)
                tgt_nextn = int(tgt_md.get(f"{tgt_arch}.nextn_predict_layers") or 0)
            except (TypeError, ValueError):
                tgt_blocks, tgt_nextn = 0, 0
            tgt_n_layer = tgt_blocks - max(0, tgt_nextn) if tgt_blocks > 0 else 0
            if tgt_n_layer > 0:
                bad_ids = []
                for lid in raw_layers:
                    try:
                        lid_i = int(lid)
                    except (TypeError, ValueError):
                        continue
                    if lid_i < 0 or lid_i > tgt_n_layer:
                        bad_ids.append(lid_i)
                if bad_ids:
                    return (
                        False,
                        f"The {draft_model.drafter_spec_type} draft "
                        f"{draft_model.path.name} requests target layer index(es) "
                        f"{bad_ids}, outside {target.name}'s valid range "
                        f"[0, {tgt_n_layer}]. llama.cpp aborts with "
                        "GGML_ASSERT(lid <= model.hparams.n_layer()) during "
                        "context init. Run without this draft (or use embedded "
                        "MTP when available).",
                        probe_binary_build_number(binary),
                    )

    if is_gemma_backbone_dflash(draft_model):
        detected = probe_binary_build_number(binary)
        if detected is not None and detected < _MIN_GEMMA_DFLASH_BUILD:
            return (
                False,
                f"The Gemma 4 {draft_model.drafter_spec_type or 'DFlash'} draft "
                f"{draft_model.path.name} needs llama.cpp "
                f"b{_MIN_GEMMA_DFLASH_BUILD}+ (PR #29226); b{detected} only "
                "builds Qwen-style DFlash/DSpark graphs. Update llama.cpp or "
                "use the Gemma MTP assistant / n-gram speculation instead.",
                detected,
            )

    if is_mimo2_mtp_sidecar(draft_model):
        detected = probe_binary_build_number(binary)
        if detected is not None and detected < _MIN_MIMO2_MTP_SIDECAR_BUILD:
            return (
                False,
                f"The MiMo-V2 MTP head {draft_model.path.name} needs llama.cpp "
                f"b{_MIN_MIMO2_MTP_SIDECAR_BUILD}+ (PR #29294); b{detected} "
                "requires the full trunk in every mimo2 file and aborts on an "
                "MTP-only head. Update llama.cpp or use n-gram speculation "
                "instead.",
                detected,
            )

    # Gemma backbones tie the head to the embeddings, so reusing them was right.
    if draft_model.drafter_spec_type in {
        "dflash",
        "dspark",
    } and not is_gemma_backbone_dflash(draft_model):
        draft_roots = _entry_root_tensors(draft_model) or set()
        if "token_embd.weight" in draft_roots and "output.weight" not in draft_roots:
            detected = probe_binary_build_number(binary)
            if detected is not None and detected in _DFLASH_EMBD_AS_HEAD_BUILDS:
                return (
                    True,
                    f"The {draft_model.drafter_spec_type} draft "
                    f"{draft_model.path.name} carries its own token_embd but no "
                    f"output.weight. llama.cpp b{detected} reuses those "
                    "embeddings as the draft's LM head, so almost no drafted "
                    "token is accepted; b"
                    f"{_DFLASH_EMBD_AS_HEAD_BUILDS.stop}+ (PR #30111) uses the "
                    "target's head instead. Update llama.cpp for a real "
                    "speed-up.",
                    detected,
                )

    if (
        target is not None
        and _is_official_qwen4_model(target)
        and draft_model.drafter_spec_type == "dflash"
        and not str(
            (draft_model.metadata or {}).get("dflash.target_feature_tap") or ""
        ).strip()
    ):
        detected = probe_binary_build_number(binary)
        if detected is not None and detected >= _MIN_QWEN4_DFLASH_ATTN_TAP_BUILD:
            return (
                True,
                f"The Qwen4 DFlash2 draft {draft_model.path.name} has no "
                "dflash.target_feature_tap metadata (pre-PR #33695 conversion). "
                f"llama.cpp b{_MIN_QWEN4_DFLASH_ATTN_TAP_BUILD}+ expects "
                "dflash.target_feature_tap='attn_input' to tap Qwen4's mixed "
                "attention inputs; without it acceptance drops sharply (~24%). "
                "Re-convert the draft with llama.cpp b13382+ or use embedded MTP.",
                detected,
            )

    if not draft_model.is_dflash2_drafter:
        if target is not None and target.architecture.lower() == "kimi-k3":
            detected = probe_binary_build_number(binary)
            if detected is not None and detected < 10853:
                return (
                    True,
                    "Kimi-K3 model-based speculation uses full host checkpoints "
                    "on this build. Bounded recurrent rollback requires llama.cpp "
                    "b10853+; performance and transient host memory differ. "
                    "Update the runtime or disable the external drafter.",
                    detected,
                )
        return True, "", None

    detected = probe_binary_build_number(binary)
    version_output = _probe_binary_version_output(binary) or ""
    commit = _parse_llama_commit(version_output)
    if commit and any(commit.startswith(item) for item in _DFLASH2_PR_COMMITS):
        return True, "", detected
    if "dflash2" in version_output.casefold():
        return True, "", detected
    if detected is not None and detected >= _MIN_MAINLINE_DFLASH2_BUILD:
        return True, "", detected
    if detected is None:
        return (
            True,
            "Could not verify DFlash2 support in the selected llama.cpp binary. "
            f"Use mainline b{_MIN_MAINLINE_DFLASH2_BUILD}+ or a reviewed "
            "PR #27342 build for this 81-tensor sidecar.",
            None,
        )
    commit_label = f" ({commit})" if commit else ""
    return (
        False,
        "Qwen3.8 DFlash2 requires mainline llama.cpp "
        f"b{_MIN_MAINLINE_DFLASH2_BUILD}+ (or reviewed PR #27342); selected "
        f"b{detected}{commit_label} only has the older DFlash graph. Update "
        "llama.cpp or choose the model's embedded MTP head.",
        detected,
    )


def _memlock_limit_gb() -> Optional[float]:
    """Soft RLIMIT_MEMLOCK in GB on POSIX; ``None`` = unlimited/not applicable.

    Desktop Linux distros (Ubuntu/Debian/Arch/Fedora) default to a tiny
    limit (8 MiB), so a non-root process can never mlock a model there.
    """
    if platform.system() == "Windows":
        return None
    try:
        import resource

        soft, _hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    except (ImportError, AttributeError, OSError, ValueError):
        return None
    if soft in (resource.RLIM_INFINITY, -1):
        return None
    return soft / (1024**3)


#: First mainline build whose speculative prefill skips pinned M-RoPE image
#: batches (PR #28587). The recurrent DFlash2 draft memory then rejects the
#: position gap after an image, so Qwen3.5/3.8 vision plus DFlash2 fails with
#: HTTP 500. Reproduced on b10901, b10903, b10930, b10948, b10977, b11030,
#: b11042, b11063, b11105, b11160, b11195, b11249 and b11302 (HIP and Vulkan;
#: upstream issue #27408);
#: PR #28715 (b10906) changed the handed-over position but did not fix this.
#: Lower the gate only after an actual image+DFlash2 request succeeds.
QWEN35_VISION_DFLASH2_BROKEN_SINCE = 10896
# First locally qualified build (HIP/Vulkan, repeated images + accepted drafts).
QWEN35_VISION_DFLASH2_FIXED_SINCE = 11319

# Removed from mainline in b10875 (PR #28334). These are value-less
# switches, not aliases: each selected a complete load mode, last one wins
# in upstream argv. Normalize before capability pruning or extra-flag merging.
_LEGACY_LOAD_MODES = {
    "--mmap": "mmap",
    "--no-mmap": "none",
    "--mlock": "mlock",
    "-dio": "dio",
    "--direct-io": "dio",
    "-ndio": "none",
    "--no-direct-io": "none",
}


def _normalize_legacy_load_flags(args: List[str]) -> Tuple[List[str], List[str]]:
    """Migrate load switches, preserving last-wins within one argv source.

    Modeled dropdown values still win over extras in build_command's merge.
    Option values (including strings that look like flags) remain untouched.
    """
    chunks: List[List[str]] = []
    notes: List[str] = []
    last_mode: Optional[int] = None
    i = 0
    while i < len(args):
        token = args[i]
        flag = _flag_name(token)
        is_mode = flag in _LEGACY_LOAD_MODES or flag in {"--load-mode", "-lm"}
        if flag in _LEGACY_LOAD_MODES:
            if "=" in token:
                raise ValueError(
                    f"{flag} was a value-less switch; use --load-mode MODE instead."
                )
            mode = _LEGACY_LOAD_MODES[flag]
            chunk = ["--load-mode", mode]
            notes.append(f"{flag} -> --load-mode {mode} (removed in b10875)")
        else:
            chunk = [token]
            if flag in _ARG_FLAGS_WITH_TWO_VALUES and "=" not in token:
                for _ in range(2):
                    if i + 1 < len(args):
                        i += 1
                        chunk.append(args[i])
            elif (
                flag in _ARG_FLAGS_WITH_VALUES
                and "=" not in token
                and i + 1 < len(args)
            ):
                i += 1
                chunk.append(args[i])
        if is_mode:
            if last_mode is not None:
                chunks[last_mode] = []
            last_mode = len(chunks)
        chunks.append(chunk)
        i += 1
    return [token for chunk in chunks for token in chunk], notes


def _adapt_load_mode_for_binary(cmd: List[str]) -> Tuple[List[str], List[str]]:
    """Adapt b10151's split locking modes for older versioned binaries.

    Before b10151, ``--load-mode mlock`` meant mmap + mlock and there was no
    way to request non-mmap mlock. On those builds ``mmap+mlock`` is therefore
    translated to the legacy equivalent, while the new non-mmap ``mlock``
    choice is removed rather than silently changing its meaning.
    """
    if not cmd:
        return [], []
    build = _probe_binary_build_number(cmd[0])
    if build is None or build >= _MIN_DISTINCT_MLOCK_BUILD:
        return list(cmd), []

    adapted = list(cmd)
    notes: List[str] = []
    i = 1
    while i < len(adapted):
        token = adapted[i]
        flag = _flag_name(token)
        if flag not in ("-lm", "--load-mode"):
            i += 1
            continue
        # Inline form (--load-mode=MODE / -lm=MODE) keeps the value in the
        # same token after '='. The space-separated form holds it in the
        # following argv slot.
        inline = "=" in token
        if inline:
            mode = token.split("=", 1)[1].strip().lower()
        elif i + 1 < len(adapted):
            mode = adapted[i + 1].strip().lower()
        else:
            i += 1
            continue
        if mode == "mmap+mlock":
            replacement = flag + "=mlock" if inline else "mlock"
            if inline:
                adapted[i] = replacement
            else:
                adapted[i + 1] = replacement
            notes.append(
                "--load-mode mmap+mlock -> --load-mode mlock "
                "(legacy equivalent before b10151)"
            )
        elif mode == "mlock":
            if inline:
                del adapted[i]
            else:
                del adapted[i : i + 2]
            notes.append("--load-mode mlock (non-mmap mlock requires b10151+)")
            continue
        i += 1 if inline else 2
    return adapted, notes


def _adapt_lazy_mode_for_binary(
    cmd: List[str], supported_flags: Set[str]
) -> Tuple[List[str], List[str]]:
    """Translate the b10700 lazy-row-table option rename in either direction.

    ``--tensor-read-lazy`` was replaced (not aliased) by ``--lazy-mode`` /
    ``-lzm``. Generic alias expansion cannot handle that across builds because
    retaining the wrong spelling would still abort. Rewrite to an option the
    selected binary actually advertises so memory planning and runtime loading
    stay aligned on both old and current llama.cpp versions.
    """
    if not cmd or not supported_flags:
        return list(cmd), []

    spellings = ("--lazy-mode", "-lzm", "--tensor-read-lazy")
    target = next((flag for flag in spellings if flag in supported_flags), None)
    if target is None:
        return list(cmd), []

    adapted = list(cmd)
    notes: List[str] = []
    for index in range(1, len(adapted)):
        token = adapted[index]
        flag = _flag_name(token)
        if flag not in spellings or flag in supported_flags:
            continue
        suffix = token[len(flag) :] if token.startswith(flag) else ""
        adapted[index] = target + suffix
        notes.append(f"{flag} -> {target} (llama.cpp b10700 option rename)")
    return adapted, notes


def _adapt_spec_types_for_binary(cmd: List[str]) -> Tuple[List[str], List[str]]:
    """Remove DSpark's whole external-draft path on pre-b10164 builds.

    ``--help`` probing only discovers option *names*. A b10151 binary therefore
    appears to support ``--spec-type`` even though it rejects the newer
    ``draft-dspark`` enum value. Falling back to plain ``-md`` would be worse:
    DSpark carries a Markov head and must not silently run as ordinary DFlash.
    Keep any comma-separated n-gram method, but remove the DSpark model and its
    draft-only tuning arguments with an explicit compatibility note.
    """
    if not cmd:
        return [], []
    build = _probe_binary_build_number(cmd[0])
    if build is None or build >= _MIN_DSPARK_BUILD:
        return list(cmd), []

    adapted = list(cmd)
    notes: List[str] = []
    found_dspark = False
    i = 1
    while i < len(adapted):
        token = adapted[i]
        flag = _flag_name(token)
        if flag != "--spec-type":
            i += 1
            continue
        inline = "=" in token
        if inline:
            raw = token.split("=", 1)[1]
        elif i + 1 < len(adapted):
            raw = adapted[i + 1]
        else:
            i += 1
            continue
        values = [v.strip() for v in raw.split(",") if v.strip()]
        if "draft-dspark" not in values:
            i += 1 if inline else 2
            continue
        found_dspark = True
        kept = [v for v in values if v != "draft-dspark"]
        if kept:
            replacement = ",".join(kept)
            if inline:
                adapted[i] = f"--spec-type={replacement}"
            else:
                adapted[i + 1] = replacement
            i += 1 if inline else 2
        else:
            del adapted[i : i + (1 if inline else 2)]

    if not found_dspark:
        return adapted, notes

    # Remove the external DSpark model and draft-only parameters. Preserve any
    # surviving n-gram method and its --spec-ngram-* tuning flags.
    draft_value_flags = {
        "--spec-draft-device",
        "--device-draft",
        "-devd",
        "-md",
        "--model-draft",
        "--spec-draft-model",
        "--spec-draft-ngl",
        "--spec-draft-n-max",
        "--spec-draft-n-min",
        "--spec-draft-n-ubatch",
        "--spec-draft-p-min",
        "--spec-draft-p-split",
        "--spec-draft-sampling",
    }
    cleaned: List[str] = [adapted[0]]
    i = 1
    while i < len(adapted):
        token = adapted[i]
        flag = _flag_name(token)
        if flag in draft_value_flags:
            i += 1
            if "=" not in token and i < len(adapted):
                i += 1
            continue
        cleaned.append(token)
        i += 1
    notes.append(
        "draft-dspark and its external draft model disabled "
        f"(requires llama.cpp b{_MIN_DSPARK_BUILD}+, selected b{build})"
    )
    return cleaned, notes


def _adapt_nextn_regression_for_binary(cmd: List[str]) -> Tuple[List[str], List[str]]:
    """Disable only MTP drafting on llama.cpp's b10741-b10748 regression.

    Those builds abort while constructing integrated Qwen MTP graphs and while
    loading standalone NextN heads. Preserve the target model and any compatible
    n-gram method, but remove ``draft-mtp`` plus its model/tuning arguments.
    The upstream fixes are PRs #28173 and #28183, first tagged in b10749.
    """
    if not cmd:
        return [], []
    build = _probe_binary_build_number(cmd[0])
    if (
        build is None
        or build < _BROKEN_NEXTN_BUILD_START
        or build >= _FIXED_NEXTN_BUILD
    ):
        return list(cmd), []

    adapted = list(cmd)
    found_mtp = False
    i = 1
    while i < len(adapted):
        token = adapted[i]
        if _flag_name(token) != "--spec-type":
            i += 1
            continue
        inline = "=" in token
        if inline:
            raw = token.split("=", 1)[1]
        elif i + 1 < len(adapted):
            raw = adapted[i + 1]
        else:
            i += 1
            continue
        values = [value.strip() for value in raw.split(",") if value.strip()]
        if "draft-mtp" not in values:
            i += 1 if inline else 2
            continue
        found_mtp = True
        kept = [value for value in values if value != "draft-mtp"]
        if kept:
            replacement = ",".join(kept)
            if inline:
                adapted[i] = f"--spec-type={replacement}"
            else:
                adapted[i + 1] = replacement
            i += 1 if inline else 2
        else:
            del adapted[i : i + (1 if inline else 2)]

    if not found_mtp:
        return adapted, []

    draft_value_flags = {
        "--spec-draft-device",
        "--device-draft",
        "-devd",
        "-md",
        "--model-draft",
        "--spec-draft-model",
        "--spec-draft-ngl",
        "--spec-draft-n-max",
        "--spec-draft-n-min",
        "--spec-draft-n-ubatch",
        "--spec-draft-p-min",
        "--spec-draft-p-split",
        "--spec-draft-sampling",
    }
    cleaned: List[str] = [adapted[0]]
    i = 1
    while i < len(adapted):
        token = adapted[i]
        if _flag_name(token) in draft_value_flags:
            i += 1
            if "=" not in token and i < len(adapted):
                i += 1
            continue
        cleaned.append(token)
        i += 1
    return cleaned, [
        "draft-mtp disabled for llama.cpp "
        f"b{build} (upstream NextN regression in b{_BROKEN_NEXTN_BUILD_START}-"
        f"b{_FIXED_NEXTN_BUILD - 1}; fixed in b{_FIXED_NEXTN_BUILD}+)"
    ]


def _adapt_moe_cache_for_binary(
    cmd: List[str], supported_flags: Set[str]
) -> Tuple[List[str], List[str]]:
    """Enforce MoE cache capability & dependency invariants on an argv list.

    Upstream PR #33248's ``common/arg.cpp`` throws ``std::invalid_argument`` if
    ``--moe-cache-host-mib > 0`` is supplied without ``--moe-cache-mib > 0``.
    Strip unsupported flags and strip orphaned host-cache / cpu-share flags
    whenever device cache is absent or unsupported.
    """
    if not cmd:
        return [], []
    supports_dev = "--moe-cache-mib" in supported_flags
    supports_host = supports_dev and ("--moe-cache-host-mib" in supported_flags)
    supports_share = supports_dev and ("--moe-cache-cpu-share" in supported_flags)

    # First pass: inspect whether a positive --moe-cache-mib is present & supported.
    device_mib = 0
    i = 1
    while i < len(cmd):
        tok = cmd[i]
        flag = _flag_name(tok)
        if flag == "--moe-cache-mib":
            raw_val = (
                tok.split("=", 1)[1]
                if "=" in tok
                else (cmd[i + 1] if i + 1 < len(cmd) else "")
            )
            try:
                device_mib = max(0, int(raw_val))
            except (TypeError, ValueError):
                device_mib = 0
            i += 1 if "=" in tok else 2
            continue
        i += 1

    effective_dev = supports_dev and device_mib > 0
    cleaned: List[str] = [cmd[0]]
    changes: List[str] = []
    i = 1
    while i < len(cmd):
        tok = cmd[i]
        flag = _flag_name(tok)
        if flag in {"--moe-cache-mib", "--moe-cache-host-mib", "--moe-cache-cpu-share"}:
            inline = "=" in tok
            chunk = [tok] if inline else cmd[i : min(len(cmd), i + 2)]
            step = 1 if inline else len(chunk)
            if flag == "--moe-cache-mib" and not supports_dev:
                changes.append(" ".join(chunk))
                i += step
                continue
            if flag == "--moe-cache-host-mib" and (
                not supports_host or not effective_dev
            ):
                reason = (
                    f"{' '.join(chunk)} (removed: --moe-cache-host-mib requires --moe-cache-mib > 0)"
                    if supports_host and not effective_dev
                    else " ".join(chunk)
                )
                changes.append(reason)
                i += step
                continue
            if flag == "--moe-cache-cpu-share" and (
                not supports_share or not effective_dev
            ):
                changes.append(" ".join(chunk))
                i += step
                continue
            cleaned.extend(chunk)
            i += step
            continue
        cleaned.append(tok)
        i += 1
    return cleaned, changes


def prepare_command_for_binary(cmd: List[str]) -> Tuple[List[str], List[str]]:
    """Return ``cmd`` adapted/pruned for the selected binary plus changes.

    If ``--help`` cannot be probed, unsupported optional flags are left
    unchanged so explicit wrappers and unusual forks keep working. A separately
    probeable numeric b10741-b10748 runtime still receives the narrow NextN/MTP
    safety adaptation because that known crash does not depend on help parsing.
    """
    if not cmd:
        return [], []
    flags = _probe_supported_flags(cmd[0])
    if not flags or not ({"-m", "--model"} & flags):
        return _adapt_nextn_regression_for_binary(cmd)
    build = _probe_binary_build_number(cmd[0])
    legacy_lock_semantics = (
        build is not None and build < _MIN_DISTINCT_MLOCK_BUILD and "--mlock" in flags
    )
    if {"--load-mode", "-lm"} & flags and not legacy_lock_semantics:
        normalized, legacy_changes = _normalize_legacy_load_flags(cmd[1:])
    else:
        # Do not replace a supported old switch with an unsupported new one
        # and then prune it on pre-load-mode forks.
        normalized, legacy_changes = list(cmd[1:]), []
    adapted, mode_changes = _adapt_load_mode_for_binary([cmd[0], *normalized])
    adapted, lazy_changes = _adapt_lazy_mode_for_binary(adapted, flags)
    adapted, spec_changes = _adapt_spec_types_for_binary(adapted)
    adapted, nextn_changes = _adapt_nextn_regression_for_binary(adapted)
    adapted, moe_cache_changes = _adapt_moe_cache_for_binary(adapted, flags)
    filtered, removed = _filter_command_for_supported_flags(adapted, flags)
    return (
        filtered,
        legacy_changes
        + mode_changes
        + lazy_changes
        + spec_changes
        + nextn_changes
        + moe_cache_changes
        + removed,
    )


def gemma_draft_needs_ik_fork(
    model_name: str, use_draft: bool, resolved_binary: str
) -> bool:
    """True only when a Gemma-4 + external-drafter launch must fall back to
    the legacy ik_llama.cpp fork.

    Mainline llama.cpp runs the Gemma-4 drafter natively since PR #23398
    (standalone ``gemma4-assistant`` MTP head via ``--spec-type draft-mtp``;
    a plain sibling drafter is auto-detected from ``-md``). The historic
    unconditional redirect to ik_llama.cpp therefore only remains correct
    for builds too old to advertise ``--spec-type`` (pre-b9190). We probe
    the resolved binary's ``--help``; when the probe fails (binary missing /
    timeout) we do NOT redirect — the selected fork stays authoritative,
    matching prepare_command_for_binary's philosophy.
    """
    if not use_draft:
        return False
    n = model_name.lower()
    if "gemma-4" not in n and "gemma4" not in n:
        return False
    flags = _probe_supported_flags(resolved_binary)
    return flags is not None and "--spec-type" not in flags


def match_gpu_by_token(token: Optional[str], gpus: List[GPUInfo]) -> Optional[GPUInfo]:
    """Resolve a user GPU pin token ("9070", "R9700", full driver string)
    to a detected card, robust across OS name styles.

    The pin is persisted as a name-derived token, but the SAME card is
    called "AMD Radeon AI PRO R9700" by Windows WMI, "Radeon AI PRO R9700"
    by Linux lspci/DRM and "AMD Radeon AI PRO R9700 (RADV NAVI48)" by Mesa.
    A one-directional substring test (the old force_gpu matching) silently
    dropped the pin after switching OS, and the launch then fell back to
    auto-placement — the "manual GPU selection doesn't stick" report.
    Match exact → substring (either direction) → shared model-number token
    ("r9700", "9070", "3060ti"), mirroring the priority-map matching in
    compute_config. Returns None when nothing matches (auto behaviour).
    """
    if not token or not gpus:
        return None
    needle = token.strip().lower()
    if not needle:
        return None
    for g in gpus:
        if g.name.strip().lower() == needle:
            return g
    for g in gpus:
        g_lower = g.name.strip().lower()
        if g_lower and (needle in g_lower or g_lower in needle):
            return g
    # Model-number tokens: any alnum token containing a digit that both
    # names share identifies the card across driver-string variants. The
    # needle side comes from a user pin / stored token and never contains
    # the Mesa "(RADV NAVI48)" generation suffix, so generation tokens
    # shared by two cards of the same chip cannot cause a false match.
    n_tokens = {
        t for t in re.findall(r"[a-z0-9]+", needle) if any(c.isdigit() for c in t)
    }
    if n_tokens:
        for g in gpus:
            g_tokens = {
                t
                for t in re.findall(r"[a-z0-9]+", g.name.lower())
                if any(c.isdigit() for c in t)
            }
            if g_tokens & n_tokens:
                return g
    return None


# ---------------------------------------------------------------------------
# Model-size helpers


def extract_params_billion(name: str) -> float:
    """Extract parameter count in billions from a model filename."""
    counts = [
        float(m)
        for m in re.findall(r"(?<![A-Za-z])(\d+(?:\.\d+)?)\s*B(?![a-zA-Z0-9_])", name)
    ]
    counts.extend(
        float(m) * 1000.0
        for m in re.findall(r"(?<![A-Za-z])(\d+(?:\.\d+)?)\s*T(?![a-zA-Z0-9_])", name)
    )
    if counts:
        return max(counts)
    m = re.search(r"E(\d+(?:\.\d+)?)B", name, re.IGNORECASE)
    if m:
        return float(m.group(1))
    return 0.0


def kv_per_token_mb_f16(params_billion: float) -> float:
    """Approximate KV-cache memory per token at f16 quant, in MB.

    Fallback heuristic when GGUF metadata is unavailable. NOTE: this is
    calibrated for *dense* models. For MoE models (e.g. Qwen3.6-35B-A3B
    and Gemma-4-26B-A4B where only ~3B and ~4B params are active per token),
    this heuristic overestimates KV by roughly an order of magnitude — prefer
    `kv_per_token_mb_from_metadata()` whenever metadata is present.
    """
    if params_billion <= 0:
        return 0.20
    if params_billion < 1.5:
        return 0.04
    if params_billion < 4:
        return 0.10
    if params_billion < 9:
        return 0.18
    if params_billion < 16:
        return 0.30
    if params_billion < 32:
        return 0.50
    if params_billion < 70:
        return 0.85
    return 1.40


_KV_HEAD_COUNT_SUFFIXES = (
    "attention.head_count_kv",
    "attention.kv_head_count",
    "attention.num_key_value_heads",
    "kv_head_count",
    "num_key_value_heads",
)


def _metadata_arch_value(
    md: Dict[str, Any], arch: str, suffixes: Tuple[str, ...]
) -> Any:
    """Return an architecture metadata value with suffix fallbacks.

    Community converters sometimes preserve a valid value under a legacy
    architecture prefix or HF-style key. Exact current-arch keys always win;
    only then do we scan suffix-compatible alternatives.
    """
    for suffix in suffixes:
        key = f"{arch}.{suffix}" if arch else suffix
        if key in md:
            return md[key]
    lowered_suffixes = tuple(f".{suffix.lower()}" for suffix in suffixes)
    for key, value in md.items():
        if str(key).lower().endswith(lowered_suffixes):
            return value
    return None


def _metadata_arch_int(md: Dict[str, Any], arch: str, *suffixes: str) -> int:
    value = _metadata_arch_value(md, arch, tuple(suffixes))
    try:
        return int(value) if value is not None else 0
    except (TypeError, ValueError):
        return 0


def _kv_per_token_for_interleaved_attention(
    md: Dict[str, Any],
    arch: str,
    n_kv_heads_per_layer: List[Any],
) -> float:
    """KV per-token (MB) for models with per-layer KV-head arrays.

    The Gemma-4 family (26B-A4B, 31B, and likely future siblings)
    stores ``<arch>.attention.head_count_kv`` as a **per-layer array**
    rather than a single scalar, because each layer alternates between
    full attention and sliding-window attention (SWA) with different
    head/dim configurations. Example from gemma-4-26B-A4B:

        head_count_kv          = [8,8,8,8,8,2, 8,8,8,8,8,2, …]   # 30 layers
        sliding_window_pattern = [T,T,T,T,T,F, T,T,T,T,T,F, …]   # 30 layers
        sliding_window         = 1024

    The pattern array tells us which layers do SWA (True) and which
    do full attention (False). SWA layers cap their KV at
    ``sliding_window`` tokens — they contribute a **constant** overhead
    that does NOT scale with ctx. Full-attention layers (the False
    entries) scale linearly with ctx.

    For the AutoTuner's "per-token KV size" estimate at large ctx, we
    return only the asymptotic part: the sum over full-attention
    layers. At typical ctx >> sliding_window (e.g. 32k >> 1024) the
    constant SWA overhead is well under 100 MB and can be ignored.

    Fallback: if ``sliding_window_pattern`` is missing or shorter than
    the head array, sum every entry (treat all as full-attention).
    That overshoots, but on the safe side — better the AutoTuner
    reserves too much KV than too little.

    **Broadcast arrays (DiffusionGemma).** Some forks store scalar
    values inside a single-element list (e.g. ``head_count_kv=[2]``
    and ``sliding_window_pattern=[False]``) that apply to EVERY layer
    rather than per-layer 30-element arrays like Gemma-4. Without
    expansion the loop below sums only 1 layer's worth of KV and
    under-estimates the cache by the layer count (factor 30 on a
    30-block model), so compute_config picks huge contexts and the
    backend OOMs on KV allocation. When the head array is shorter
    than ``block_count`` we expand both it and the pattern to the full
    layer count before iterating.
    """

    sliding_pattern = _metadata_arch_value(
        md, arch, ("attention.sliding_window_pattern",)
    )
    kl = _metadata_arch_int(md, arch, "attention.key_length")
    vl = _metadata_arch_int(md, arch, "attention.value_length")
    n_heads = _metadata_arch_int(md, arch, "attention.head_count")
    embd = _metadata_arch_int(md, arch, "embedding_length")
    n_layers = _metadata_arch_int(md, arch, "block_count")

    # Expand broadcast (single-element / short) per-layer arrays to the
    # full layer count. This is the DiffusionGemma case: head_count_kv=[2]
    # and sliding_window_pattern=[False] are scalars wrapped in a list,
    # broadcast across all 30 layers. Without this the KV estimate is off
    # by the layer-count factor and compute_config over-selects context.
    if n_layers > 1 and 0 < len(n_kv_heads_per_layer) < n_layers:
        scalar_kv = n_kv_heads_per_layer[0]
        n_kv_heads_per_layer = [scalar_kv] * n_layers
    if (
        n_layers > 1
        and isinstance(sliding_pattern, list)
        and 0 < len(sliding_pattern) < n_layers
    ):
        scalar_pat = sliding_pattern[0]
        sliding_pattern = [scalar_pat] * n_layers

    # Expand load-time-looped architectures (e.g. inkling2_loop: 24 physical
    # blocks -> 48 independent KV cache slots, 4 -> 8 full-attention layers).
    from scanner import metadata_expand_loop_array

    n_kv_heads_per_layer = metadata_expand_loop_array(md, list(n_kv_heads_per_layer))
    if isinstance(sliding_pattern, list) and sliding_pattern:
        sliding_pattern = metadata_expand_loop_array(md, list(sliding_pattern))

    # Fall back to embd/n_heads if explicit head dims absent.
    if kl <= 0 or vl <= 0:
        if n_heads > 0 and embd > 0:
            head_size = max(1, embd // n_heads)
            if kl <= 0:
                kl = head_size
            if vl <= 0:
                vl = head_size
        else:
            return 0.0

    # Interleaved MLA architectures (e.g. bailingmoe3 / Ling-3.0-flash, raon1)
    # store only the compressed K latent (has_v = !is_mla).
    if _metadata_is_mla(md, arch):
        vl = 0

    full_kv = 0
    if isinstance(sliding_pattern, list) and sliding_pattern:
        # Sum KV-heads only for full-attention layers (pattern entry False).
        for i, h in enumerate(n_kv_heads_per_layer):
            if i >= len(sliding_pattern):
                break
            # Pattern entry True = SWA → skip (constant overhead).
            if not bool(sliding_pattern[i]):
                try:
                    full_kv += int(h)
                except (TypeError, ValueError):
                    continue
    else:
        # No pattern info — treat every layer as full attention.
        for h in n_kv_heads_per_layer:
            try:
                full_kv += int(h)
            except (TypeError, ValueError):
                continue

    if full_kv <= 0:
        return 0.0

    bytes_per_token = full_kv * (kl + vl) * 2
    return bytes_per_token / (1024.0 * 1024.0)


def _kv_per_token_total_mb_from_metadata(md: Dict[str, Any]) -> float:
    """Compute exact f16 K+V cache size per token (MB) from GGUF metadata.

    Standard transformer formula:
        bytes/token = n_attention_layers * n_kv_heads * (key_length + value_length) * 2

    Three special cases are handled before the formula:

    1. **Interleaved-attention models** (Gemma-4 family) — when
       ``head_count_kv`` is stored as a *per-layer array* instead of a
       scalar, we route to :func:`_kv_per_token_for_interleaved_attention`
       which uses the sliding-window pattern to count only the
       full-attention layers (those that actually scale with ctx).

    2. **Hybrid Mamba/Transformer models** (Nemotron-H, Jamba, …) —
       only a fraction of layers carry KV cache. We multiply by that
       fraction via :func:`metadata_attention_layer_count`. Otherwise
       we'd over-reserve VRAM by 4–5× on these architectures.

    3. **GQA** — when ``head_count_kv`` is present and a positive scalar,
       it's already smaller than ``head_count`` and the formula uses
       it directly. When the value is missing (``head_count_kv = 0``)
       we fall back to ``head_count``, which over-estimates KV for
       any modern GQA model. Such over-estimates are visible in the
       config preview; if you see them, the GGUF likely stored the
       value under a non-canonical key or as an array (case 1).

    Returns 0.0 when metadata is incomplete; the caller should then
    fall back to the params-billion heuristic.
    """
    if not md:
        return 0.0
    arch = md.get("general.architecture") or ""
    if not arch:
        return 0.0

    # All-SWA checkpoints and drafters (e.g. dflash2-Qwen4-35B-A3B,
    # dflash-Qwen3.8-Flash-Next, dflash-Qwen3.8-27B) allocate zero
    # context-scaling global-attention KV layers.
    from scanner import metadata_is_all_sliding_window

    if metadata_is_all_sliding_window(md):
        return 0.0

    # ── Case 1: interleaved attention with per-layer KV-head array ─────
    n_kv_raw = _metadata_arch_value(md, arch, _KV_HEAD_COUNT_SUFFIXES)
    if isinstance(n_kv_raw, list) and n_kv_raw:
        return _kv_per_token_for_interleaved_attention(md, arch, n_kv_raw)

    # ── Standard scalar path (existing behaviour) ─────────────────────
    def _int(key: str) -> int:
        return _metadata_arch_int(md, arch, key)

    # Use the attention-bearing layer count for hybrids; for pure
    # Transformer this equals block_count and behaves as before.
    from scanner import metadata_attention_layer_count

    n_layers = metadata_attention_layer_count(md)
    if n_layers <= 0:
        # Fallback for older models / incomplete metadata: use total blocks.
        n_layers = _int("block_count")

    n_heads = _int("attention.head_count")
    n_kv_heads = _metadata_arch_int(md, arch, *_KV_HEAD_COUNT_SUFFIXES)
    embd = _int("embedding_length")
    key_length = _int("attention.key_length")
    value_length = _int("attention.value_length")

    if n_layers <= 0:
        return 0.0

    # Default head dim = embedding_length / head_count when not explicit.
    if key_length <= 0 or value_length <= 0:
        if n_heads > 0 and embd > 0:
            head_size = max(1, embd // n_heads)
            if key_length <= 0:
                key_length = head_size
            if value_length <= 0:
                value_length = head_size
        else:
            return 0.0

    # No GQA → KV heads == query heads.
    if n_kv_heads <= 0:
        n_kv_heads = n_heads if n_heads > 0 else 1

    # gpt-oss alternates sliding-window and dense layers (llama.cpp hardcodes
    # ``load_swa_pattern(ml, 2)``; the GGUF stores only the window). Only the
    # dense half scales with the context: b11371 logs "131072 cells, 12
    # layers" for the 24-block 20B model plus a 1280-cell SWA cache.
    if (
        arch.lower() == "gpt-oss"
        and _int("attention.sliding_window") > 0
        and _metadata_arch_value(md, arch, ("attention.sliding_window_pattern",))
        is None
    ):
        n_layers = (n_layers + 1) // 2

    # DeepSeek-V4.1 (``deepseek41``): llama_kv_cache_dsv4 stores compressed
    # K-only latents (width = key_length + indexer.key_length, V = 0 MiB) only
    # for ``attention.kv_source_layers`` (e.g. [2, 8, 14, 20] with compress
    # ratios [2, 2, 2, 1] -> 2.5 source layers), plus up to 1 cross-GPU mirror
    # layer on multi-GPU splits. Live-verified on b13435 HIP/Vulkan at 131k
    # q8_0: 127.5 MiB CSA + 170.0 MiB HCA = 297.50 MiB total (exact match to
    # (2.5 + 1.0) * 640 * 2 * 0.53125 * 131072 / 1024^2).
    if arch.lower() == "deepseek41":
        kv_sources = _metadata_arch_value(md, arch, ("attention.kv_source_layers",))
        if isinstance(kv_sources, (list, tuple)) and kv_sources and key_length > 0:
            ratios = _metadata_arch_value(md, arch, ("attention.compress_ratios",))
            eff_layers = 0.0
            for raw_src in kv_sources:
                try:
                    src_idx = int(raw_src)
                except (TypeError, ValueError):
                    continue
                ratio = 1
                if isinstance(ratios, (list, tuple)) and 0 <= src_idx < len(ratios):
                    try:
                        ratio = max(1, int(ratios[src_idx]))
                    except (TypeError, ValueError):
                        ratio = 1
                eff_layers += 1.0 / float(ratio)
            if eff_layers > 0.0:
                idx_kl = max(0, _int("attention.indexer.key_length"))
                width = key_length + idx_kl
                # +1.0 conservative cross-GPU mirror layer reserve
                bytes_per_token = (eff_layers + 1.0) * n_kv_heads * width * 2.0
                return bytes_per_token / (1024.0 * 1024.0)

    # MLA (DeepSeek2 family, GLM-4.7-Flash, ...): llama.cpp stores the
    # compressed latent in K only and creates no V tensor (``has_v =
    # !is_mla``). b11371 logs "K (q8_0): 5561.79 MiB, V (q8_0): 0.00 MiB".
    if _metadata_is_mla(md, arch):
        value_length = 0

    bytes_per_token = n_layers * n_kv_heads * (key_length + value_length) * 2
    return bytes_per_token / (1024.0 * 1024.0)


def _metadata_is_mla(md: Dict[str, Any], arch: str) -> bool:
    """Mirror ``llama_hparams::is_mla()``: both MLA head sizes are set."""
    return (
        _metadata_arch_int(md, arch, "attention.key_length_mla") > 0
        and _metadata_arch_int(md, arch, "attention.value_length_mla") > 0
    )


def _metadata_is_k_only_kv(md: Dict[str, Any], arch: str) -> bool:
    """True when llama.cpp allocates only a K cache tensor (V = 0 MiB)."""
    if _metadata_is_mla(md, arch):
        return True
    if arch.lower() == "deepseek41":
        kv_sources = _metadata_arch_value(md, arch, ("attention.kv_source_layers",))
        return isinstance(kv_sources, (list, tuple)) and bool(kv_sources)
    return False


def kv_per_token_parts_mb_from_metadata(
    md: Dict[str, Any],
) -> Tuple[float, float]:
    """Return exact f16 ``(K, V)`` MB/token parts when metadata permits.

    Keeping K and V separate matters for asymmetric cache quants on MLA and
    other architectures where key/value head dimensions differ.
    """
    total = _kv_per_token_total_mb_from_metadata(md)
    if total <= 0:
        return 0.0, 0.0
    arch = str(md.get("general.architecture") or "")
    if _metadata_is_k_only_kv(md, arch):
        # MLA and DeepSeek-V4.1 CSA2/HCA keep everything in K; there is no V tensor.
        # GLM-5.x (glm-dsa) and GLM-5.4 (glm-loop) additionally allocate a K-only
        # DSA lightning-indexer cache (1 head x indexer.key_length, F16 base) on
        # each full-indexer layer marked True in attention.indexer.types.
        if arch.lower() in {"glm-dsa", "glm-loop"}:
            indexer_key_length = _metadata_arch_int(
                md, arch, "attention.indexer.key_length"
            )
            if indexer_key_length > 0:
                idx_types = _metadata_arch_value(
                    md, arch, ("attention.indexer.types",)
                )
                if isinstance(idx_types, (list, tuple)) and idx_types:
                    n_idx = sum(1 for flag in idx_types if bool(flag))
                else:
                    from scanner import metadata_layer_count, metadata_native_context

                    n_ctx_train = metadata_native_context(md)
                    n_idx = (
                        metadata_layer_count(md)
                        if (0 < n_ctx_train < 1048576)
                        else 21
                    )
                if n_idx > 0:
                    total += n_idx * indexer_key_length * 2 / (1024.0 * 1024.0)
        return total, 0.0
    key_length = _metadata_arch_int(md, arch, "attention.key_length")
    value_length = _metadata_arch_int(md, arch, "attention.value_length")
    if key_length <= 0 or value_length <= 0:
        n_heads = _metadata_arch_int(md, arch, "attention.head_count")
        embd = _metadata_arch_int(md, arch, "embedding_length")
        if n_heads > 0 and embd > 0:
            head_size = max(1, embd // n_heads)
            key_length = key_length if key_length > 0 else head_size
            value_length = value_length if value_length > 0 else head_size
    denom = key_length + value_length
    if denom <= 0:
        key_mb, value_mb = total / 2.0, total / 2.0
    else:
        key_mb = total * key_length / denom
        value_mb = total * value_length / denom

    # qwen4exp's QSA path creates a second cache over the same full-attention
    # layers. b10666 shapes it as one key head of indexer.key_length and one
    # value head of the model's normal value length. b10889 (PR #28330) drops
    # indexer V. This version-independent planner deliberately retains that
    # reserve so old/unknown runtimes and exported settings remain safe.
    # It uses the selected K/V quants; keep asymmetric planning split.
    if arch.lower() == "qwen4exp":
        from scanner import metadata_attention_layer_count

        n_attention = metadata_attention_layer_count(md)
        indexer_key_length = _metadata_arch_int(
            md, arch, "attention.indexer.key_length"
        )
        compress_ratios = _metadata_arch_value(
            md, arch, ("attention.compress_ratios",)
        )
        has_pooled_indexer = isinstance(compress_ratios, (list, tuple)) and any(
            isinstance(r, (int, float)) and r > 1 for r in compress_ratios
        )
        if n_attention > 0 and indexer_key_length > 0:
            if has_pooled_indexer:
                # Mainline src/llama-memory-hybrid-idx.cpp (b10889+): QSA drops
                # indexer V and stores two indexer K rows (raw | pooled) when
                # compress_ratios has any entry > 1 (indexer_kpool_row = 2).
                key_mb += n_attention * indexer_key_length * 2 * 2 / (1024.0 * 1024.0)
            elif value_length > 0:
                # Pre-b10889 / compress_ratios-absent fallback: preserve legacy
                # reserve for older runtimes and synthetic unit-test metadata.
                key_mb += n_attention * indexer_key_length * 2 / (1024.0 * 1024.0)
                value_mb += n_attention * value_length * 2 / (1024.0 * 1024.0)
    elif arch.lower() == "nemochonk":
        # src/models/nemochonk.cpp (b13444+, PR #35028): llama_memory_hybrid_idx
        # allocates a K-only indexer cache (1 head x indexer_head_size) on each
        # MQA/DSA attention layer (no indexer V cache).
        from scanner import metadata_attention_layer_count

        n_attention = metadata_attention_layer_count(md)
        indexer_key_length = _metadata_arch_int(
            md, arch, "attention.indexer.key_length"
        )
        if n_attention > 0 and indexer_key_length > 0:
            key_mb += n_attention * indexer_key_length * 2 / (1024.0 * 1024.0)

    return key_mb, value_mb


def _embedded_mtp_kv_parts_mb(
    model: ModelEntry,
    base_k_mb: float,
    base_v_mb: float,
) -> Tuple[float, float]:
    """Return f16 ``(K, V)`` MB/token belonging to embedded ``nextn`` layers.

    Mainline ``common/speculative.cpp`` allocates the embedded MTP draft KV
    (and QSA indexer) cache in ``F16`` rather than the target's quantized
    ``-ctk``/``-ctv`` types. Because ``metadata_attention_layer_count`` already
    counts the trailing attention-bearing ``nextn`` layer(s) in ``base_k_mb``
    and ``base_v_mb``, callers add ``max(0, 1.0 - factor) * mtp_mb`` when
    embedded ``draft-mtp`` is active.
    """
    md = model.metadata or {}
    arch = str(md.get("general.architecture") or "").strip()
    if not arch or (base_k_mb + base_v_mb) <= 0:
        return 0.0, 0.0
    nextn = _metadata_arch_int(md, arch, "nextn_predict_layers")
    if nextn <= 0:
        return 0.0, 0.0
    from scanner import metadata_attention_layer_count, metadata_layer_count

    total_layers = metadata_layer_count(md)
    n_attn = metadata_attention_layer_count(md)
    if total_layers <= nextn or n_attn <= 0:
        return 0.0, 0.0
    rec_layers = _metadata_arch_value(md, arch, ("attention.recurrent_layers",))
    kv_head_arr = _metadata_arch_value(md, arch, _KV_HEAD_COUNT_SUFFIXES)
    if isinstance(rec_layers, (list, tuple)) and len(rec_layers) >= total_layers:
        mtp_attn = sum(
            1
            for flag in rec_layers[total_layers - nextn : total_layers]
            if not bool(flag)
        )
    elif isinstance(kv_head_arr, (list, tuple)) and len(kv_head_arr) >= total_layers:
        mtp_attn = 0
        for h in kv_head_arr[total_layers - nextn : total_layers]:
            try:
                if int(h) > 0:
                    mtp_attn += 1
            except (TypeError, ValueError):
                continue
    else:
        interval = _metadata_arch_int(md, arch, "full_attention_interval")
        if interval > 1:
            trunk_attn = (total_layers - nextn) // interval
            mtp_attn = max(0, n_attn - trunk_attn)
        else:
            mtp_attn = min(nextn, n_attn)
    mtp_attn = min(mtp_attn, nextn, n_attn)
    if mtp_attn <= 0:
        return 0.0, 0.0
    share = mtp_attn / float(n_attn)
    return base_k_mb * share, base_v_mb * share


def swa_kv_cache_gb_from_metadata(
    md: Dict[str, Any],
    cache_k: str = "f16",
    cache_v: str = "f16",
    n_parallel: int = 1,
    ubatch: int = 512,
) -> float:
    """Estimate fixed sliding-window attention (SWA) KV cache size in GiB.

    Mirrors ``llama-kv-cache`` cell sizing for layers marked ``True`` in
    ``<arch>.attention.sliding_window_pattern`` (expanded across loop passes
    for ``inkling2_loop``). Unlike full-attention KV, SWA size does not grow
    with ``-c`` once ``ctx > sliding_window``.
    """
    if not md:
        return 0.0
    arch = str(md.get("general.architecture") or "").strip()
    if not arch:
        return 0.0
    sw = _metadata_arch_int(md, arch, "attention.sliding_window")
    if sw <= 0:
        return 0.0
    from scanner import metadata_expand_loop_array, metadata_layer_count

    n_phys = metadata_layer_count(md)
    if n_phys <= 0:
        return 0.0
    # DeepSeek-V4.1 (``deepseek41``) allocates a raw K-only SWA cache across all
    # layers (sw=128, head_count_kv=1, key_length=512, V=0) plus ~1 MiB/layer
    # RoPE rotation buffers, without a ``sliding_window_pattern`` array.
    if arch.lower() == "deepseek41":
        kl_ds = _metadata_arch_int(md, arch, "attention.key_length")
        kv_h_ds = max(1, _metadata_arch_int(md, arch, *_KV_HEAD_COUNT_SUFFIXES))
        if kl_ds <= 0:
            return 0.0
        raw_cells = max(1, sw) * max(1, int(n_parallel)) + max(0, int(ubatch))
        cells = ((raw_cells + 255) // 256) * 256
        bytes_k = n_phys * kv_h_ds * kl_ds * 2 * cells * kv_quant_factor(cache_k)
        rot_bytes = n_phys * (1024 * 1024)
        return (bytes_k + rot_bytes) / (1024.0**3)
    # GLM-5.4 (``glm-loop``, b13688 PR #35707): appends ``(loop.end - loop.start)
    # * (loop.count - 1)`` looped SWA-128 MLA cache slots (28 slots on GLM-5.4,
    # K-only V=0) without emitting a ``sliding_window_pattern`` array.
    if arch.lower() == "glm-loop":
        loop_start = _metadata_arch_int(md, arch, "loop.start")
        loop_end = _metadata_arch_int(md, arch, "loop.end")
        loop_count = _metadata_arch_int(md, arch, "loop.count")
        if loop_count >= 2 and 0 <= loop_start < loop_end <= n_phys:
            n_swa_slots = (loop_end - loop_start) * (loop_count - 1)
            kl_glm = _metadata_arch_int(md, arch, "attention.key_length")
            kv_h_glm = max(1, _metadata_arch_int(md, arch, *_KV_HEAD_COUNT_SUFFIXES))
            if kl_glm <= 0:
                return 0.0
            raw_cells = max(1, sw) * max(1, int(n_parallel)) + max(0, int(ubatch))
            cells = ((raw_cells + 255) // 256) * 256
            bytes_k = (
                n_swa_slots * kv_h_glm * kl_glm * 2 * cells * kv_quant_factor(cache_k)
            )
            return bytes_k / (1024.0**3)
        return 0.0
    pattern = _metadata_arch_value(md, arch, ("attention.sliding_window_pattern",))
    if not isinstance(pattern, (list, tuple)) or not pattern:
        return 0.0
    pat_list = list(pattern)
    if n_phys > 1 and len(pat_list) < n_phys:
        pat_list = [pat_list[0]] * n_phys
    pat_list = metadata_expand_loop_array(md, pat_list[:n_phys])

    n_heads = _metadata_arch_int(md, arch, "attention.head_count")
    embd = _metadata_arch_int(md, arch, "embedding_length")
    kl = _metadata_arch_int(md, arch, "attention.key_length_swa") or _metadata_arch_int(
        md, arch, "attention.key_length"
    )
    vl = _metadata_arch_int(
        md, arch, "attention.value_length_swa"
    ) or _metadata_arch_int(md, arch, "attention.value_length")
    if (kl <= 0 or vl <= 0) and n_heads > 0 and embd > 0:
        head_size = max(1, embd // n_heads)
        kl = kl if kl > 0 else head_size
        vl = vl if vl > 0 else head_size
    if kl <= 0 or vl <= 0:
        return 0.0
    if _metadata_is_mla(md, arch):
        vl = 0

    raw_kv = _metadata_arch_value(md, arch, _KV_HEAD_COUNT_SUFFIXES)
    if isinstance(raw_kv, (list, tuple)) and raw_kv:
        kv_list = list(raw_kv)
        if n_phys > 1 and len(kv_list) < n_phys:
            kv_list = [kv_list[0]] * n_phys
        kv_list = metadata_expand_loop_array(md, kv_list[:n_phys])
    else:
        scalar_kv = _metadata_arch_int(md, arch, *_KV_HEAD_COUNT_SUFFIXES)
        if scalar_kv <= 0:
            scalar_kv = n_heads if n_heads > 0 else 1
        kv_list = [scalar_kv] * len(pat_list)

    swa_kv_heads = 0
    for is_swa, h in zip(pat_list, kv_list):
        if bool(is_swa):
            try:
                swa_kv_heads += max(0, int(h))
            except (TypeError, ValueError):
                continue
    if swa_kv_heads <= 0:
        return 0.0

    # llama.cpp aligns SWA cache size up to GGML_PAD(..., 256) around
    # sw * n_parallel + ubatch (e.g. Inkling sw=1024, np=4, ub=512 -> 4608).
    raw_cells = max(1, sw) * max(1, int(n_parallel)) + max(0, int(ubatch))
    cells = ((raw_cells + 255) // 256) * 256
    bytes_k = swa_kv_heads * kl * 2 * cells * kv_quant_factor(cache_k)
    bytes_v = swa_kv_heads * vl * 2 * cells * kv_quant_factor(cache_v)
    return (bytes_k + bytes_v) / (1024.0**3)


def kv_per_token_mb_from_metadata(md: Dict[str, Any]) -> float:
    """Compute f16 K+V cache size per token (MB) from GGUF metadata."""
    key_mb, value_mb = kv_per_token_parts_mb_from_metadata(md)
    return key_mb + value_mb


def recurrent_state_gb_from_metadata(
    md: Dict[str, Any],
    n_parallel: int = 1,
    snapshot_count: int = 0,
    rs_replay: bool = False,
) -> float:
    """Estimate llama.cpp's fixed F32 recurrent-state buffers in GiB.

    Unlike attention KV, this state does not grow with context length. It does
    grow with recurrent layers, parallel sequences, and speculative rollback
    snapshots unless ``rs_replay`` is active (``b12977+`` GDN/KDA replay
    keeps one committed state per slot plus inputs of the last ubatch).
    """
    if not md:
        return 0.0
    arch = str(md.get("general.architecture") or "").lower()
    if not arch:
        return 0.0

    from scanner import (
        _RECURRENT_ARCHS,
        metadata_attention_layer_count,
        metadata_effective_layer_count,
        metadata_is_hybrid_architecture,
    )

    total_layers = metadata_effective_layer_count(md)
    if total_layers <= 0 or not metadata_is_hybrid_architecture(md):
        return 0.0
    # Architectures where llama-model.cpp sets BOTH filter_attn and filter_recr
    # on every layer (hybrid-parallel attention + shortconv/SSM per block).
    _all_layer_recurrent = {
        "inkling2",
        "inkling2_loop",
        "falcon_h1",
        "falcon-h1",
        "zaya1",
    }
    if arch in _RECURRENT_ARCHS or arch in _all_layer_recurrent:
        recurrent_layers = total_layers
    elif arch == "dory2":
        # NVIDIA Dory 2.0 (PR #32766): 'M' blocks in dory2.layer_pattern are
        # Householder GDP recurrent layers; '-' are pure FFN layers (no state).
        pat = md.get("dory2.layer_pattern")
        if isinstance(pat, str) and len(pat) >= total_layers:
            n_in = _metadata_arch_int(md, arch, "input_layer_count")
            n_rec = _metadata_arch_int(md, arch, "recurrent_layer_count")
            n_loops = max(1, _metadata_arch_int(md, arch, "num_loops") or 1)
            kv_mode = str(md.get("dory2.recurrent_kv_cache_mode") or "").lower()
            if n_in + n_rec <= len(pat):
                mult = n_loops if kv_mode == "per_loop" else 1
                recurrent_layers = (
                    pat[:n_in].count("M")
                    + pat[n_in : n_in + n_rec].count("M") * mult
                    + pat[n_in + n_rec : total_layers].count("M")
                )
            else:
                recurrent_layers = pat[:total_layers].count("M")
        else:
            recurrent_layers = max(0, total_layers - metadata_attention_layer_count(md))
    else:
        recurrent_layers = max(0, total_layers - metadata_attention_layer_count(md))
    if recurrent_layers <= 0:
        return 0.0

    n_embd = _metadata_arch_int(md, arch, "embedding_length")
    n_heads = _metadata_arch_int(md, arch, "attention.head_count")
    key_length = _metadata_arch_int(md, arch, "attention.key_length")
    conv = _metadata_arch_int(md, arch, "ssm.conv_kernel")
    inner = _metadata_arch_int(md, arch, "ssm.inner_size")
    state = _metadata_arch_int(md, arch, "ssm.state_size")
    groups = _metadata_arch_int(md, arch, "ssm.group_count")

    r_elements = 0
    s_elements = 0
    wkv_head = _metadata_arch_int(md, arch, "wkv.head_size")
    if wkv_head > 0 and n_embd > 0:
        token_shifts = max(1, _metadata_arch_int(md, arch, "token_shift_count"))
        r_elements = token_shifts * n_embd
        s_elements = n_embd * wkv_head
    else:
        shortconv = _metadata_arch_int(md, arch, "shortconv.l_cache")
        kda_head = _metadata_arch_int(md, arch, "kda.head_dim")
        if shortconv > 0 and n_embd > 0:
            if arch in {"inkling2", "inkling2_loop"}:
                # Mirrors src/models/inkling2.cpp:72:
                # n_sconv_channels = max_l(2 * n_embd_k_gqa(l) + 2 * n_embd).
                raw_kv = _metadata_arch_value(md, arch, _KV_HEAD_COUNT_SUFFIXES)
                max_kv = 0
                if isinstance(raw_kv, (list, tuple)):
                    for item in raw_kv:
                        try:
                            max_kv = max(max_kv, int(item))
                        except (TypeError, ValueError):
                            continue
                else:
                    max_kv = _metadata_arch_int(md, arch, *_KV_HEAD_COUNT_SUFFIXES)
                if max_kv <= 0:
                    max_kv = n_heads
                kl = key_length
                if kl <= 0 and n_heads > 0:
                    kl = max(1, n_embd // n_heads)
                channels = (
                    2 * max_kv * kl + 2 * n_embd
                    if (max_kv > 0 and kl > 0)
                    else n_embd
                )
                r_elements = channels * max(0, shortconv - 1)
            else:
                r_elements = n_embd * max(0, shortconv - 1)
        elif kda_head > 0 and n_heads > 0:
            r_elements = 3 * max(0, conv - 1) * n_heads * kda_head
            s_elements = kda_head * kda_head * n_heads
        elif arch in {"minimax-01", "minimax_01"}:
            # b10441 maps the full-attention key head dimension to the
            # Lightning-Attention recurrent state dimension.
            if key_length <= 0 and n_heads > 0 and n_embd > 0:
                key_length = max(1, n_embd // n_heads)
            if key_length > 0 and n_heads > 0:
                s_elements = key_length * key_length * n_heads
        elif arch in {"nemochonk", "dory2"} and groups > 0 and state > 0 and inner > 0:
            # Mirrors src/models/nemochonk.cpp (b13444+, PR #35028) and
            # NVIDIA Dory 2.0 (PR #32766): Householder r-rank GDP recurrent
            # layers pad value width v=inner/h to square d*d state per group,
            # with conv channels = h * (d + r * (d + v)).
            r_householder = max(
                1, _metadata_arch_int(md, arch, "ssm.householder_count") or 3
            )
            v_dim = inner // groups
            channels = groups * (state + r_householder * (state + v_dim))
            r_elements = max(0, conv - 1) * channels if conv > 0 else 0
            s_elements = state * state * groups
        else:
            if conv > 0 and inner > 0:
                r_elements = max(0, conv - 1) * (
                    inner + 2 * max(0, groups) * max(0, state)
                )
            if state > 0 and inner > 0:
                s_elements = state * inner

    elements_per_layer = r_elements + s_elements
    if elements_per_layer <= 0:
        return 0.0
    rows = (
        max(1, int(n_parallel))
        if rs_replay
        else max(1, int(n_parallel)) * (1 + max(0, int(snapshot_count)))
    )
    total_bytes = recurrent_layers * elements_per_layer * rows * 4  # F32
    return total_bytes / (1024.0**3)


def _resolve_kv_per_token_mb(model: ModelEntry, params_billion: float) -> float:
    """Pick the best KV-per-token estimate available."""
    md_estimate = kv_per_token_mb_from_metadata(model.metadata)
    if md_estimate > 0:
        return md_estimate
    return kv_per_token_mb_f16(params_billion)


def _resolve_kv_per_token_parts_mb(
    model: ModelEntry, params_billion: float
) -> Tuple[float, float]:
    """Return f16 K/V parts, falling back to an even heuristic split."""
    key_mb, value_mb = kv_per_token_parts_mb_from_metadata(model.metadata)
    if key_mb + value_mb > 0:
        return key_mb, value_mb
    arch = str((model.metadata or {}).get("general.architecture") or "").lower()
    from scanner import _RECURRENT_ARCHS

    if arch in _RECURRENT_ARCHS:
        # Pure recurrent architectures have no context-growing attention KV.
        # Keep a tiny numerical sentinel so context math remains finite without
        # falling back to the dense params-based heuristic.
        return 1e-6, 1e-6
    total = kv_per_token_mb_f16(params_billion)
    return total / 2.0, total / 2.0


def kv_quant_factor(quant: str) -> float:
    """Memory factor of a given KV-cache quant, relative to f16.

    Covers the upstream cache types (f16/q8/q5/q4 + iq4_nl) plus the
    TurboQuant-fork labels (turbo2/turbo3/turbo4). The turbo factors
    come from Google's TurboQuant paper + the TheTom/AtomicBot fork
    measurements (ICLR 2026 / b9082+ branches): turbo3 ≈ 4.3× vs f16,
    turbo4 ≈ 3.8×, turbo2 ≈ 6.4×.
    """
    q = quant.lower()
    if q in ("f32", "fp32"):
        return 2.0
    if q in ("f16", "fp16", "bf16"):
        return 1.0
    if q in ("f8_e4m3", "fp8"):
        return 0.50
    if q == "q8_1":
        # QK8_1 = 32 elements, block_q8_1 = 36 bytes (2*fp16 + 32 B qs) = 36/64.
        return 0.5625
    if q in ("q8_0", "q8"):
        return 0.55
    if q in ("q5_0", "q5_1", "q5"):
        return 0.40
    if q in ("q4_0", "q4_1", "q4", "iq4_nl"):
        return 0.32
    # Experimental Q2_1 / Q2_0M KV cache (Draft PR #33243 / RFC #33261):
    # QK2_1 = 64 elements, block_q2_1 = 20 bytes (fp16 d + fp16 m + 16 B qs)
    # -> 2.50 bpw = 20 / (64 * 2) = 5 / 32 = 0.15625 relative to F16 (exact).
    if q in ("q2_1", "q2_0m"):
        return 0.15625
    # TurboQuant labels (TheTom/turboquant_plus, AtomicBot, spiritbuun).
    # The Google paper quotes compression ratios vs F16; we convert
    # 1 / ratio = factor. Slightly conservative (rounded up) so the
    # auto-tuner does not over-promise context length.
    if q == "turbo4":
        return 0.27  # ~3.8× → 1/3.8 = 0.263, rounded up
    if q in ("turbo3", "tq3_0"):
        return 0.24  # ~4.3× → 1/4.3 = 0.233
    if q in ("turbo3_tcq",):
        # 3-bit Viterbi-coded, ~5x at same quality as turbo3 scalar.
        return 0.20
    if q == "turbo2":
        return 0.16  # ~6.4× → 1/6.4 = 0.156
    if q in ("turbo2_tcq",):
        return 0.13  # ~7-8× in spiritbuun benchmarks
    return 0.55


# ---------------------------------------------------------------------------
# MoE detection

# Common alternate metadata keys some quantizers emit instead of the
# canonical "<arch>.expert_count". Order matters: more specific first.
_MOE_ALT_KEY_SUFFIXES = (
    ".expert_count",  # canonical (qwen3moe.expert_count, etc.)
    ".num_local_experts",  # HF-style fallback
    ".num_experts",  # plain
    ".moe.expert_count",  # some hybrid/MTP forks
)

# Filename-level MoE marker: the "A{N}B" suffix that vendors use to
# advertise the active-parameter count of an MoE model
# (e.g. Qwen3.5-30B-A3B, Gemma-4-26B-A4B, Qwen3.5-122B-A10B). This is
# a *fallback only* — when GGUF metadata declares no expert count but
# the filename clearly says "active 3B of 30B total", we trust the
# filename and route the model through the MoE placement path.
_MOE_FILENAME_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(\d+(?:\.\d+)?)B"  # total params, e.g. "30B"
    r"[-_.]?A(\d+(?:\.\d+)?)B"  # active params, e.g. "A3B"
    r"(?![A-Za-z0-9])",
    re.IGNORECASE,
)

# Architectures whose llama.cpp loaders are intrinsically MoE. This is a
# safety fallback for malformed/community GGUFs that dropped expert_count;
# the sentinel count 2 selects expert-aware placement without pretending the
# exact number is known.
_KNOWN_MOE_ARCHS = frozenset(
    {
        "afmoe",
        "arctic",
        "bailingmoe",
        "bailingmoe2",
        "bailingmoe2.5",
        "bailingmoe3",
        "bailingmoe2_5",
        "bailing_hybrid",
        "clef-omni",
        "cohere2moe",
        "dbrx",
        "deepseek",
        "deepseek2",
        "deepseek32",
        "deepseek4",
        "deepseek41",
        "dots1",
        "ergo",
        "ernie4_5-moe",
        "ernie4_5_moe",
        "ernie5_5",
        "exaone-moe",
        "gigachat35",
        "gigachat4",
        "glm-dsa",
        "glm-loop",
        "glm4moe",
        "glm5next",
        "glm5-next",
        "gpt-oss",
        "granitemoe",
        "granitemoehybrid",
        "grok",
        "grovemoe",
        "hunyuan-moe",
        "hunyuan_moe",
        "hyv4",
        "hy_v4",
        "hy_v4_flash",
        "jamba",
        "kimi-k3",
        "kimi_k3",
        "kimi-k31",
        "kimi-linear",
        "lfm2moe",
        "llada-moe",
        "llada_moe",
        "mellum",
        "metis16",
        "minicpm5_moe",
        "minimax-01",
        "minimax-m2",
        "minimax-m3",
        "nemochonk",
        "nemotron_h_moe",
        "nemotron-h-moe",
        "nomic-bert-moe",
        "olala",
        "olmoe",
        "phimoe",
        "beam",
        "clover_moe",
        "flint",
        "inkling2",
        "inkling2_loop",
        "kolibri1",
        "bienenelfe1",
        "mistral-large4",
        "muse-spark",
        "raon1",
        "xing4_0",
        "zaya1",
        "qwen2moe",
        "qwen3moe",
        "qwen3vlmoe",
        "qwen35moe",
        "qwen4exp",
        "step35",
        "step5",
        "step5_vl",
    }
)


def _moe_expert_count(model: ModelEntry) -> int:
    """Return expert_count from GGUF metadata, or 0 if dense / unknown.

    Detection order:
      1. ``<arch>.expert_count`` — canonical GGUF key.
      2. Any ``*.expert_count`` key in metadata (older quantizers).
      3. Common alternate suffixes (``num_local_experts`` etc.) — some
         MTP and hybrid forks emit these instead of the canonical name.
      4. Filename heuristic: ``{Total}B-A{Active}B`` pattern returns 1
         (sentinel "MoE confirmed by filename, exact count unknown" —
         enough to enter the MoE placement branch). This catches GGUFs
         where the metadata writer dropped the expert count entirely.
    """
    md = model.metadata
    if md:
        arch = md.get("general.architecture")
        # Step 1+3: try every alt suffix on the model's own architecture.
        if arch:
            for suffix in _MOE_ALT_KEY_SUFFIXES:
                key = f"{arch}{suffix}"
                if key in md:
                    try:
                        n = int(md[key])
                        if n > 0:
                            return n
                    except (TypeError, ValueError):
                        pass
        # Step 2+3: scan all keys for any of the alt suffixes.
        for k, v in md.items():
            if any(k.endswith(s) for s in _MOE_ALT_KEY_SUFFIXES):
                try:
                    n = int(v)
                    if n > 0:
                        return n
                except (TypeError, ValueError):
                    continue

    if _is_dense_qwen4exp(md):
        return 0

    # Step 4: authoritative architecture fallback. The exact count is unknown,
    # but the loader itself is MoE, so route through expert-aware placement.
    arch = str((md or {}).get("general.architecture") or "").lower()
    if arch in _KNOWN_MOE_ARCHS:
        return 2

    # Step 5: filename fallback. Sentinel 2 triggers ``is_moe`` without lying
    # about the real expert count.
    if _MOE_FILENAME_RE.search(model.name):
        return 2
    return 0


# ---------------------------------------------------------------------------
# MoE Cache planner (exact 1:1 mirror of formal/AutoTunerFormal/MoeCache.lean)


@dataclass(frozen=True)
class MoeCachePlan:
    """Resolved MoE cache sizes (all in MiB; cpu_share_bps in 0..10000)."""

    device_mib: int = 0
    host_mib: int = 0
    cpu_share_bps: int = 0
    disk_backed_experts_mib: int = 0

    @property
    def cpu_share(self) -> float:
        return round(self.cpu_share_bps / 10000.0, 4)


def plan_moe_cache(
    *,
    is_moe: bool,
    has_gpu: bool,
    unified_memory: bool,
    total_expert_mib: int,
    cpu_expert_mib: int,
    free_vram_for_cache_mib: int,
    free_ram_for_cache_mib: int,
    supports_device_cache: bool,
    supports_host_cache: bool,
    supports_cpu_share: bool,
    storage_is_fast_ssd: bool,
    is_capacity_mode: bool,
    enable_host_opt_in: bool,
    auto_size: bool,
    requested_device_mib: int = 0,
    requested_host_mib: int = 0,
    requested_cpu_share_bps: int = 0,
) -> MoeCachePlan:
    """Plan GPU/Host MoE cache allocations without double-counting or invalid flags.

    Formally verified in ``formal/AutoTunerFormal/MoeCache.lean`` (11 theorems).
    """
    total_exp = max(0, int(total_expert_mib))
    cpu_exp = max(0, int(cpu_expert_mib))
    free_vram = max(0, int(free_vram_for_cache_mib))
    free_ram = max(0, int(free_ram_for_cache_mib))
    req_dev = max(0, int(requested_device_mib))
    req_host = max(0, int(requested_host_mib))
    req_share = max(0, int(requested_cpu_share_bps))

    if not is_moe or not has_gpu or not supports_device_cache:
        return MoeCachePlan()

    host_allowed = bool(enable_host_opt_in and supports_host_cache)
    auto_wants_host = bool(
        host_allowed
        and auto_size
        and req_host == 0
        and is_capacity_mode
        and storage_is_fast_ssd
        and cpu_exp > free_ram
        and total_exp > 0
    )
    manual_wants_host = bool(host_allowed and req_host > 0)
    wants_host = auto_wants_host or manual_wants_host

    if req_dev > 0:
        device_mib = min(req_dev, min(free_vram, total_exp)) if auto_size else req_dev
    elif auto_size and (cpu_exp > 0 or wants_host):
        cap_vram = (
            (free_vram * 50 // 100) if is_capacity_mode else (free_vram * 60 // 100)
        )
        expert_bound = total_exp if wants_host else cpu_exp
        raw_dev = (min(cap_vram, expert_bound) // 256) * 256
        device_mib = raw_dev if raw_dev >= 512 else 0
    else:
        device_mib = 0

    if device_mib == 0 or not wants_host:
        host_mib = 0
    else:
        host_budget = max(0, free_ram - device_mib) if unified_memory else free_ram
        if req_host > 0:
            host_mib = (
                min(req_host, min(host_budget, total_exp)) if auto_size else req_host
            )
        else:
            raw_host = (min(host_budget * 75 // 100, total_exp) // 256) * 256
            host_mib = raw_host if raw_host >= 512 else 0

    if device_mib == 0 or not supports_cpu_share:
        cpu_share_bps = 0
    elif host_mib > 0 and auto_size:
        cpu_share_bps = 0
    else:
        cpu_share_bps = min(10000, req_share)

    disk_backed = total_exp if host_mib > 0 else 0
    return MoeCachePlan(
        device_mib=device_mib,
        host_mib=host_mib,
        cpu_share_bps=cpu_share_bps,
        disk_backed_experts_mib=disk_backed,
    )


def moe_weight_pools(
    shared_gpu_mib: int,
    fixed_cpu_mib: int,
    gpu_expert_mib: int,
    cpu_expert_mib: int,
    plan: MoeCachePlan,
) -> Tuple[int, int, int]:
    """Return ``(gpu_weights_mib, cpu_weights_mib, disk_backed_mib)`` conserving mass."""
    if plan.host_mib > 0:
        return shared_gpu_mib, fixed_cpu_mib, gpu_expert_mib + cpu_expert_mib
    return shared_gpu_mib + gpu_expert_mib, fixed_cpu_mib + cpu_expert_mib, 0


def emit_moe_cache_flag_names(
    device_mib: int,
    host_mib: int,
    cpu_share_bps: int,
    supports_device: bool,
    supports_host: bool,
    supports_cpu_share: bool,
) -> List[str]:
    """Exact mirror of Lean 4 ``CommandInvariants.emitMoeCacheFlagNames``."""
    if not supports_device or device_mib <= 0:
        return []
    out = ["--moe-cache-mib"]
    if supports_host and host_mib > 0:
        out.append("--moe-cache-host-mib")
    if supports_cpu_share and cpu_share_bps > 0:
        out.append("--moe-cache-cpu-share")
    return out


# ---------------------------------------------------------------------------
# Configuration result


@dataclass
class TunedConfig:
    ctx: int
    ngl: int
    threads: int
    batch_threads: int
    batch: int
    ubatch: int
    cache_k: str
    cache_v: str
    flash_attn: bool
    sampling: Dict[str, Any] = field(default_factory=dict)
    adaptive_memory: bool = False
    memory_disable_vision: bool = False
    memory_disable_draft: bool = False
    memory_adjustments: List[str] = field(default_factory=list)

    # Explicit llama.cpp model-loading strategy. ``auto`` leaves the binary's
    # runtime policy untouched (b10364+ avoids mmap on iGPUs). Legacy booleans
    # remain for settings/API compatibility and are normalized by
    # ``effective_load_mode``.
    load_mode: str = "auto"
    mlock: bool = False
    no_mmap: bool = False
    numa: Optional[str] = None
    tensor_split: Optional[str] = None
    main_gpu: Optional[int] = None
    # Explicit ``--device`` list when a platform's visibility env var cannot
    # reorder multi-GPU devices (Windows ROCm/HIP ignores ``HIP_VISIBLE_DEVICES=1,0``
    # order; passing ``--device ROCm1,ROCm0`` puts the primary card last so a
    # shared-output external drafter stays on the budgeted GPU).
    device_order: Optional[str] = None
    # Exact backend-qualified device for the multimodal projector (for
    # example ``Vulkan1``). b10541+ can pin MTMD independently from model
    # tensors; older binaries safely lose the flag during help-based pruning.
    mmproj_device: Optional[str] = None
    # External draft weights are budgeted entirely on the primary device.
    # Prevent llama.cpp from inheriting the target's multi-GPU device list.
    draft_device: Optional[str] = None

    n_cpu_moe: Optional[int] = None
    is_moe: bool = False
    expert_count: int = 0
    # Optional active routed experts override (--override-kv
    # <arch>.expert_used_count=int:<N>). None/0 keeps the GGUF default.
    expert_used_count: Optional[int] = None
    expert_used_count_default: int = 0
    # Optional sparse-attention indexer budget override (--override-kv
    # <arch>.attention.indexer.top_k=int:<N>). None/0 keeps the GGUF default.
    indexer_top_k: Optional[int] = None
    indexer_top_k_default: int = 0
    indexer_kpool: int = 0
    # Optional YaRN attention magnitude multiplier (--yarn-attn-factor F).
    # Values <= 0 (-1.0) omit the flag and use llama.cpp's built-in default.
    yarn_attn_factor: float = -1.0

    estimated_model_vram_gb: float = 0.0
    estimated_model_ram_gb: float = 0.0
    # Giant row-gather weights kept mmap-backed by explicit --lazy-mode on
    # (legacy --tensor-read-lazy on).
    # ``mapped_model_ram_gb`` is the full file-backed virtual mapping;
    # ``mapped_model_resident_gb`` is the conservative active working-set
    # reservation used for physical-memory planning. They are not ordinary
    # CPU-offloaded layers and are not eligible for GPU tensor splitting.
    mapped_model_ram_gb: float = 0.0
    mapped_model_resident_gb: float = 0.0
    # True when compute_config proved the entire giant PLE / n-gram row table
    # fits in free host RAM with safety cushion (non-HIP, non-unified). When
    # True, build_command emits ``--lazy-mode off`` + ``-ot per_layer_token_embd=CPU``
    # with ``--load-mode none`` to avoid random NVMe page faults and lower RSS.
    ple_resident_in_ram: bool = False
    # True when a manually raised context (user_ctx) pushed RAM/VRAM tight
    # enough that AutoTuner automatically switched the PLE/n-gram table from
    # resident RAM (--lazy-mode off) back to lazy-load (--lazy-mode on).
    ple_auto_lazy_for_ctx: bool = False
    estimated_kv_gb: float = 0.0
    full_offload: bool = False
    # CPU and accelerator allocations share one physical pool (Apple
    # Silicon / confirmed integrated GPU). Display and preflight code must
    # present one combined capacity instead of independent RAM + VRAM totals.
    unified_memory: bool = False

    # ---- New (display fidelity) ---------------------------------------
    # VRAM that vision (mmproj) and draft model consume on the GPU.
    # The main model placement subtracts these from `free_vram_gb` to
    # decide layer placement, but until now the display only showed the
    # main-model VRAM number — so toggling vision/draft produced
    # counter-intuitive context changes the user could not explain.
    # Surfacing both here lets the GUI render the FULL GPU picture.
    vision_vram_gb: float = 0.0
    vision_ram_gb: float = 0.0
    draft_vram_gb: float = 0.0

    # ---- mmproj host-RAM offload (``--no-mmproj-offload``) -------------
    # When True the multimodal projector (mmproj) is forced to stay in
    # system RAM instead of being offloaded to the GPU. compute_config
    # then reports the projector size as ``vision_ram_gb`` (it leaves
    # ``vision_vram_gb`` at 0) so the RAM budget reflects the real host
    # footprint. build_command emits ``--no-mmproj-offload`` ONLY when an
    # mmproj is actually loaded AND this flag is set.
    no_mmproj_offload: bool = False

    # ---- Host-memory prompt cache (``--cache-ram``) --------------------
    # Size of the host-RAM prompt cache in MiB. Semantics:
    #   * positive value → reserve exactly that many MiB;
    #   * 0              → prompt cache disabled (--cache-ram 0);
    #   * -1             → legacy "unlimited"; planned conservatively as a
    #     2 GiB reservation so the RAM budget never silently explodes.
    # The computed GiB equivalent (``prompt_cache_ram_gb``) is what the
    # RAM budget subtracts and what the preview/preflight/registry show.
    prompt_cache_ram_mib: int = 2048
    prompt_cache_ram_gb: float = 0.0

    # ---- Runner-specific VRAM overhead --------------------------------
    # Extra VRAM a particular server binary reserves beyond weights + KV
    # (e.g. DiffusionGemma's diffusion-runtime buffers). compute_config
    # subtracts this from the placement / KV budget and the preview /
    # preflight / registry add it to the total GPU footprint so the
    # displayed picture matches the real on-device allocation.
    runtime_vram_overhead_gb: float = 0.0
    # Host-side architecture graph/runtime buffers beyond model mappings,
    # CPU-offloaded weights, recurrent state, and prompt cache.
    runtime_ram_overhead_gb: float = 0.0
    # Additional MoE op-offload batch workspace beyond the generic KV/FA
    # headroom. Included in GPU footprint/preflight reporting.
    batch_vram_overhead_gb: float = 0.0
    # llama.cpp scheduler compute buffers (attention mask + activations) and
    # the small host side of a GPU plan. Reported on top of the placement
    # components by every footprint total (preview, preflight, registry).
    compute_vram_gb: float = 0.0
    compute_ram_gb: float = 0.0
    # KV split between VRAM and RAM (set by compute_config). For
    # full-offload / MoE-on-GPU the entire KV cache lives in VRAM and
    # `kv_ram_gb == 0`. For dense-hybrid placement the small RAM share
    # is shown so the user can see why context is throttled.
    kv_vram_gb: float = 0.0
    kv_ram_gb: float = 0.0
    # Share of the current attention-KV bytes belonging to K. Retain this
    # through manual snapshots so unequal K/V precision changes stay exact.
    kv_key_fraction: float = 0.5
    # Fixed F32 recurrent state for Mamba/RWKV/linear-attention layers.
    # This is separate from context-growing attention KV.
    recurrent_state_vram_gb: float = 0.0
    recurrent_state_ram_gb: float = 0.0
    # KV-quant labels actually applied (may differ from cache_k/cache_v
    # when an explicit Expert override was used — kept for diagnostics).
    kv_quant_strategy: str = (
        "symmetric"  # "symmetric" | "asymmetric" | "manual" | "turbo"
    )

    no_context_shift: bool = False

    # True when the KV cache is forced into system RAM via
    # --no-kv-offload (the LOW-VRAM / ``low_vram`` perf-target lever).
    # Set by compute_config when the resolved PerformanceTarget has
    # kv_to_ram=True and there is a GPU to offload FROM. Trades
    # generation speed for context headroom drawn from system RAM.
    no_kv_offload: bool = False

    # RoPE-Scaling: aktiviert wenn ctx > native_ctx und YaRN/rope-scaling
    # verwendet werden soll (optional, nur für Modelle die es unterstützen).
    rope_scaling: bool = False
    rope_scale_factor: float = 1.0  # z.B. 4.0 für yarn mit 4x scaling

    # Expert-panel override for --spec-draft-n-max (max draft tokens per
    # speculative step). 0 = no override → the YAML profile's draft_max
    # decides (its own fallback is 2). Only takes effect when a
    # speculative path is active (external -md drafter or integrated MTP).
    draft_n_max: int = 0

    # Optional CLI extras the GUI's Expert mode injects. Examples:
    # "--jinja", "--verbose". Built-in defaults stay empty so the
    # auto-mode behaviour is unchanged.
    extra_cli_flags: List[str] = field(default_factory=list)

    # Environment variables to set when spawning llama-server.
    # Primarily used to set HIP_VISIBLE_DEVICES on Windows AMD multi-GPU
    # setups where the Windows registry GPU order differs from HIP order.
    env_overrides: Dict[str, str] = field(default_factory=dict)

    # Active performance target name ("safe" / "balanced" / "throughput").
    # Set by compute_config so display code can show what was applied.
    performance_target: str = DEFAULT_TARGET_NAME

    # --parallel N for llama-server.  Controls how many inference slots
    # the server allocates simultaneously.  Always passed explicitly so
    # llama-server's "auto" heuristic cannot over-provision KV cache.
    # In llama.cpp, -c sets the TOTAL KV cache pool across all slots:
    # non-unified splits -c equally (n_ctx_seq = GGML_PAD(c / n_parallel, 256))
    # while --kv-unified lets every slot share the full -c pool (n_ctx_seq = c).
    n_parallel: int = 1

    # True when n_parallel was explicitly pinned by the GUI's Expert
    # panel (the Parallelism override).  Lets the panel render the
    # checkbox state in both Auto and Manual mode without re-deriving it
    # from the performance target's default.
    n_parallel_forced: bool = False
    # True when architecture constraints (Kolibri/Bienenelfe 1.1 or
    # encoder-decoder) forced n_parallel down to 1.
    n_parallel_clamped: bool = False
    # Requested unified-KV mode ("auto" | "on" | "off") and resolved runtime state.
    kv_unified: str = "auto"
    kv_unified_effective: bool = False
    # Per-slot context window (n_ctx_seq) actually available to each sequence.
    effective_ctx_per_slot: int = 0

    # HTTP diagnostics toggles. Metrics default on because AutoTuner has
    # historically exposed GET /metrics by default. The /slots endpoint is
    # opt-in: llama.cpp treats it as an operational/debug API and some builds
    # require --slots before exposing it.
    metrics_enabled: bool = True
    slots_api_enabled: bool = False

    # ---- MoE cache (mainline --moe-cache-mib / --moe-cache-cpu-share +
    # --moe-cache-fit + experimental PR #33248 --moe-cache-host-mib) -----
    moe_cache_auto: bool = False
    moe_cache_fit: bool = False
    moe_cache_mib: int = 0
    moe_cache_host_enabled: bool = False
    moe_cache_host_mib: int = 0
    moe_cache_cpu_share: float = 0.0
    moe_cache_vram_gb: float = 0.0
    moe_cache_host_ram_gb: float = 0.0
    moe_disk_backed_gb: float = 0.0

    # ---- Backing storage info for the GGUF model -----------------------
    model_storage_tier: str = ""
    model_storage_free_gb: float = 0.0
    model_storage_is_system_drive: bool = False

    # ---- Experimental Q2 KV & Drafter KV -------------------------------
    experimental_q2_kv: bool = False
    draft_cache_k: Optional[str] = None
    draft_cache_v: Optional[str] = None
    draft_kv_vram_gb: float = 0.0
    lora_vram_gb: float = 0.0
    lora_adapters: List[Dict[str, Any]] = field(default_factory=list)
    lora_init_without_apply: bool = False
    runtime_capabilities_note: str = ""

    warning: Optional[str] = None


# ---------------------------------------------------------------------------
# Internal helpers


def _decide_offload(
    model_size_gb: float,
    free_vram_gb: float,
    n_layers: int,
    has_gpu: bool,
    vram_headroom_gb: float = DEFAULT_VRAM_SAFETY_GB,
    kv_reserve_gb: float = 0.0,
    free_ram_gb: Optional[float] = None,
) -> Tuple[int, float, float, bool]:
    if not has_gpu or free_vram_gb < 1.0:
        return 0, 0.0, model_size_gb, False

    usable = max(0.0, free_vram_gb - vram_headroom_gb)

    # Reserve VRAM for the KV cache BEFORE packing weight layers, symmetric
    # with the MoE placement path (_decide_moe_offload). A dense model that
    # nearly fills VRAM used to be packed until VRAM was full, leaving ~0 GB
    # for KV → the context collapsed to a couple thousand tokens. By trimming
    # the weight budget by the KV reserve, a few layers move to CPU and the
    # freed VRAM becomes a usable GPU-resident KV cache. The reserve is
    # clamped so it can never strand the GPU entirely (keep >=60% of the
    # weight-only budget for layers) — better a smaller KV than an idle GPU.
    kv_reserve_gb = max(0.0, kv_reserve_gb)
    weight_budget = max(usable * 0.60, usable - kv_reserve_gb)

    # Full offload needs room for the weights AND the compute buffer
    # (see FULL_OFF_HEADROOM_GB). Below that threshold the model falls
    # through to PARTIAL offload — excess layers spill to CPU and the
    # server keeps running instead of being refused at launch.
    if weight_budget >= model_size_gb + FULL_OFF_HEADROOM_GB:
        return 999, model_size_gb, 0.0, True

    if weight_budget < 0.5:
        return 0, 0.0, model_size_gb, False

    if n_layers > 0:
        per_layer_gb = model_size_gb / n_layers
        residual_overhead = model_size_gb * 0.02

        # A partial dense load splits KV by layer. Packing layers from VRAM
        # alone can push so many weights into host RAM that the CPU-side KV
        # becomes the real bottleneck (Safe then paradoxically gets less
        # context than Throughput). Search the discrete layer placements and
        # choose the fastest one that preserves the requested total KV reserve
        # in *both* pools. If the target itself cannot fit, maximize the actual
        # two-pool KV capacity rather than blindly filling either pool.
        if free_ram_gb is not None and kv_reserve_gb > 0:
            host_usable = max(0.0, float(free_ram_gb))
            feasible: List[Tuple[int, float, float, bool]] = []
            fallback: List[Tuple[float, int, float, float, bool]] = []
            for layers_on_gpu in range(n_layers + 1):
                full = layers_on_gpu == n_layers
                model_vram = layers_on_gpu * per_layer_gb
                model_ram = (
                    0.0
                    if full
                    else (n_layers - layers_on_gpu) * per_layer_gb + residual_overhead
                )
                gpu_fraction = layers_on_gpu / n_layers
                cpu_fraction = 1.0 - gpu_fraction
                gpu_fixed = model_vram + (FULL_OFF_HEADROOM_GB if full else 0.0)
                gpu_remaining = max(0.0, usable - gpu_fixed)
                ram_remaining = max(0.0, host_usable - model_ram)
                gpu_capacity = (
                    math.inf if gpu_fraction <= 0.0 else gpu_remaining / gpu_fraction
                )
                ram_capacity = (
                    math.inf if cpu_fraction <= 0.0 else ram_remaining / cpu_fraction
                )
                total_kv_capacity = min(gpu_capacity, ram_capacity)
                if model_ram <= host_usable and gpu_fixed <= usable:
                    fallback.append(
                        (
                            total_kv_capacity,
                            layers_on_gpu,
                            model_vram,
                            model_ram,
                            full,
                        )
                    )
                    if total_kv_capacity >= kv_reserve_gb:
                        feasible.append((layers_on_gpu, model_vram, model_ram, full))
            if feasible:
                layers_on_gpu, model_vram, model_ram, full = max(
                    feasible, key=lambda item: item[0]
                )
                return (
                    999 if full else layers_on_gpu,
                    model_vram,
                    model_ram,
                    full,
                )
            if fallback:
                _capacity, layers_on_gpu, model_vram, model_ram, full = max(
                    fallback, key=lambda item: (item[0], item[1])
                )
                return (
                    999 if full else layers_on_gpu,
                    model_vram,
                    model_ram,
                    full,
                )

        ngl = int(weight_budget / per_layer_gb)
        ngl = max(0, min(n_layers, ngl))
        model_vram = ngl * per_layer_gb
        model_ram = (n_layers - ngl) * per_layer_gb + residual_overhead
        return ngl, model_vram, model_ram, False

    estimated_layers = 50
    fraction = weight_budget / model_size_gb
    ngl = max(0, int(fraction * estimated_layers))
    return ngl, weight_budget, max(0.0, model_size_gb - weight_budget), False


def _decide_moe_offload(
    model_size_gb: float,
    free_vram_gb: float,
    free_ram_gb: float,
    n_layers: int,
    expert_count: int,
    params_billion: float,
    target_ctx: int,
    base_kv_per_token_mb: float = 0.0,
    ram_safety_gb: float = DEFAULT_RAM_SAFETY_GB,
    moe_vram_safety_gb: float = MOE_VRAM_SAFETY_GB,
    moe_placement_ctx_target: int = MOE_PLACEMENT_CTX_TARGET,
    batch_vram_reserve_gb: float = 0.0,
    n_parallel: int = 1,
    rope_scaling: bool = False,
    kv_quant_scale: Optional[float] = None,
    kv_to_ram: bool = False,
    expert_layer_gb: Optional[List[float]] = None,
    fixed_cpu_gb: float = 0.0,
) -> Tuple[int, Optional[int], float, float, bool]:
    """Decide how to split an MoE model between GPU and CPU.

    Strategy:
      1. Reserve VRAM for GPU-resident KV up front. With kv_to_ram,
         --no-kv-offload explicitly places KV/attention on CPU instead;
         reserve only GPU compute/staging workspace in that case.
      2. Reserve VRAM for shared (non-expert) tensors.
      3. Pack as many expert layers as possible into the leftover VRAM;
         everything else goes to CPU via `--n-cpu-moe`.

    A practical KV target of ``moe_placement_ctx_target`` is used
    instead of the profile maximum, so we don't reserve VRAM for context
    the user is unlikely to need on this run. The actual ctx in
    compute_config can still be larger if the remaining VRAM allows it.
    The target is supplied by the active PerformanceTarget — "safe"
    keeps the legacy 128k value, "throughput" shrinks it to 32k.
    """
    if base_kv_per_token_mb <= 0:
        base_kv_per_token_mb = kv_per_token_mb_f16(params_billion)

    exact_experts = (
        expert_layer_gb
        if expert_layer_gb is not None
        and len(expert_layer_gb) == n_layers
        and 0 < sum(expert_layer_gb) <= model_size_gb
        else None
    )
    shared_overhead_gb = (
        model_size_gb - sum(exact_experts)
        if exact_experts is not None
        else model_size_gb * 0.08
    )
    per_layer_expert_gb = max(0.001, (model_size_gb - shared_overhead_gb) / n_layers)

    # ---- KV reservation in VRAM (Q8 or explicit/compatible pair) --------
    # Cap at moe_placement_ctx_target so we don't pessimise layer placement
    # for huge profile_max values (Qwen3.6 → 262k, but most users run 32k).
    # llama.cpp's -c allocates one total KV pool across n_parallel slots (either
    # divided per slot or unified), so reserve 1x KV here while
    # _kv_headroom_reserve below adds the per-slot 0.6 GB/slot compute guard.
    kv_reservation_ctx = max(2048, min(target_ctx, moe_placement_ctx_target))
    kv_reserve_gb = (
        kv_reservation_ctx
        * base_kv_per_token_mb
        * (
            kv_quant_factor(DEFAULT_KV_CACHE_TYPE)
            if kv_quant_scale is None
            else kv_quant_scale
        )
    ) / 1024.0

    # The final context planner withholds both an absolute backend workspace
    # and a context-scaled fractional guard from the raw KV budget. Placement
    # must reserve that same raw amount *before* packing expert layers; otherwise
    # a slightly smaller quant that just fits fully on GPU paradoxically gets
    # less context than a larger quant that is forced to spill experts to RAM.
    # Solve ``usable = raw * (1 - fraction) - absolute`` for the raw budget
    # needed to leave ``kv_reserve_gb`` usable after the final guard.
    headroom_absolute_gb, headroom_fraction = _kv_headroom_reserve(
        kv_reservation_ctx,
        max(1, n_parallel),
        rope_scaling,
    )
    raw_kv_reserve_gb = (
        headroom_absolute_gb
        if kv_to_ram
        else (kv_reserve_gb + headroom_absolute_gb) / max(0.01, 1.0 - headroom_fraction)
    )
    # --no-kv-offload moves KV to RAM, not GPU compute/staging buffers.
    # Retain the latter, but do not reserve device KV as well as host KV.

    if exact_experts is not None:
        # --n-cpu-moe moves a PREFIX, not an arbitrary/equal-sized fraction.
        # Keep exact shared weights on GPU, including shared experts and MTP.
        choices = []
        cpu_gb = fixed_cpu_gb
        for count in range(n_layers + 1):
            gpu_gb = model_size_gb - cpu_gb
            spare = (
                free_vram_gb
                - moe_vram_safety_gb
                - gpu_gb
                - max(0.0, batch_vram_reserve_gb)
            )
            if cpu_gb <= free_ram_gb and spare >= headroom_absolute_gb:
                choices.append((count, gpu_gb, cpu_gb, spare))
            if count < n_layers:
                cpu_gb += exact_experts[count]
        preferred = [row for row in choices if row[3] >= raw_kv_reserve_gb]
        if preferred or choices:
            count, gpu_gb, cpu_gb, _ = (
                min(preferred) if preferred else max(choices, key=lambda row: row[3])
            )
            return 999, count, gpu_gb, cpu_gb, count == 0
        raise MemoryError(
            "MoE weights and compute workspace do not fit the available RAM/VRAM "
            "with the selected vision, draft and prompt-cache options."
        )

    # If even the estimated non-expert/shared tensors cannot fit, --n-cpu-moe
    # cannot rescue the model: that flag moves experts only. Fall back to a
    # fully CPU-resident load instead of reporting an impossible GPU footprint.
    if free_vram_gb - moe_vram_safety_gb < shared_overhead_gb:
        return 0, n_layers, 0.0, model_size_gb, False

    # Layer placement uses VRAM left over AFTER KV, shared tensors, and the
    # large MoE op-offload batch workspace selected by the performance tier.
    usable_for_experts = (
        free_vram_gb
        - moe_vram_safety_gb
        - shared_overhead_gb
        - raw_kv_reserve_gb
        - max(0.0, batch_vram_reserve_gb)
    )

    if usable_for_experts < 0:
        # Shared tensors fit but the desired KV/batch reservation does not.
        # Keep shared tensors on GPU, all experts in RAM, and let final context
        # sizing use the actual residual capacity rather than double-counting.
        return (
            999,
            n_layers,
            shared_overhead_gb,
            model_size_gb - shared_overhead_gb,
            False,
        )

    layers_on_gpu = int(usable_for_experts / per_layer_expert_gb)
    layers_on_gpu = max(0, min(n_layers, layers_on_gpu))
    # The caller supplies RAM already net of host safety/cache/runtime.
    # A context target is a preference, not permission to overcommit RAM:
    # move more experts to GPU if that removes the overcommit, sacrificing
    # KV capacity first — but keep a short working context. Otherwise the
    # historical RAM-overcommit warning beats a plan refused at the 2k floor.
    min_gpu_layers = max(0, n_layers - int(max(0.0, free_ram_gb) / per_layer_expert_gb))
    if min_gpu_layers > layers_on_gpu:
        floor_ctx = min(kv_reservation_ctx, MOE_MIN_WORKING_CTX)
        floor_absolute_gb, floor_fraction = _kv_headroom_reserve(
            floor_ctx, max(1, n_parallel), rope_scaling
        )
        floor_raw_kv_gb = (
            floor_absolute_gb
            if kv_to_ram
            else (kv_reserve_gb * floor_ctx / kv_reservation_ctx + floor_absolute_gb)
            / max(0.01, 1.0 - floor_fraction)
        )
        physical_expert_budget = (
            free_vram_gb
            - moe_vram_safety_gb
            - shared_overhead_gb
            - floor_raw_kv_gb
            - max(0.0, batch_vram_reserve_gb)
        )
        if min_gpu_layers * per_layer_expert_gb <= physical_expert_budget:
            layers_on_gpu = min(n_layers, min_gpu_layers)
    n_cpu_moe = n_layers - layers_on_gpu

    model_vram = shared_overhead_gb + layers_on_gpu * per_layer_expert_gb

    if n_cpu_moe == 0:
        # All experts on GPU.
        return 999, 0, model_size_gb, 0.0, True

    # Some experts on CPU — they live in RAM via mmap.
    model_ram = n_cpu_moe * per_layer_expert_gb
    return 999, n_cpu_moe, model_vram, model_ram, False


def _gpu_usable_cap_gb(gpu: "GPUInfo", is_primary: bool) -> float:
    """Per-card usable VRAM cap (GB) for multi-GPU placement.

    Keep a little headroom so the card never runs bone-dry, but make it
    PROPORTIONAL to the card size instead of a flat amount. A flat 3 GB
    on a 16 GB card is a ~19 % tax that strands several GB of the RX
    9070 XT on big MoE spreads (Basti's report #1), while the same 3 GB
    is trivial on a 32 GB card. We instead reserve a fraction of TOTAL
    VRAM — more on the secondary (it also drives desktop + OBS encode)
    than the primary — floored at a small minimum so a tiny card still
    keeps a safety margin. Then clamp by the card's *free* VRAM so we
    never plan to use memory other apps already hold ("inclusive was
    schon genutzt wird"), and never let the proportional reserve grow so
    large on a big card that it wastes more than the old flat value
    would have.

    Module-level (not nested in the spread section) because the MoE
    expert-placement budget must use the SAME caps: budgeting
    ``--n-cpu-moe`` against the raw combined free VRAM while the spread
    reserves per-card headroom overcommits by exactly that headroom and
    pushes the primary card to its physical limit.
    """
    total_gb = gpu.total_vram_mb / 1024.0
    frac = 0.06 if is_primary else 0.10  # 6 % primary, 10 % secondary
    floor = 1.0 if is_primary else 1.5  # GB, minimum breathing room
    cap_flat = 2.0 if is_primary else 3.0  # legacy flat reserve = ceiling
    headroom = min(cap_flat, max(floor, total_gb * frac))
    cap_by_total = total_gb - headroom
    free_gb = gpu.free_vram_mb / 1024.0
    usable = max(0.0, min(cap_by_total, free_gb))
    # A nearly-full peer should not be pulled into a new server for a token
    # amount of memory: doing so can OOM the already-running workload and makes
    # device visibility span both cards for no practical gain. The selected
    # primary is still allowed below this threshold because it may be an
    # explicit pin or the only viable device.
    if not is_primary and usable < 2.0:
        return 0.0
    return usable


def _visibility_env_for_gpus(
    gpus: List[GPUInfo], indices: List[int]
) -> Tuple[Dict[str, str], bool]:
    """Return backend-correct visibility selectors and remap status.

    ``indices`` are exact-runtime ordinals in the desired visible order. The
    boolean tells the caller whether those selectors remap the chosen devices
    to contiguous 0..N-1 indices (and therefore whether ``main_gpu`` may be
    reset to a visible-list position).
    """
    if not gpus or len(gpus) != len(indices):
        return {}, False
    backends = {
        str(g.runtime_backend or "").strip().lower() for g in gpus if g.runtime_backend
    }
    comma = ",".join(str(i) for i in indices)

    if len(backends) == 1:
        backend = next(iter(backends))
        if backend.startswith("cuda"):
            return {"CUDA_VISIBLE_DEVICES": comma}, True
        if backend.startswith("hip") or backend.startswith("rocm"):
            return {"HIP_VISIBLE_DEVICES": comma}, True
        if backend.startswith("vulkan"):
            return {"GGML_VK_VISIBLE_DEVICES": comma}, True
        if backend.startswith("sycl"):
            selector = ";".join(f"level_zero:{i}" for i in indices)
            return {"ONEAPI_DEVICE_SELECTOR": selector}, True
        # Metal/OpenVINO use different placement semantics; do not claim a
        # visibility remap that the backend does not provide.
        return {}, False

    if backends:
        # Mixed exact backends cannot share one ordinal namespace.
        return {}, False

    # Legacy/unprobeable build fallback. Emit every plausible selector for a
    # homogeneous vendor; inactive backends ignore their variable.
    vendors = {g.vendor.lower() for g in gpus}
    if vendors == {"amd"}:
        return {
            "HIP_VISIBLE_DEVICES": comma,
            "GGML_VK_VISIBLE_DEVICES": comma,
        }, True
    if vendors == {"nvidia"}:
        return {
            "CUDA_VISIBLE_DEVICES": comma,
            "GGML_VK_VISIBLE_DEVICES": comma,
        }, True
    if vendors == {"intel"}:
        return {
            "ONEAPI_DEVICE_SELECTOR": ";".join(f"level_zero:{i}" for i in indices),
            "GGML_VK_VISIBLE_DEVICES": comma,
        }, True
    return {}, False


def _slot_attention_mask(md: Dict[str, Any], eff_layers: int) -> Optional[List[bool]]:
    """Return per-cache-slot full-attention mask of length *eff_layers*, or None."""
    if not md or eff_layers <= 0:
        return None
    arch = str(md.get("general.architecture") or "").strip()
    if not arch:
        return None
    from scanner import metadata_expand_loop_array, metadata_layer_count

    n_phys = metadata_layer_count(md)
    if n_phys <= 0:
        return None

    pat = _metadata_arch_value(md, arch, ("attention.sliding_window_pattern",))
    if isinstance(pat, (list, tuple)) and pat:
        pat_list = list(pat)
        if n_phys > 1 and len(pat_list) < n_phys:
            pat_list = [pat_list[0]] * n_phys
        expanded = metadata_expand_loop_array(md, pat_list[:n_phys])
        if len(expanded) == eff_layers:
            return [not bool(is_swa) for is_swa in expanded]

    rec = _metadata_arch_value(md, arch, ("attention.recurrent_layers",))
    if isinstance(rec, (list, tuple)) and len(rec) >= n_phys:
        expanded = metadata_expand_loop_array(md, list(rec[:n_phys]))
        if len(expanded) == eff_layers:
            return [not bool(is_rec) for is_rec in expanded]

    kv_raw = _metadata_arch_value(md, arch, _KV_HEAD_COUNT_SUFFIXES)
    if isinstance(kv_raw, (list, tuple)) and len(kv_raw) >= n_phys:
        expanded = metadata_expand_loop_array(md, list(kv_raw[:n_phys]))
        if len(expanded) == eff_layers:
            try:
                ints = [int(v) for v in expanded]
            except (TypeError, ValueError):
                ints = []
            if ints and any(v == 0 for v in ints) and any(v > 0 for v in ints):
                return [v > 0 for v in ints]

    interval = _metadata_arch_int(md, arch, "full_attention_interval")
    if interval > 1 and eff_layers == n_phys:
        nextn = max(0, _metadata_arch_int(md, arch, "nextn_predict_layers"))
        trunk = max(0, n_phys - nextn)
        mask = [((i + 1) % interval == 0) for i in range(trunk)]
        mask.extend([True] * (n_phys - trunk))
        if any(mask):
            return mask
    return None


def _compute_slot_layer_gpu_bytes(
    *,
    md: Dict[str, Any],
    n_phys: int,
    placement_model_size_gb: float,
    is_moe_cfg: bool,
    n_cpu_moe: Optional[int],
    estimated_kv_gb: float,
    no_kv_offload: bool,
    recurrent_state_vram_gb: float,
    embedded_mtp_kv_gb: float = 0.0,
    last_gpu_mtp_compute_gb: float = 0.0,
    swa_kv_gb: float = 0.0,
) -> List[float]:
    """Build per-cache-slot GPU byte weights in llama.cpp split order.

    * For ``inkling2_loop`` (24 physical blocks -> 48 cache slots), slots
      ``0..n_phys-1`` hold all physical weights while slots ``n_phys..47``
      share weights (``0.0`` weight bytes) and hold only their own KV and
      ``shortconv`` cache.
    * For hybrid / interleaved models, full-attention KV is assigned to actual
      full-attention slots rather than smeared across SSM/SWA layers.
    * Embedded MTP F16 KV and QSA MTP compute buffers are placed onto the
      trailing ``nextn_predict_layers`` slot(s) where llama.cpp allocates them.
    """
    from scanner import metadata_effective_layer_count

    eff_layers = metadata_effective_layer_count(md) if md else n_phys
    if eff_layers <= 0:
        eff_layers = n_phys
    if eff_layers <= 0 or n_phys <= 0:
        return []

    arch = str((md or {}).get("general.architecture") or "").strip().lower()
    is_looped = eff_layers > n_phys
    if is_moe_cfg:
        cpu_moe_layers = min(n_phys, n_cpu_moe or 0)
        raw_blk = (md or {}).get("__block_bytes_by_layer__")
        raw_exp = (md or {}).get("__moe_expert_bytes_by_layer__")
        if (
            isinstance(raw_blk, list)
            and isinstance(raw_exp, list)
            and len(raw_blk) == n_phys
            and len(raw_exp) == n_phys
            and all(isinstance(v, int) and v >= 0 for v in raw_blk)
            and all(isinstance(v, int) and v >= 0 for v in raw_exp)
            and sum(raw_blk) > 0
        ):
            weight_slots = [0.0] * eff_layers
            for li in range(n_phys):
                blk_gb = raw_blk[li] / (1024.0**3)
                exp_gb = raw_exp[li] / (1024.0**3)
                non_exp_gb = max(0.0, blk_gb - exp_gb)
                weight_slots[li] = non_exp_gb + (
                    0.0 if li < cpu_moe_layers else exp_gb
                )
            # Output head (output.weight + output_norm.weight) resides on the
            # last physical layer's device in llama.cpp layer split.
            emb_gb = max(
                0, int((md or {}).get("__input_embedding_bytes__", 0) or 0)
            ) / (1024.0**3)
            blk_total_gb = sum(raw_blk) / (1024.0**3)
            root_output_gb = max(0.0, placement_model_size_gb - blk_total_gb - emb_gb)
            if root_output_gb > 0.0 and n_phys > 0:
                weight_slots[n_phys - 1] += root_output_gb
        else:
            shared_gb = placement_model_size_gb * 0.08
            per_layer_expert = max(
                0.001, (placement_model_size_gb - shared_gb) / n_phys
            )
            light_gb = shared_gb / n_phys
            weight_slots = [
                (
                    light_gb + (0.0 if li < cpu_moe_layers else per_layer_expert)
                    if li < n_phys
                    else 0.0
                )
                for li in range(eff_layers)
            ]
    else:
        per_layer_w = placement_model_size_gb / n_phys
        weight_slots = [
            per_layer_w if li < n_phys else 0.0 for li in range(eff_layers)
        ]

    # KV distribution across slots.
    kv_slots = [0.0] * eff_layers
    total_kv_gb = 0.0 if no_kv_offload else max(0.0, estimated_kv_gb)
    nextn = (
        max(0, _metadata_arch_int(md, arch, "nextn_predict_layers"))
        if (arch and embedded_mtp_kv_gb > 0)
        else 0
    )
    nextn = min(nextn, eff_layers)
    mtp_kv_gb = min(total_kv_gb, max(0.0, embedded_mtp_kv_gb)) if nextn > 0 else 0.0
    trunk_kv_gb = max(0.0, total_kv_gb - mtp_kv_gb)
    trunk_end = eff_layers - nextn if nextn > 0 else eff_layers

    attn_mask = _slot_attention_mask(md, eff_layers)
    if trunk_kv_gb > 0:
        if attn_mask is not None:
            trunk_attn_idx = [i for i in range(trunk_end) if attn_mask[i]]
            if trunk_attn_idx:
                share = trunk_kv_gb / len(trunk_attn_idx)
                for i in trunk_attn_idx:
                    kv_slots[i] += share
            elif trunk_end > 0:
                share = trunk_kv_gb / trunk_end
                for i in range(trunk_end):
                    kv_slots[i] += share
        elif trunk_end > 0:
            share = trunk_kv_gb / trunk_end
            for i in range(trunk_end):
                kv_slots[i] += share

    if mtp_kv_gb > 0 and nextn > 0:
        share = mtp_kv_gb / nextn
        for i in range(eff_layers - nextn, eff_layers):
            kv_slots[i] += share

    if is_looped and swa_kv_gb > 0 and not no_kv_offload and attn_mask is not None:
        swa_idx = [i for i, is_full in enumerate(attn_mask) if not is_full]
        if swa_idx:
            share = swa_kv_gb / len(swa_idx)
            for i in swa_idx:
                kv_slots[i] += share

    # Recurrent state distribution across slots.
    rec_slots = [0.0] * eff_layers
    rec_gb = max(0.0, recurrent_state_vram_gb)
    if rec_gb > 0:
        all_layer_rec = arch in {
            "inkling2",
            "inkling2_loop",
            "falcon_h1",
            "falcon-h1",
            "zaya1",
        }
        if not all_layer_rec and attn_mask is not None:
            rec_idx = [i for i, is_full in enumerate(attn_mask) if not is_full]
            if rec_idx:
                share = rec_gb / len(rec_idx)
                for i in rec_idx:
                    rec_slots[i] += share
            else:
                share = rec_gb / eff_layers
                rec_slots = [share] * eff_layers
        else:
            share = rec_gb / eff_layers
            rec_slots = [share] * eff_layers

    result = [
        weight_slots[i] + kv_slots[i] + rec_slots[i] for i in range(eff_layers)
    ]
    if last_gpu_mtp_compute_gb > 0:
        tail = max(1, nextn)
        share = last_gpu_mtp_compute_gb / tail
        for i in range(eff_layers - tail, eff_layers):
            result[i] += share
    return result


def _split_layers_by_bytes(layer_bytes: List[float], caps: List[float]) -> List[int]:
    """Assign contiguous front-to-back layer ranges to devices so each
    card's BYTE load fills it proportionally to its usable capacity —
    and never exceeds the cap where avoidable.

    Why this exists: llama.cpp interprets ``--tensor-split`` as a
    LAYER-COUNT proportion, not a byte proportion. Layer ``il`` goes to
    the device whose normalised cumulative split bucket contains
    ``il / n_layers`` — device 0 receives the FIRST chunk of layers
    (verified against b9859 ``src/llama-model.cpp``). Meanwhile
    ``--n-cpu-moe N`` strips the expert tensors of the FIRST N layers
    to CPU (``common/arg.cpp``: ``llm_ffn_exps_block_regex(i)`` for
    i < N), so those front layers keep only tiny attention/norm tensors
    in VRAM while layers N.. carry the full expert weight.

    Per-layer GPU bytes are therefore wildly non-uniform, and emitting a
    byte-proportional FRACTION mis-places bytes badly: on Basti's
    step-3.7-Flash run the RX 9070 XT (Vulkan device 0) received only
    expert-stripped front layers and idled at ~8/16 GB while the R9700
    was pushed to its limit — exactly the stranded-VRAM problem the
    capacity-fill strategy was meant to solve.

    This helper solves the inverse problem: given the actual per-layer
    GPU byte weights (in layer order 0..L-1) and per-device capacity
    caps (in VISIBLE device order — the device that receives layer 0
    first), it returns the layer COUNT each device should get. Those
    counts are emitted directly as ``--tensor-split`` values; llama.cpp
    normalises them, so the counts reproduce themselves exactly (up to
    ±1 rounding) and the byte distribution lands as planned.

    With uniform per-layer bytes (dense, or MoE with n_cpu_moe == 0)
    this degenerates to a capacity-proportional layer split — identical
    to the previous fraction-based behaviour.

    Granularity note: layers are indivisible, so when no contiguous
    assignment satisfies every cap exactly (a single expert layer can
    weigh 1.5+ GB), the residual overshoot — strictly less than one
    layer — remains on the LAST device after the fix-up pass. The caps
    already contain per-card headroom (_gpu_usable_cap_gb), so a
    sub-layer overshoot eats reserved breathing room, never the
    physical VRAM limit.
    """
    n_dev = len(caps)
    n_lay = len(layer_bytes)
    counts = [0] * n_dev
    if n_dev == 0 or n_lay == 0:
        return counts
    total_bytes = sum(layer_bytes)
    total_cap = sum(caps)
    if total_bytes <= 0 or total_cap <= 0:
        # Degenerate input — even layer split so we never emit all-zeros.
        base = n_lay // n_dev
        counts = [base] * n_dev
        counts[-1] += n_lay - base * n_dev
        return counts

    # Per-device byte target = capacity-proportional share of the total.
    targets = [total_bytes * (c / total_cap) for c in caps]

    # Front-fill: walk the layers in order, giving each device layers
    # until its byte target (or hard cap) is reached. The boundary layer
    # is taken only if doing so lands CLOSER to the target than stopping
    # short — this keeps the split balanced when one heavy expert layer
    # straddles the boundary.
    i = 0
    for j in range(n_dev - 1):
        acc = 0.0
        while i < n_lay:
            w = layer_bytes[i]
            if acc + w > caps[j] + 1e-9:
                break
            if acc + w > targets[j] and (acc + w - targets[j]) >= (targets[j] - acc):
                break
            acc += w
            counts[j] += 1
            i += 1
    counts[-1] = n_lay - i

    # Fix-up pass: if a later device ended up over its cap (the remainder
    # after front-filling can be heavier than the last card holds when the
    # heavy expert layers all sit at the back), shift boundary layers
    # backward onto earlier devices that still have spare capacity. Only
    # adjacent moves are possible because assignments must stay contiguous.
    def _dev_bytes(j: int) -> float:
        start = sum(counts[:j])
        return sum(layer_bytes[start : start + counts[j]])

    for _ in range(n_lay):
        moved = False
        for j in range(n_dev - 1):
            if counts[j + 1] > 0 and _dev_bytes(j + 1) > caps[j + 1] + 1e-9:
                boundary = sum(counts[: j + 1])
                w = layer_bytes[boundary]
                if _dev_bytes(j) + w <= caps[j] + 1e-9:
                    counts[j] += 1
                    counts[j + 1] -= 1
                    moved = True
        if not moved:
            break

    return counts


# ---- Turbo-Quant labels --------------------------------------------------
# The TurboQuant family of forks (TheTom/turboquant_plus,
# AtomicBot/atomic-llama-cpp-turboquant, spiritbuun/buun-llama-cpp)
# adds three new -ctk / -ctv labels that pack the KV-cache much
# tighter than the stock f16 → q4_0 ladder:
#
#     turbo4   ~3.8× vs F16   (4-bit, highest accuracy, default fallback)
#     turbo3   ~4.3× vs F16   (3-bit, the "sweet spot" — recommended default)
#     turbo2   ~6.4× vs F16   (2-bit, max compression, quality drops)
#
# We map upstream quant choices to their turbo equivalent **at the
# bit-width tier the algorithm already picked** — q8_0 → turbo4 (both
# are the "high-accuracy" tier), q5_0 → turbo3 (mid), q4_0 → turbo3
# (low, but turbo3 is still measurably better than q4_0 at long ctx).
# turbo2 is intentionally not auto-selected; users who really want it
# pick it manually in the Expert panel.
_TURBO_QUANT_MAP: Dict[str, str] = {
    "f16": "turbo4",  # if someone runs f16 on a turbo fork, give them headroom
    "q8_0": "turbo4",  # 4-bit, ~3.8x, highest-accuracy turbo tier
    "q5_0": "turbo3",  # 3-bit, ~4.3x, the canonical default
    "q5_1": "turbo3",
    "q4_0": "turbo3",  # 3-bit beats q4_0 noticeably at long context
    "q4_1": "turbo3",
    "iq4_nl": "turbo3",
}


def _turbo_quant_for(label: str) -> str:
    """Map a normal KV quant label to its TurboQuant equivalent.

    Falls back to the input label when no mapping is known — that keeps
    Turbo a *safe* toggle: the worst case is "same quant as before".
    """
    return _TURBO_QUANT_MAP.get(label.lower(), label)


def _auto_kv_requires_f16(model: ModelEntry, flash_attn: bool) -> str:
    """Known upstream restrictions, not a quality preference or profile hint.

    b10839 requires FA for quantised V and 32-element-aligned head dimensions
    for Q8/Q4. Inspect scalar, broadcast and per-layer GGUF dimensions; leave
    unknown dimensions to the runtime instead of inventing incompatibility.
    Keep the automatic pair symmetric for MLA/default CUDA compatibility.
    """
    if not flash_attn:
        return "Flash Attention is disabled; quantised V cache is unsupported"
    md = model.metadata or {}
    arch = model.architecture
    for side in ("key", "value"):
        for suffix in (f"attention.{side}_length", f"attention.{side}_length_swa"):
            value = _metadata_arch_value(md, arch, (suffix,))
            values = value if isinstance(value, list) else [value]
            if value is None and suffix.endswith("_length"):
                heads = _metadata_arch_int(md, arch, "attention.head_count")
                embd = _metadata_arch_int(md, arch, "embedding_length")
                values = [embd // heads] if heads > 0 and embd > 0 else []
            for dim in values:
                try:
                    n = int(dim)
                except (TypeError, ValueError):
                    continue
                if n > 0 and n % 32:
                    return f"{suffix}={n} is not aligned to Q8/Q4's 32-element blocks"
    return ""


def _pick_kv_quant(
    profile_recommended: str,
    target_ctx: int,
    base_kv_per_token_mb: float,
    kv_budget_gb: float,
    model_max_ctx: int = 0,  # native_ctx aus GGUF-Metadata (0 = keine Begrenzung)
    *,
    turbo: bool = False,
    asymmetric: bool = True,  # Vulkan b9106+ supports asymmetric FA
    base_k_per_token_mb: Optional[float] = None,
    base_v_per_token_mb: Optional[float] = None,
    force_cache_k: Optional[str] = None,
    force_cache_v: Optional[str] = None,
    allow_q2_fallback: bool = False,
    q2_label: str = Q2_KV_CANONICAL_TYPE,
) -> Tuple[str, str]:
    """Prefer symmetric Q8_0; use Q4_0 only when Q8 cannot hold the target.

    When ``allow_q2_fallback=True`` (opt-in experimental Q2_1/Q2_0M on verified
    CPU/Vulkan builds when ``turbo=False``), the ladder extends cleanly after
    Q4_0: ``(q8_0, q8_0) → (q4_0, q4_0) → (q4_0, q2) → (q2, q2)``.
    Auto never degrades to Q2 if Q4 fits, and tries asymmetric ``K=q4_0 / V=q2``
    (much lower KLD) before dropping both sides to Q2.

    Exact mirror of ``formal/AutoTunerFormal/KvPolicy.lean``.
    """
    # Beschränke target_ctx auf Modell-Maximum wenn nötig.
    if model_max_ctx > 0 and target_ctx > model_max_ctx:
        target_ctx = model_max_ctx

    # Read the legacy arguments so static analyzers and third-party wrappers
    # can keep calling the old signature without implying they affect Auto.
    _ = profile_recommended, asymmetric
    if allow_q2_fallback and not turbo:
        q2_tok = (
            str(q2_label or Q2_KV_CANONICAL_TYPE).strip().lower()
            or Q2_KV_CANONICAL_TYPE
        )
        pairs: Tuple[Tuple[str, str], ...] = (
            (
                force_cache_k or DEFAULT_KV_CACHE_TYPE,
                force_cache_v or DEFAULT_KV_CACHE_TYPE,
            ),
            (
                force_cache_k or KV_CAPACITY_FALLBACK_TYPE,
                force_cache_v or KV_CAPACITY_FALLBACK_TYPE,
            ),
            (force_cache_k or KV_CAPACITY_FALLBACK_TYPE, force_cache_v or q2_tok),
            (force_cache_k or q2_tok, force_cache_v or q2_tok),
        )
    else:
        pairs = tuple(
            (force_cache_k or quant, force_cache_v or quant)
            for quant in (DEFAULT_KV_CACHE_TYPE, KV_CAPACITY_FALLBACK_TYPE)
        )

    budget_mb = kv_budget_gb * 1024 * 0.98

    # When the user enabled Turbo-KV, the quants we are about to test
    # are NOT the labels that will actually end up in the cmd line —
    # we map (q8_0, q5_0, q4_0) → (turbo4, turbo3, turbo3) just below.
    # The Turbo labels are denser than their q-counterparts, so the
    # budget check has to use the turbo factor or the AutoTuner will
    # leave a lot of context on the table (Basti's complaint: "the
    # token count doesn't change when switching to Turbo").
    def _per_token_for_pair(k_label: str, v_label: str) -> float:
        if turbo:
            k_label = _turbo_quant_for(k_label)
            v_label = _turbo_quant_for(v_label)
        k_factor = kv_quant_factor(k_label)
        v_factor = kv_quant_factor(v_label)
        if (
            base_k_per_token_mb is not None
            and base_v_per_token_mb is not None
            and base_k_per_token_mb + base_v_per_token_mb > 0
        ):
            return base_k_per_token_mb * k_factor + base_v_per_token_mb * v_factor
        return base_kv_per_token_mb * (k_factor + v_factor) / 2

    for k, v in pairs:
        per_tok = _per_token_for_pair(k, v)
        if per_tok <= 0:
            chosen_k, chosen_v = k, v
            break
        max_fit = int(budget_mb / per_tok)
        if max_fit >= target_ctx:
            chosen_k, chosen_v = k, v
            break
    else:
        # Nothing in the table fit — fall back to the most aggressive entry.
        chosen_k, chosen_v = pairs[-1]

    if turbo:
        chosen_k = _turbo_quant_for(chosen_k)
        chosen_v = _turbo_quant_for(chosen_v)

    return chosen_k, chosen_v


def _kv_headroom_reserve(
    target_ctx: int,
    n_parallel: int,
    rope_scaling: bool,
) -> Tuple[float, float]:
    """KV-budget headroom to withhold so very long context (especially
    under YaRN rope-scaling) never fills VRAM/RAM to 99.5 % and OOMs the
    compute buffer.

    Returns ``(absolute_gb, fractional)``:
      * ``absolute_gb`` — per-slot compute-buffer / flash-attention
        workspace + Vulkan/ROCm staging reserve.
      * ``fractional``  — covers cumulative per-token KV estimation drift
        and long-context scratch; grows with ``target_ctx`` and is
        amplified under YaRN.

    Root cause this fixes: the KV budget historically left only the thin
    performance-target safety band (0.15–0.30 GB) plus a 0.5 % rounding
    factor. At ~1 M tokens the GPU compute buffer alone reaches several
    GB, so ``vkAllocateMemory`` failed ("Vulkan buffer error") and the
    server crashed on the next attempt. The reserve is modest at short
    context (so we don't waste headroom) and meaningful at long context
    (so every mode — throughput / balanced / safe / low_vram — stays
    safe instead of driving the card to the brink of OOM).
    """
    slots = max(1, n_parallel)
    # ~0.6 GB/slot covers the FA workspace + Vulkan/ROCm staging buffers
    # that llama.cpp allocates on top of the KV cache.
    absolute_gb = 0.6 * slots

    # 3 % baseline, rising on a log2 scale with context
    # (3 % → ~6.6 % at 256k → ~9 % at 1 M), capped at 15 % (20 % YaRN).
    if target_ctx > 0:
        steps = max(0.0, math.log2(target_ctx / 32768.0))
        fractional = 0.03 + 0.06 * (steps / 5.0)
    else:
        fractional = 0.03
    fractional = min(max(fractional, 0.03), 0.15)
    if rope_scaling:
        # YaRN amplifies the attention/RoPE init scratch and makes the
        # per-token KV estimate slightly less certain at extreme lengths.
        fractional = min(fractional * 1.35, 0.20)

    return round(absolute_gb, 2), round(fractional, 3)


def _usable_kv_budget_after_headroom(
    raw_budget_gb: float,
    target_ctx: int,
    n_parallel: int,
    rope_scaling: bool,
) -> float:
    """Apply the same compute/scratch reserve to any candidate KV budget."""
    absolute_gb, fractional = _kv_headroom_reserve(target_ctx, n_parallel, rope_scaling)
    raw_budget_gb = max(0.0, raw_budget_gb)
    return max(0.0, raw_budget_gb - absolute_gb - fractional * raw_budget_gb)


def _solve_max_fit_ctx_with_headroom(
    raw_budget_gb: float,
    per_tok_mb: float,
    n_parallel: int,
    rope_scaling: bool,
    *,
    apply_headroom: bool = True,
) -> int:
    """Return the largest context ``c`` that fits ``raw_budget_gb`` monotonically.

    Because ``_kv_headroom_reserve(c)`` grows with ``c``, evaluating headroom at
    an unachievable ``user_ctx`` (e.g. 1M when only 450k fits) shrinks the
    usable budget and makes ``max_fit_ctx`` *decrease* as ``user_ctx`` rises.
    Solving the fixed point ``c * per_tok_mb / 1024 <= usable(c) * 0.995``
    guarantees a strictly monotonic upper bound independent of ``user_ctx``.
    """
    raw_budget_gb = max(0.0, raw_budget_gb)
    if per_tok_mb <= 0.0 or raw_budget_gb <= 0.0:
        return 0
    hi = int((raw_budget_gb * 1024.0 * 0.995) / per_tok_mb)
    if not apply_headroom or hi <= 0:
        return max(0, hi)

    def _fits(c: int) -> bool:
        usable = _usable_kv_budget_after_headroom(
            raw_budget_gb, max(2048, c), n_parallel, rope_scaling
        )
        return (c * per_tok_mb) <= (usable * 1024.0 * 0.995)

    if _fits(hi):
        return hi
    if not _fits(1):
        return 0
    lo = 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _fits(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


# ---------------------------------------------------------------------------
# mlock safety


def effective_load_mode(config: "TunedConfig") -> Optional[str]:
    """Return the normalized llama.cpp load mode for a tuned configuration."""
    mode = str(getattr(config, "load_mode", "auto") or "auto").strip().lower()
    if mode in {"none", "mmap", "mlock", "mmap+mlock", "dio"}:
        return mode
    # Legacy configs/snapshots used two independent checkboxes. Preserve their
    # intended combinations while moving command generation to --load-mode.
    if bool(getattr(config, "mlock", False)):
        return "mlock" if bool(getattr(config, "no_mmap", False)) else "mmap+mlock"
    if bool(getattr(config, "no_mmap", False)):
        return "none"
    return None


def _mlock_unsafe_with_gpu(
    system: SystemInfo,
    force_mlock: bool,
    binary: Optional[str] = None,
) -> bool:
    """True when enabling a locking load mode may abort this llama.cpp build.

    The old Vulkan pinned-host-buffer crash is conservatively assumed for
    unknown/older binaries. b10151's split load-mode implementation is allowed:
    both ``mlock`` and ``mmap+mlock`` were live-tested on Windows/Vulkan.
    """
    if not system.gpus or force_mlock:
        return False
    build = _probe_binary_build_number(binary) if binary else None
    return build is None or build < _MIN_DISTINCT_MLOCK_BUILD


def veto_unsafe_mlock(
    config: "TunedConfig",
    system: SystemInfo,
    force_mlock: bool = False,
    binary: Optional[str] = None,
) -> bool:
    """Final safety net for locking modes on old/unprobeable GPU builds."""
    mode = effective_load_mode(config)
    if mode in {"mlock", "mmap+mlock"} and _mlock_unsafe_with_gpu(
        system, force_mlock, binary
    ):
        config.load_mode = "auto"
        config.mlock = False
        config.no_mmap = False
        return True
    return False


# ---------------------------------------------------------------------------
# Main entry


def _compute_config(
    model: ModelEntry,
    system: SystemInfo,
    profile: ModelProfile,
    draft_model: Optional[ModelEntry] = None,
    user_ctx: Optional[int] = None,
    ram_safety_gb: Optional[float] = None,
    vram_safety_gb: Optional[float] = None,
    force_mlock: bool = False,
    perf_target: Optional[PerformanceTarget] = None,
    mode: str = "chat",
    *,
    # ---- Expert-mode (auto-cascade) overrides --------------------------
    # When any of these is set, the AutoTuner respects the user-supplied
    # value and lets the rest of the configuration cascade around it.
    # Manual mode bypasses compute_config entirely and builds a
    # TunedConfig directly from widget values, so these only apply to
    # the cascading Auto branch of the Expert panel.
    turbo_kv: bool = False,  # Map quants → TurboQuant equivalents
    force_cache_k: Optional[str] = None,  # Pin K-quant; ctx adjusts
    force_cache_v: Optional[str] = None,  # Pin V-quant; ctx adjusts
    force_flash_attn: Optional[bool] = None,  # KV compatibility must cascade
    force_ngl: Optional[int] = None,  # Pin layer offload count
    force_n_cpu_moe: Optional[int] = None,  # Pin MoE CPU-layer count
    force_n_parallel: Optional[int] = None,  # Pin --parallel slot count
    force_draft_n_max: Optional[int] = None,  # Pin speculative rollback depth
    force_rope_scale: Optional[bool] = None,  # Force YaRN on/off
    force_expert_used_count: Optional[int] = None,  # Pin active MoE experts (--override-kv)
    force_indexer_top_k: Optional[int] = None,  # Pin sparse-attn indexer top_k (--override-kv)
    force_yarn_attn_factor: Optional[float] = None,  # Pin --yarn-attn-factor (<=0 = auto)
    # ---- GPU priority overrides ----------------------------------------
    # Optional mapping of GPU name → user-assigned priority (≥1).
    # When provided, the GPU with the highest priority×VRAM score is
    # selected as the primary compute device (main_gpu). Priorities are
    # read from autotuner_settings.json → gpu_overrides.priority and
    # exposed through app_settings.get_gpu_priorities(). When absent or
    # None, pure VRAM size determines the primary GPU (legacy behaviour).
    gpu_priorities: Optional[Dict[str, int]] = None,
    # ---- Hard GPU pin --------------------------------------------------
    # Optional GPU *name* the user wants this server to boot on EXCLUSIVELY.
    # When set (and the named card is present) it overrides both the
    # priority×VRAM primary selection AND the free-VRAM demotion below:
    # the model is pinned to that single card and every other GPU is hidden
    # via the visibility env vars. This is the "du hast jetzt auf der GPU
    # only zu booten die ich bestimme" escape hatch — used when launching a
    # second server so the user can send it to the still-empty card instead
    # of letting it pile onto an already-full one. Matched case-insensitively
    # against GPUInfo.name; an unknown name is ignored (falls back to auto).
    force_gpu: Optional[str] = None,
    # ---- mmproj host-RAM offload (``--no-mmproj-offload``) -------------
    # When True the multimodal projector is forced to stay in system RAM
    # instead of being offloaded to the GPU. The projector size then shows
    # up as ``vision_ram_gb`` (and is subtracted from the RAM budget)
    # rather than ``vision_vram_gb``. build_command emits the flag only
    # when an mmproj is actually loaded AND this is True.
    no_mmproj_offload: bool = False,
    # ---- Host-memory prompt cache (``--cache-ram``) --------------------
    # Size of the host-RAM prompt cache in MiB. Semantics:
    #   * positive -> reserve exactly that many MiB;
    #   * 0        -> cache disabled (--cache-ram 0), no RAM reservation;
    #   * -1        -> legacy "unlimited"; planned conservatively as a
    #     PROMPT_CACHE_UNLIMITED_RESERVE_GB reservation so the RAM budget
    #     never silently explodes. build_command emits the resolved value
    #     (unless an explicit caller override is supplied).
    prompt_cache_ram_mib: int = PROMPT_CACHE_RAM_MIB_DEFAULT,
    # ---- Runtime capability & storage context (v5.6.8) -----------------
    # Optional selected llama-server binary (or pre-probed RuntimeCapabilities)
    # and GGUF StorageInfo. When omitted, experimental upstream features
    # (--moe-cache-host-mib, Q2_1/Q2_0M auto fallback) fail closed safely.
    runtime_binary: Optional[str] = None,
    runtime_capabilities: Optional[RuntimeCapabilities] = None,
    storage_info: Optional[StorageInfo] = None,
    # Explicit opt-in for experimental Q2_1/Q2_0M KV fallback (PR #33243,
    # CPU + Vulkan only, 64-element head alignment).
    experimental_q2_kv: bool = False,
    # MoE cache controls: mainline --moe-cache-mib / --moe-cache-cpu-share and
    # experimental PR #33248 --moe-cache-host-mib (SSD -> RAM -> GPU cache).
    moe_cache_auto: bool = False,
    moe_cache_mib: int = 0,
    moe_cache_host_enabled: bool = False,
    moe_cache_host_mib: int = 0,
    moe_cache_cpu_share: float = 0.0,
    # Optional explicit drafter KV cache quantization pins.
    force_draft_cache_k: Optional[str] = None,
    force_draft_cache_v: Optional[str] = None,
    # Unified-KV preference for --parallel > 1 ("auto" | "on" | "off").
    kv_unified: str = "auto",
    # Other AutoTuner-managed llama-server records; still-loading instances
    # (ready=False) are subtracted from free VRAM/RAM without double-counting
    # already-ready servers.
    running_servers: Optional[List[Dict[str, Any]]] = None,
) -> TunedConfig:
    """Compute a TunedConfig that fits this model on this system.

    Priority order for VRAM allocation:
      1. Vision model (mmproj) — always placed on GPU first
      2. Draft model (speculative decoding) — always placed on GPU first
      3. Main model (weights + KV cache)

    The ``perf_target`` argument controls the safety/headroom regime
    (see ``performance_target.py``). If ``None``, it is resolved from
    ``profile.performance_target`` — falling back to "balanced" if the
    profile doesn't specify one. Callers (CLI, GUI) typically resolve
    the target themselves so a user override beats the YAML default.

    Explicit ``ram_safety_gb`` / ``vram_safety_gb`` arguments still win
    over the perf_target's values; pass ``None`` (the default) to use
    whatever the resolved target prescribes.

    Expert overrides (keyword-only)
    --------------------------------
    These are exposed primarily for the GUI's Expert panel. The plain
    CLI path keeps using the auto-tuned defaults — only set these when
    you have a specific reason to pin a value. The cascading rule:
    *whatever you pin stays; everything not pinned recomputes around it*.
    """
    # ---- Resolve performance target. Caller-supplied wins; otherwise we
    # fall back to whatever the profile recommends (or "balanced").
    if perf_target is None:
        perf_target = resolve_performance_target(
            cli_choice=None,
            profile_choice=getattr(profile, "performance_target", "") or None,
        )

    # Subtract planned memory of any concurrently-loading server instances
    # without double-counting already-ready servers reflected in OS counters.
    if running_servers:
        system = adjust_system_for_running_servers(system, running_servers)

    runtime_caps: Optional[RuntimeCapabilities] = (
        runtime_capabilities
        if runtime_capabilities is not None
        else (probe_runtime_capabilities(runtime_binary) if runtime_binary else None)
    )

    # ---- Apply the target's safety values where the caller didn't override.
    if ram_safety_gb is None:
        ram_safety_gb = perf_target.ram_safety_gb
    if vram_safety_gb is None:
        vram_safety_gb = perf_target.dense_vram_safety_gb

    # Number of parallel inference slots — always passed as --parallel N
    # to llama-server to prevent auto-detection from over-provisioning KV.
    # In llama.cpp, -c sets the TOTAL KV buffer across all N slots (shared
    # via --kv-unified or divided per slot as n_ctx_seq = GGML_PAD(c/N, 256)).
    _early_cap_notes: List[str] = []
    n_parallel_forced = force_n_parallel is not None
    n_parallel: int = (
        max(1, int(force_n_parallel))
        if force_n_parallel is not None
        else max(1, perf_target.n_parallel)
    )
    n_parallel_clamped = False
    _model_arch_norm = str(
        model.architecture or (model.metadata or {}).get("general.architecture") or ""
    ).strip().lower()
    if is_kolibri11_model(model) and n_parallel != 1:
        # PR #32891's Kolibri-1.1 / Bienenelfe-1.1 sparse attention graph asserts
        # a single KV stream (`GGML_ASSERT(k->ne[3] == 1)`).
        _early_cap_notes.append(
            f"Clamped --parallel {n_parallel} to 1: Kolibri-1.1 / Bienenelfe-1.1 "
            "requires a single KV stream (GGML_ASSERT(k->ne[3] == 1))."
        )
        n_parallel = 1
        n_parallel_clamped = True
    elif is_enc_dec_model(model) and n_parallel != 1:
        _early_cap_notes.append(
            f"Clamped --parallel {n_parallel} to 1: {_model_arch_norm or 'encoder-decoder'} "
            "supports single-stream execution only."
        )
        n_parallel = 1
        n_parallel_clamped = True

    has_gpu = bool(system.gpus) and system.total_vram_gb > 1
    unified_memory = bool(getattr(system, "has_unified_memory", False))
    free_vram = max(0.0, system.free_vram_gb)
    n_layers = model.n_layers
    model_arch = str((model.metadata or {}).get("general.architecture") or "").lower()
    _expert_ov_info = model_expert_override_info(model)
    resolved_expert_used: Optional[int] = None
    if force_expert_used_count is not None:
        try:
            _req_exp = int(force_expert_used_count)
        except (TypeError, ValueError):
            _req_exp = 0
        if _req_exp > 0 and _expert_ov_info["overridable"]:
            resolved_expert_used = max(
                _expert_ov_info["min"], min(_expert_ov_info["max"], _req_exp)
            )
    _indexer_ov_info = model_indexer_top_k_info(model)
    resolved_indexer_top_k: Optional[int] = None
    if force_indexer_top_k is not None:
        try:
            _req_topk = int(force_indexer_top_k)
        except (TypeError, ValueError):
            _req_topk = 0
        if _req_topk > 0 and _indexer_ov_info["supported"]:
            resolved_indexer_top_k = align_indexer_top_k(
                _req_topk,
                kpool=_indexer_ov_info["kpool"],
                minimum=_indexer_ov_info["min"],
            )
    resolved_yarn_attn_factor = normalize_yarn_attn_factor(force_yarn_attn_factor)
    kv_unified_mode = str(kv_unified or "auto").strip().lower()
    if kv_unified_mode not in {"auto", "on", "off"}:
        kv_unified_mode = "auto"
    _raw_kpool = _metadata_arch_int(
        model.metadata or {}, model_arch, "attention.indexer.kpool"
    )
    _is_sparse_kpool = (
        model_arch in {"qwen4exp", "glm5-next", "glm5next"}
        or (
            bool(_indexer_ov_info.get("supported"))
            and int(_indexer_ov_info.get("kpool") or 0) > 1
        )
        or _raw_kpool > 0
    )
    _is_hy_v4_flash = model_arch == "hy_v4_flash"
    _is_minimax_m3 = model_arch in {"minimax-m3", "minimax_m3"}
    if n_parallel <= 1:
        kv_unified_effective = kv_unified_mode == "on"
    elif kv_unified_mode == "on":
        kv_unified_effective = True
        if _is_minimax_m3:
            _early_cap_notes.append(
                "MiniMax-M3 requires non-unified KV when --parallel > 1 "
                "(streams_ok = !kv_unified)."
            )
    elif kv_unified_mode == "off":
        kv_unified_effective = _is_hy_v4_flash
        if _is_hy_v4_flash:
            _early_cap_notes.append(
                "llama.cpp forces --kv-unified on hy_v4_flash when --parallel > 1."
            )
        elif _is_sparse_kpool:
            _early_cap_notes.append(
                "Disabling --kv-unified with --parallel > 1 disables fused K-pool "
                "KV reuse (auto_fkvr) on sparse-indexer architectures."
            )
    else:
        kv_unified_effective = bool(_is_sparse_kpool or _is_hy_v4_flash)

    slot_multiplier = n_parallel if (n_parallel > 1 and not kv_unified_effective) else 1
    _qwen_build: Optional[int] = (
        runtime_caps.build_number
        if (runtime_caps is not None and runtime_caps.build_number is not None)
        else None
    )
    placement_model_size_gb = model.placement_size_gb
    expert_bytes = (model.metadata or {}).get("__moe_expert_bytes_by_layer__")
    scanned_expert_layer_gb: Optional[List[float]] = None
    if (
        isinstance(expert_bytes, list)
        and len(expert_bytes) == n_layers
        and all(isinstance(v, int) and v >= 0 for v in expert_bytes)
        and 0 < sum(expert_bytes) <= model.size_bytes
    ):
        scanned_expert_layer_gb = [v / (1024**3) for v in expert_bytes]
    expert_layer_gb = None
    # Exact prefix placement (and its hard RAM refusal) was validated only
    # for the adaptive low-memory class; every other system keeps the
    # historical heuristic, which warns about RAM overcommit instead.
    if (
        (model.metadata or {}).get("__exact_moe_placement__")
        and scanned_expert_layer_gb is not None
    ):
        expert_layer_gb = scanned_expert_layer_gb
    input_ram_gb = 0.0
    cpu_tied_output = False
    if expert_layer_gb is not None and has_gpu:
        input_ram_gb = (
            max(0, int(model.metadata.get("__input_embedding_bytes__", 0))) / 1024**3
        )
        if model.metadata.get("__tied_output_embedding__"):
            cpu_tied_output = bool(model.metadata.get("__prefer_cpu_tied_output__"))
            if not cpu_tied_output:
                # Input embeddings stay on CPU. A tied GPU output needs a
                # second copy even though the GGUF contains only one tensor.
                placement_model_size_gb += input_ram_gb
    read_lazy_table_gb = model.read_lazy_size_gb
    # The complete lazy tensor remains visible as a file-backed virtual map,
    # while only rows touched by inference need physical residency. Charging
    # the entire mapping against *currently free* RAM made a 26.8-GiB PLE map
    # consume more planner budget whenever unrelated applications were open,
    # collapsing an otherwise valid Qwen3.8 Flash-Next context to the 2k floor.
    # Keep both facts: full mapping for diagnostics, bounded active residency
    # for capacity planning. File-backed pages remain reclaimable on Windows
    # and POSIX; additional residency may page under pressure but is not an OOM
    # requirement at mapping time.
    mapped_model_ram_gb = read_lazy_table_gb
    mapped_model_resident_gb = (
        min(
            read_lazy_table_gb,
            max(
                _READ_LAZY_RESIDENT_MIN_GB,
                read_lazy_table_gb * _READ_LAZY_RESIDENT_FRACTION,
            ),
        )
        if read_lazy_table_gb > 0
        else 0.0
    )
    is_qwen4exp = model_arch == "qwen4exp"
    qwen4exp_ubatch = _qwen4exp_ubatch_for_target(perf_target.name)

    # ---- (0) MoE detection
    expert_count = _moe_expert_count(model)
    is_moe = expert_count > 1
    params_b = extract_params_billion(model.name)

    # ---- (0.2) Primary inference GPU selection (multi-GPU only)
    # The user's preferred main GPU is the one with the highest
    # priority×VRAM score (e.g. R9700 32 GB @ priority 2 beats RX 9070 XT
    # 16 GB @ priority 1).  Two things are computed against THIS card:
    #   • MoE expert placement (n_cpu_moe) — experts never spread onto the
    #     secondary GPU, they spill to CPU/RAM, so only the primary's free
    #     VRAM is relevant.  Using the *summed* free VRAM of all GPUs (the
    #     old behaviour) overcommits and crashes with ErrorOutOfDeviceMemory
    #     once the KV cache grows past what the primary alone can hold.
    #   • Single-GPU pinning via device-visibility env vars (section 4d).
    # Falls back gracefully to the summed value on single-GPU / CPU systems.
    _prio_map = gpu_priorities or {}

    def _gpu_priority(g: GPUInfo) -> int:
        """Priority for *g* with OS-robust name matching.

        Priorities are persisted keyed by the GPU name of the OS they were
        set on ("AMD Radeon AI PRO R9700" from Windows WMI), but the SAME
        card is called "Radeon AI PRO R9700" by Linux lspci/DRM and
        "AMD Radeon AI PRO R9700 (RADV NAVI48)" by Mesa. An exact dict.get
        therefore silently dropped every priority after switching OS — the
        Ubuntu "AUTO picks the 16 GB card" report. Match exact → case-
        insensitive → substring (either direction) → shared model-number
        token (e.g. "r9700", "9070"), so one settings file serves both
        boots. Falls back to 1 (neutral) when nothing matches.
        """
        hit = _prio_map.get(g.name)
        if hit is not None:
            return max(1, hit)
        g_lower = g.name.strip().lower()
        if not g_lower:
            return 1
        for key, prio in _prio_map.items():
            k_lower = key.strip().lower()
            if k_lower == g_lower or k_lower in g_lower or g_lower in k_lower:
                return max(1, prio)
        # Model-number token match: any alnum token containing a digit that
        # both names share ("r9700", "9070", "3060ti") identifies the card
        # across driver-string variants; generation tokens like "navi48"
        # appear on BOTH of Basti's cards and are therefore excluded by
        # requiring the token to exist in the *stored* key too (a settings
        # key never contains the Mesa "(RADV NAVI48)" suffix).
        g_tokens = {
            t for t in re.findall(r"[a-z0-9]+", g_lower) if any(c.isdigit() for c in t)
        }
        if g_tokens:
            for key, prio in _prio_map.items():
                k_tokens = {
                    t
                    for t in re.findall(r"[a-z0-9]+", key.lower())
                    if any(c.isdigit() for c in t)
                }
                if k_tokens and (g_tokens & k_tokens):
                    return max(1, prio)
        return 1

    def _gpu_score(g: GPUInfo) -> float:
        return _gpu_priority(g) * g.total_vram_mb

    # Resolve an explicit user pin (force_gpu) up front. Matched via
    # match_gpu_by_token — exact → bidirectional substring → shared
    # model-number token — so a short label ("R9700", "9070") AND a full
    # driver string from the other OS's name style both resolve to the
    # same physical card. None / unknown name → no forced pin (auto).
    forced_gpu: Optional[GPUInfo] = None
    if force_gpu and has_gpu and system.gpus:
        forced_gpu = match_gpu_by_token(force_gpu, system.gpus)

    primary_gpu: Optional[GPUInfo] = None
    primary_free_vram_gb = free_vram  # default = summed (single-GPU / CPU)
    if has_gpu and system.gpus:
        if forced_gpu is not None:
            # Hard pin: the user named the card this server must boot on.
            primary_gpu = forced_gpu
        elif len(system.gpus) > 1:
            # Auto primary = highest priority×VRAM score — BUT a card whose
            # *free* VRAM cannot even hold the model weights is no longer a
            # sane primary, regardless of its size/priority. This is the
            # second-server case: server #1 has filled the 32 GB R9700
            # (≈1 GB free), so scoring it highest and pinning there OOMs
            # while a 16 GB card sits with 9–13 GB free. We therefore pick
            # the best-scoring card *that can actually fit the weights in its
            # free VRAM*, and only fall back to the raw top score if none
            # qualifies (then the spread/CPU-spill logic downstream copes).
            ranked = sorted(system.gpus, key=_gpu_score, reverse=True)
            primary_gpu = ranked[0]
            # model_vram (the precise GPU weight footprint) is computed
            # further down, so here we use the on-disk file size as a
            # conservative proxy: for a given quant the GPU-resident weights
            # are ≈ the file size, so a card that can't fit the file in its
            # free VRAM certainly can't host the model as primary.
            need_gb = placement_model_size_gb
            if need_gb > 0:
                fit = next(
                    (g for g in ranked if (g.free_vram_mb / 1024.0) >= need_gb),
                    None,
                )
                if fit is not None:
                    primary_gpu = fit
        else:
            primary_gpu = max(system.gpus, key=_gpu_score)

        if len(system.gpus) > 1 and primary_gpu is not None:
            primary_free_vram_gb = max(0.0, primary_gpu.free_vram_mb / 1024.0)

    if forced_gpu is not None:
        # A hard pin hides every peer device, so every placement/KV decision
        # must use the selected card's capacity rather than aggregate VRAM.
        free_vram = primary_free_vram_gb

    # ---- (0.1) KV per-token: MUST be defined before any branch uses it.
    # This is the bug that caused crashes on selection of any non-Qwen
    # model in v3.x — base_kv_mb was previously only set inside the
    # rope-scaling branch, but referenced unconditionally further below.
    base_k_mb, base_v_mb = _resolve_kv_per_token_parts_mb(model, params_b)
    base_kv_mb = base_k_mb + base_v_mb

    # Context-independent recurrent state for Mamba/RWKV/hybrid layers.
    # Model-based speculative methods retain rollback snapshots (draft_max;
    # default 2), each of which duplicates state per parallel slot. b10441's
    # common_params_speculative::need_n_rs_seq explicitly excludes n-gram
    # methods, so draftless n-gram does not reserve snapshots here.
    has_state_snapshots = bool(draft_model is not None or model.has_embedded_mtp)
    resolved_draft_n_max = resolve_draft_n_max(profile, draft_model, force_draft_n_max)
    snapshot_count = resolved_draft_n_max if has_state_snapshots else 0
    _RS_REPLAY_ARCHS = frozenset(
        {
            "qwen35",
            "qwen35moe",
            "qwen4exp",
            "clover_moe",
            "kimi-k3",
            "kimi_k3",
            "kimi-k31",
            "glm5-next",
            "glm5next",
            "bailingmoe3",
            "raon1",
        }
    )
    recurrent_state_total_gb = recurrent_state_gb_from_metadata(
        model.metadata,
        n_parallel=n_parallel,
        snapshot_count=snapshot_count,
        rs_replay=(
            _qwen_build is not None
            and (
                (_qwen_build >= 12977 and model_arch in _RS_REPLAY_ARCHS)
                or (_qwen_build >= 13518 and model_arch == "nemochonk")
            )
        ),
    )

    native_ctx = model.native_context  # GGUF metadata: model's native ctx
    native_ctx_total = (
        min(4_194_304, native_ctx * slot_multiplier) if native_ctx > 0 else 0
    )

    # RoPE-Scaling Konfiguration aus Profil lesen
    profile_rope_scale = profile.rope_scale_enabled
    profile_rope_max = profile.rope_scale_max_ctx  # Standard: 1M
    profile_rope_max_total = (
        min(4_194_304, profile_rope_max * slot_multiplier)
        if profile_rope_max > 0
        else profile_rope_max
    )
    profile_rope_factor = profile.rope_scale_factor  # Standard: 4.0

    rope_scaled_ctx = (
        0  # Wird später berechnet (braucht free_vram_after/free_ram_after)
    )
    rope_scaling_active = False  # Flag für build_command

    profile_max = profile.max_context
    if native_ctx > 0:
        profile_max = min(profile_max, native_ctx)
    profile_max_total = (
        min(4_194_304, profile_max * slot_multiplier)
        if profile_max > 0
        else profile_max
    )
    _rope_ext_possible = bool(
        force_rope_scale is True
        or (
            (model.supports_rope_scale or profile_rope_scale)
            and native_ctx > 0
            and native_ctx < profile_rope_max
            and force_rope_scale is not False
        )
    )
    _placement_ctx_cap = (
        profile_rope_max_total
        if (_rope_ext_possible and profile_rope_max_total > 0)
        else (native_ctx_total if native_ctx_total > 0 else profile_max_total)
    )
    if user_ctx is not None:
        target_ctx_for_placement = (
            min(user_ctx, _placement_ctx_cap) if _placement_ctx_cap > 0 else user_ctx
        )
    else:
        target_ctx_for_placement = profile_max_total

    # ---- DiffusionGemma runner special case ---------------------------
    # PR #24427's llama-diffusion-gemma-server parses the common llama.cpp
    # load flags but its model/context params do NOT apply cache_type_k/v,
    # tensor_buft_overrides (n_cpu_moe) or main_gpu/tensor_split the way
    # llama-server does. Treat it as a special runner:
    #   * force F16 KV (the fork ignores -ctk/-ctv anyway, so a denser
    #     quant is a lie — surface the honest F16 number and labels);
    #   * do NOT use the n_cpu_moe expert-only placement path even though
    #     the GGUF reports expert_count>1 (the fork's op-offload is
    #     layer-based like a dense model). We keep is_moe=True for display /
    #     architecture info but route placement + multi-GPU split through
    #     the dense -ngl path;
    #   * reserve DIFFUSION_GEMMA_RUNTIME_VRAM_OVERHEAD_GB of extra VRAM
    #     for the diffusion-runtime buffers the server allocates beyond
    #     weights + KV, so the placement / KV budget / footprint all harden
    #     against the Vulkan OOM that motivated this;
    #   * cap auto context at the profile's max_context (4096), because the
    #     server's huge F16 KV cache OOMs long before the generic 32k floor
    #     would ever bind.
    is_diffusion_gemma = (
        getattr(profile, "runner", "") == "llama-diffusion-gemma-server"
    )
    runtime_vram_overhead_gb = (
        DIFFUSION_GEMMA_RUNTIME_VRAM_OVERHEAD_GB if is_diffusion_gemma else 0.0
    )
    runtime_ram_overhead_gb = float(
        (model.metadata or {}).get("__host_runtime_reserve_gb__", 0.0)
    )
    runtime_cap_notes: List[str] = list(_early_cap_notes)

    flash_attn = (
        bool(profile.flash_attn)
        if getattr(profile, "flash_attn", None) is not None
        else True
    )
    if force_flash_attn is not None:
        flash_attn = bool(force_flash_attn)
    # Upstream forcibly disables FA for Grok regardless of CLI preference.
    if model_arch == "grok":
        flash_attn = False
    kv_compatibility_reason = _auto_kv_requires_f16(model, flash_attn)
    auto_quant = "f16" if kv_compatibility_reason else DEFAULT_KV_CACHE_TYPE
    placement_k = force_cache_k or auto_quant
    placement_v = force_cache_v or auto_quant
    if is_diffusion_gemma:
        placement_k = placement_v = "f16"
    elif turbo_kv and not kv_compatibility_reason:
        placement_k, placement_v = (
            _turbo_quant_for(placement_k),
            _turbo_quant_for(placement_v),
        )
    placement_kv_per_tok = base_k_mb * kv_quant_factor(
        placement_k
    ) + base_v_mb * kv_quant_factor(placement_v)
    placement_kv_scale = placement_kv_per_tok / base_kv_mb if base_kv_mb > 0 else 1.0

    # ---- (0.5) Calculate VRAM reserved for Vision + Draft models
    # These MUST be on GPU for optimal performance — UNLESS the user asked
    # to keep the mmproj in system RAM (--no-mmproj-offload). In that case
    # the projector size is reported as ``vision_ram_gb`` (and subtracted
    # from the RAM budget below) while ``vision_vram_gb`` stays 0.
    vision_vram_gb = 0.0
    vision_ram_gb = 0.0
    draft_vram_gb = 0.0
    lora_vram_gb = 0.0
    raw_lora_specs = list(getattr(model, "lora_adapters", None) or [])
    if raw_lora_specs:
        lora_bytes = 0
        for _spec in raw_lora_specs:
            _lp = getattr(_spec, "path", None)
            if _lp is None and isinstance(_spec, dict):
                _lp = _spec.get("path")
            if _lp is not None:
                try:
                    lora_bytes += Path(_lp).stat().st_size
                except OSError:
                    pass
        if lora_bytes > 0:
            lora_vram_gb = (lora_bytes / (1024**3)) * 1.10

    if model.mmproj is not None:
        # Vision model (mmproj) — estimate from file size
        try:
            mmproj_size_bytes = model.mmproj.stat().st_size
            mmproj_gb = mmproj_size_bytes / (1024**3)
        except (OSError, AttributeError):
            # Fallback: ~6 GB for typical F16 mmproj files
            mmproj_gb = 6.0
        if no_mmproj_offload:
            # Projector forced to host RAM (--no-mmproj-offload).
            vision_ram_gb = mmproj_gb
        else:
            vision_vram_gb = mmproj_gb

    if draft_model is not None:
        # Draft model — must fit in VRAM for speculative decoding to work well
        draft_vram_gb = draft_model.size_gb

    # ---- Host-memory prompt cache RAM reservation ---------------------
    # Resolve the configured prompt-cache size to a GiB figure the RAM
    # budget subtracts (and the preview/preflight/registry display). A
    # positive value is reserved exactly; 0 disables the cache (no RAM);
    # -1 (legacy "unlimited") is planned conservatively as a bounded
    # PROMPT_CACHE_UNLIMITED_RESERVE_GB so the budget never under-
    # provisions against an unbounded host cache.
    # llama.cpp b11642 (PR #30498) keeps the prompt cache off for decision
    # models unless --cache-ram is given, because their typed states seldom
    # repeat. AutoTuner always sends --cache-ram, which would count as that
    # opt-in, so it applies the default itself and reserves no host RAM.
    if decision_model_type(model) or single_batch_prompt_tokens(model) > 0:
        prompt_cache_ram_mib = 0
    if prompt_cache_ram_mib > 0:
        prompt_cache_ram_gb = prompt_cache_ram_mib / 1024.0
    elif prompt_cache_ram_mib == -1:
        prompt_cache_ram_gb = PROMPT_CACHE_UNLIMITED_RESERVE_GB
    else:
        prompt_cache_ram_gb = 0.0

    # qwen4exp's sparse-QSA graph scales with context × ubatch and its giant
    # PLE row table is a fixed mmap host allocation. Plan against the user's
    # exact pin; Auto uses the performance tier's intended MoE context target
    # and receives a final physical RAM/VRAM clamp after KV precision is known.
    qwen4exp_plan_ctx = 0
    _qwen_calibrated = (
        is_qwen4exp
        and _qwen_build is not None
        and _qwen_build >= _QWEN4EXP_CALIBRATED_MIN_BUILD
    )
    if (
        _qwen_calibrated
        and user_ctx is None
        and target_ctx_for_placement > _QWEN4EXP_AUTO_FAST_MAX_CTX
    ):
        # In Auto mode on b12977+, target the 128k performance sweet spot so
        # Qwen4 / Qwen3.8-Flash-Next avoid the 262k+ QSA prefill cliff (2.3×
        # drop measured on b13044) and unnecessary dual-GPU/q4_0/CPU-MoE spills.
        # Explicit user_ctx pins always honor the full native context up to 1M.
        target_ctx_for_placement = _QWEN4EXP_AUTO_FAST_MAX_CTX
    if is_qwen4exp:
        if user_ctx is not None and user_ctx > 262144 and qwen4exp_ubatch > 64:
            # Explicit >256k context pin: plan at ub=64 so long-context KV
            # isn't crowded out by QSA compute buffers (ubatch still promotes
            # afterward if headroom permits).
            qwen4exp_ubatch = 64
        qwen4exp_plan_ctx = max(
            2048,
            min(
                int(target_ctx_for_placement),
                int(
                    target_ctx_for_placement
                    if user_ctx is not None
                    else perf_target.moe_placement_ctx_target
                ),
            ),
        )
        if _qwen_calibrated:
            _plan_is_hip = has_gpu and all(
                str(g.runtime_backend or "").strip().lower() in {"hip", "rocm"}
                for g in system.gpus
            )
            qwen_gpu_plan_gb = _qwen4exp_device_compute_gb(
                qwen4exp_plan_ctx,
                qwen4exp_ubatch,
                n_parallel,
                gpu_count=max(1, len(system.gpus)) if has_gpu else 1,
                is_hip=_plan_is_hip,
                cache_k=placement_k,
                cache_v=placement_v,
                has_embedded_mtp=bool(
                    draft_model is None
                    and model.has_embedded_mtp
                    and not embedded_mtp_draft_unusable(model)
                ),
                build_number=_qwen_build,
            )[0]
            _q_fixed_host, qwen_host_plan_gb = _qwen4exp_host_runtime_gb(
                qwen4exp_plan_ctx, qwen4exp_ubatch, n_parallel, build_number=_qwen_build
            )
            runtime_vram_overhead_gb += qwen_gpu_plan_gb
            runtime_ram_overhead_gb = _q_fixed_host + qwen_host_plan_gb
        else:
            qwen_gpu_plan_gb, qwen_host_plan_gb = qwen4exp_compute_buffers_gb(
                qwen4exp_plan_ctx, qwen4exp_ubatch, n_parallel
            )
            runtime_vram_overhead_gb += qwen_gpu_plan_gb
            runtime_ram_overhead_gb = _QWEN4EXP_FIXED_HOST_RUNTIME_GB + qwen_host_plan_gb

    # Host RAM genuinely available for ordinary CPU-offloaded weights. The
    # PLE mapping and qwen4exp graph are not interchangeable with expert
    # offload and therefore come out before placement.
    effective_free_ram_for_weights = max(
        0.0,
        system.free_ram_gb
        - ram_safety_gb
        - mapped_model_resident_gb
        - runtime_ram_overhead_gb
        - vision_ram_gb
        - prompt_cache_ram_gb,
    )

    # Effective VRAM available for main model placement. Vision/draft that
    # live on the GPU AND the runner's runtime overhead are subtracted up
    # front so placement + KV sizing see the real headroom.
    shared_host_reserve_gb = (
        vision_ram_gb
        + prompt_cache_ram_gb
        + mapped_model_resident_gb
        + runtime_ram_overhead_gb
        if unified_memory
        else 0.0
    )
    effective_free_vram = (
        free_vram
        - vision_vram_gb
        - draft_vram_gb
        - lora_vram_gb
        - runtime_vram_overhead_gb
        - shared_host_reserve_gb
    )
    if effective_free_vram < 0:
        effective_free_vram = 0.0

    # Same, but scoped to the PRIMARY GPU only — MoE expert placement must
    # use this (experts spill to CPU, never to the secondary GPU). On
    # single-GPU systems this equals effective_free_vram.
    effective_primary_free_vram = (
        primary_free_vram_gb
        - vision_vram_gb
        - draft_vram_gb
        - lora_vram_gb
        - runtime_vram_overhead_gb
        - shared_host_reserve_gb
    )
    if effective_primary_free_vram < 0:
        effective_primary_free_vram = 0.0

    # Use a multi-GPU pool only when at least one peer has a meaningful usable
    # contribution. A nearly-full peer (<2 GiB usable) is intentionally ignored
    # by _gpu_usable_cap_gb; treating the raw device count as a pool would place
    # weights against aggregate VRAM and later pin that oversized placement to
    # the sole viable card. When no peer remains, recompute every placement
    # budget from the primary's safe cap so excess dense layers/experts spill to
    # CPU before context and device visibility are decided.
    multi_gpu_candidate = (
        has_gpu
        and len(system.gpus) > 1
        and forced_gpu is None
        and primary_gpu is not None
    )
    gpu_usable_caps: Dict[int, float] = {}
    if multi_gpu_candidate:
        gpu_usable_caps = {
            id(g): _gpu_usable_cap_gb(g, g is primary_gpu) for g in system.gpus
        }
    has_multiple_gpus = bool(
        multi_gpu_candidate
        and any(
            g is not primary_gpu and gpu_usable_caps.get(id(g), 0.0) > 0
            for g in system.gpus
        )
    )
    combined_usable_vram_gb = 0.0
    if has_multiple_gpus:
        # Combined USABLE VRAM across all active GPUs for placement — the sum
        # of the exact per-card caps section 4d enforces, never raw free VRAM.
        combined_usable_vram_gb = sum(gpu_usable_caps.values())
        effective_moe_vram = (
            combined_usable_vram_gb
            - vision_vram_gb
            - draft_vram_gb
            - runtime_vram_overhead_gb
        )
    else:
        if multi_gpu_candidate and primary_gpu is not None:
            primary_pool_cap = gpu_usable_caps.get(
                id(primary_gpu), _gpu_usable_cap_gb(primary_gpu, True)
            )
            free_vram = primary_pool_cap
            effective_free_vram = max(
                0.0,
                primary_pool_cap
                - vision_vram_gb
                - draft_vram_gb
                - runtime_vram_overhead_gb
                - shared_host_reserve_gb,
            )
            effective_primary_free_vram = effective_free_vram
        effective_moe_vram = effective_primary_free_vram
    if effective_moe_vram < 0:
        effective_moe_vram = 0.0

    # ---- (1) Model placement
    # DiffusionGemma is architecturally a MoE (expert_count>1) but its
    # dedicated server (PR #24427) ignores n_cpu_moe and uses layer-based
    # -ngl offload like a dense model, so we skip the expert-only
    # placement branch entirely. is_moe stays True for display / split
    # decisions are handled below via the disable_moe_placement flag.
    # K2 Horizon's MoVA attention carries large routed VALUE weights that
    # --n-cpu-moe (ffn_*_exps only) cannot move. The generic 8%-shared estimate
    # would count them as movable FFN experts and understate required VRAM.
    # Until tensor-level FFN placement is modelled, use whole-layer -ngl and
    # its matching KV/split policy; retain is_moe for architecture/display.
    disable_moe_placement = is_diffusion_gemma or model_arch == "k2-horizon"
    state_vram_reserve_for_placement = (
        0.0 if perf_target.kv_to_ram else recurrent_state_total_gb
    )
    dense_placement_safety_gb = (
        max(vram_safety_gb, ram_safety_gb) if unified_memory else vram_safety_gb
    )
    moe_placement_safety_gb = (
        max(perf_target.moe_vram_safety_gb, ram_safety_gb)
        if unified_memory
        else perf_target.moe_vram_safety_gb
    )
    n_cpu_moe: Optional[int] = None
    _deferred_moe_mem_err: Optional[MemoryError] = None
    if is_moe and has_gpu and n_layers > 0 and not disable_moe_placement:
        # When the user enables dynamic MoE GPU caching (--moe-cache-mib or
        # moe_cache_auto) on a MoE model that spills to CPU and the runtime
        # supports --moe-cache-mib, reserve VRAM before static expert placement
        # so _decide_moe_offload leaves room for the dynamic cache instead of
        # filling 99% of VRAM with static layers.
        moe_vram_for_offload = effective_moe_vram
        _pre_sup_dev = (
            runtime_caps.supports_moe_cache_mib
            if (runtime_caps is not None and runtime_caps.probed)
            else bool(int(moe_cache_mib or 0) > 0 or moe_cache_auto)
        )
        if (
            _pre_sup_dev
            and (int(moe_cache_mib or 0) > 0 or moe_cache_auto)
            and placement_model_size_gb + moe_placement_safety_gb > effective_moe_vram
        ):
            _shared_est_gb = (
                max(0.0, placement_model_size_gb - sum(expert_layer_gb) - input_ram_gb)
                if expert_layer_gb is not None
                else placement_model_size_gb * 0.08
            )
            _kv_guard_gb = 0.0 if perf_target.kv_to_ram else 1.5
            _max_cache_reserve_gb = max(
                0.0,
                effective_moe_vram
                - _shared_est_gb
                - moe_placement_safety_gb
                - _kv_guard_gb,
            )
            if int(moe_cache_mib or 0) > 0:
                _pre_cache_gb = min(int(moe_cache_mib) / 1024.0, _max_cache_reserve_gb)
            else:
                _pre_cache_gb = min(_max_cache_reserve_gb * 0.35, 4.0)
                if _pre_cache_gb < 0.25:
                    _pre_cache_gb = 0.0
            moe_vram_for_offload = max(0.0, effective_moe_vram - _pre_cache_gb)

        _moe_ctx_target_eff = (
            max(perf_target.moe_placement_ctx_target, int(target_ctx_for_placement))
            if user_ctx is not None
            else perf_target.moe_placement_ctx_target
        )
        _moe_rope_for_placement = bool(
            force_rope_scale is True
            or (
                profile_rope_scale
                and native_ctx > 0
                and target_ctx_for_placement > native_ctx
            )
        )
        _place_mtp_active = bool(
            draft_model is None
            and model.has_embedded_mtp
            and not embedded_mtp_draft_unusable(model)
        )
        _place_mtp_k_mb, _place_mtp_v_mb = (
            _embedded_mtp_kv_parts_mb(model, base_k_mb, base_v_mb)
            if (_place_mtp_active and user_ctx is not None)
            else (0.0, 0.0)
        )
        _place_scale_eff = placement_kv_scale
        if (_place_mtp_k_mb + _place_mtp_v_mb) > 0.0 and base_kv_mb > 0.0:
            _pk_f = kv_quant_factor(placement_k)
            _pv_f = kv_quant_factor(placement_v)
            _place_scale_eff = (
                placement_kv_per_tok
                + _place_mtp_k_mb * max(0.0, 1.0 - _pk_f)
                + _place_mtp_v_mb * max(0.0, 1.0 - _pv_f)
            ) / base_kv_mb
        try:
            ngl, n_cpu_moe, model_vram, model_ram, full_off = _decide_moe_offload(
                model_size_gb=placement_model_size_gb,
                free_vram_gb=moe_vram_for_offload,
                free_ram_gb=effective_free_ram_for_weights,
                n_layers=n_layers,
                expert_count=expert_count,
                params_billion=params_b,
                target_ctx=target_ctx_for_placement,
                base_kv_per_token_mb=base_kv_mb,
                kv_quant_scale=_place_scale_eff,
                kv_to_ram=perf_target.kv_to_ram,
                expert_layer_gb=expert_layer_gb,
                fixed_cpu_gb=input_ram_gb,
                ram_safety_gb=ram_safety_gb,
                moe_vram_safety_gb=moe_placement_safety_gb,
                moe_placement_ctx_target=_moe_ctx_target_eff,
                batch_vram_reserve_gb=(
                    perf_target.moe_batch_vram_reserve_gb
                    + state_vram_reserve_for_placement
                ),
                n_parallel=n_parallel,
                rope_scaling=_moe_rope_for_placement,
            )
            # When the user explicitly raised context above the standard 128k
            # Q8 range in Auto mode and Q8 KV forced expert layers onto CPU RAM,
            # prefer denser Q4 KV on GPU before spilling experts to slower CPU
            # memory (unless the user pinned KV precision or the model requires
            # F16 KV).
            if (
                user_ctx is not None
                and int(target_ctx_for_placement)
                > max(perf_target.moe_placement_ctx_target, 131072)
                and n_cpu_moe is not None
                and n_cpu_moe > 0
                and force_cache_k is None
                and force_cache_v is None
                and not kv_compatibility_reason
                and not is_diffusion_gemma
                and not turbo_kv
            ):
                _q4_f = kv_quant_factor(KV_CAPACITY_FALLBACK_TYPE)
                _q4_scale = _q4_f
                if (_place_mtp_k_mb + _place_mtp_v_mb) > 0.0 and base_kv_mb > 0.0:
                    _q4_scale = (
                        base_kv_mb * _q4_f
                        + (_place_mtp_k_mb + _place_mtp_v_mb) * max(0.0, 1.0 - _q4_f)
                    ) / base_kv_mb
                if _q4_scale < _place_scale_eff:
                    try:
                        ngl_q4, cpu_q4, vram_q4, ram_q4, full_q4 = _decide_moe_offload(
                            model_size_gb=placement_model_size_gb,
                            free_vram_gb=moe_vram_for_offload,
                            free_ram_gb=effective_free_ram_for_weights,
                            n_layers=n_layers,
                            expert_count=expert_count,
                            params_billion=params_b,
                            target_ctx=target_ctx_for_placement,
                            base_kv_per_token_mb=base_kv_mb,
                            kv_quant_scale=_q4_scale,
                            kv_to_ram=perf_target.kv_to_ram,
                            expert_layer_gb=expert_layer_gb,
                            fixed_cpu_gb=input_ram_gb,
                            ram_safety_gb=ram_safety_gb,
                            moe_vram_safety_gb=moe_placement_safety_gb,
                            moe_placement_ctx_target=_moe_ctx_target_eff,
                            batch_vram_reserve_gb=(
                                perf_target.moe_batch_vram_reserve_gb
                                + state_vram_reserve_for_placement
                            ),
                            n_parallel=n_parallel,
                            rope_scaling=_moe_rope_for_placement,
                        )
                    except MemoryError:
                        pass
                    else:
                        if full_q4 or (cpu_q4 is not None and cpu_q4 < n_cpu_moe):
                            ngl, n_cpu_moe, model_vram, model_ram, full_off = (
                                ngl_q4,
                                cpu_q4,
                                vram_q4,
                                ram_q4,
                                full_q4,
                            )
        except MemoryError as _moe_exc:
            _can_rescue_via_host_cache = bool(
                moe_cache_host_enabled
                and runtime_caps is not None
                and runtime_caps.probed
                and runtime_caps.supports_moe_cache_host_mib
            )
            if not _can_rescue_via_host_cache:
                raise
            _shared_rescue_gb = (
                max(0.0, placement_model_size_gb - sum(expert_layer_gb) - input_ram_gb)
                if expert_layer_gb is not None
                else placement_model_size_gb * 0.08
            )
            if _shared_rescue_gb + moe_placement_safety_gb > effective_moe_vram:
                raise
            _deferred_moe_mem_err = _moe_exc
            ngl = 999
            n_cpu_moe = n_layers
            model_vram = _shared_rescue_gb
            model_ram = max(0.0, placement_model_size_gb - _shared_rescue_gb)
            full_off = False

        # ---- Two-pass placement fallback ---------------------------------
        # If the first pass dumped *every* expert layer to CPU but >4 GB
        # of VRAM is still free, the KV reservation was clearly too
        # pessimistic for this model. Retry once with the placement
        # target halved (down to a 16k floor). This is a defensive net
        # for hybrid architectures we don't recognise yet, or for
        # quantisations where our heuristic mis-estimates KV footprint.
        if (
            n_cpu_moe is not None
            and n_layers > 0
            and n_cpu_moe >= n_layers
            and effective_moe_vram > 4.0
            and perf_target.moe_placement_ctx_target > 16384
        ):
            shrunk_target = max(16384, perf_target.moe_placement_ctx_target // 2)
            ngl_2, cpu_moe_2, vram_2, ram_2, full_2 = _decide_moe_offload(
                model_size_gb=placement_model_size_gb,
                free_vram_gb=effective_moe_vram,
                free_ram_gb=effective_free_ram_for_weights,
                n_layers=n_layers,
                expert_count=expert_count,
                params_billion=params_b,
                target_ctx=target_ctx_for_placement,
                base_kv_per_token_mb=base_kv_mb,
                kv_quant_scale=placement_kv_scale,
                kv_to_ram=perf_target.kv_to_ram,
                expert_layer_gb=expert_layer_gb,
                fixed_cpu_gb=input_ram_gb,
                ram_safety_gb=ram_safety_gb,
                moe_vram_safety_gb=moe_placement_safety_gb,
                moe_placement_ctx_target=shrunk_target,
                batch_vram_reserve_gb=(
                    perf_target.moe_batch_vram_reserve_gb
                    + state_vram_reserve_for_placement
                ),
                n_parallel=n_parallel,
                rope_scaling=bool(
                    force_rope_scale is True
                    or (
                        profile_rope_scale
                        and native_ctx > 0
                        and target_ctx_for_placement > native_ctx
                    )
                ),
            )
            # Only adopt the second pass if it actually placed layers on GPU.
            if cpu_moe_2 is not None and cpu_moe_2 < n_cpu_moe:
                ngl, n_cpu_moe, model_vram, model_ram, full_off = (
                    ngl_2,
                    cpu_moe_2,
                    vram_2,
                    ram_2,
                    full_2,
                )

        # ---- Tight-VRAM MoE vision-to-RAM auto-offload ---------------------
        # Moving mmproj (>= 100 MiB, used only on image turns) to host RAM via
        # --no-mmproj-offload in Auto mode pulls spilled MoE layers back onto
        # GPU whenever DDR5 RAM has room. Live-verified on Qwen3.8-Flash-Next
        # IQ3_XXS (ncmoe 5 -> 0: 6.7× prefill, +20% decode), NemoChonk-Nano-95B
        # (ncmoe 3 -> 0: +40.3% decode, q4_0 -> q8_0 KV), and Llama-4-Scout
        # (ncmoe 19 -> 17).
        if (
            user_ctx is None
            and force_n_cpu_moe is None
            and n_cpu_moe is not None
            and n_cpu_moe > 0
            and vision_vram_gb >= 0.10
            and not no_mmproj_offload
            and not unified_memory
            and effective_free_ram_for_weights >= model_ram + vision_vram_gb + 1.0
        ):
            _retry_ctx_tgt = (
                min(
                    perf_target.moe_placement_ctx_target,
                    _QWEN4EXP_SINGLE_GPU_MIN_CTX,
                )
                if _qwen_calibrated
                else _moe_ctx_target_eff
            )
            _retry_vram = moe_vram_for_offload + vision_vram_gb
            _retry_ram = max(0.0, effective_free_ram_for_weights - vision_vram_gb)
            try:
                ngl_m, cpu_m, vram_m, ram_m, full_m = _decide_moe_offload(
                    model_size_gb=placement_model_size_gb,
                    free_vram_gb=_retry_vram,
                    free_ram_gb=_retry_ram,
                    n_layers=n_layers,
                    expert_count=expert_count,
                    params_billion=params_b,
                    target_ctx=target_ctx_for_placement,
                    base_kv_per_token_mb=base_kv_mb,
                    kv_quant_scale=_place_scale_eff if not _qwen_calibrated else placement_kv_scale,
                    kv_to_ram=perf_target.kv_to_ram,
                    expert_layer_gb=expert_layer_gb,
                    fixed_cpu_gb=input_ram_gb,
                    ram_safety_gb=ram_safety_gb,
                    moe_vram_safety_gb=moe_placement_safety_gb,
                    moe_placement_ctx_target=_retry_ctx_tgt,
                    batch_vram_reserve_gb=(
                        perf_target.moe_batch_vram_reserve_gb
                        + state_vram_reserve_for_placement
                    ),
                    n_parallel=n_parallel,
                    rope_scaling=False if _qwen_calibrated else _moe_rope_for_placement,
                )
            except MemoryError:
                cpu_m = None
            else:
                if full_m or (cpu_m is not None and cpu_m < n_cpu_moe):
                    saved = n_cpu_moe - (0 if full_m else int(cpu_m or 0))
                    no_mmproj_offload = True
                    vision_ram_gb = vision_vram_gb
                    vision_vram_gb = 0.0
                    effective_free_vram += vision_ram_gb
                    effective_primary_free_vram += vision_ram_gb
                    effective_moe_vram += vision_ram_gb
                    effective_free_ram_for_weights = _retry_ram
                    ngl, n_cpu_moe, model_vram, model_ram, full_off = (
                        ngl_m,
                        cpu_m,
                        vram_m,
                        ram_m,
                        full_m,
                    )
                    runtime_cap_notes.append(
                        f"Auto-offloaded vision projector ({vision_ram_gb:.2f} GiB) "
                        f"to host RAM (--no-mmproj-offload) to keep {saved} additional "
                        "MoE layer(s) on GPU."
                    )

        _qwen_full_gpu_vram_cap = 0.0
        # ---- qwen4exp tight-VRAM full-GPU MoE promotion (b12977+) --------
        # Eliminating the last 1–4 CPU MoE layers on qwen4exp delivers a
        # 5–6× prefill speedup (112 -> 578–618 tok/s) and +16–24% decode
        # speedup (38.7 -> 44.9–47.8 tok/s) on Qwen3.8-Flash-Next IQ3_XXS.
        # When full-GPU weights + 32k/64k Q4 KV + calibrated QSA compute +
        # recurrent state + safety still leave >= 1.1 GiB of physical free
        # VRAM headroom across the GPUs (and no external draft is loaded),
        # promote balanced/throughput to full GPU offload (ncmoe=0).
        if (
            _qwen_calibrated
            and user_ctx is None
            and n_cpu_moe is not None
            and 0 < n_cpu_moe <= 4
            and draft_model is None
            and not unified_memory
            and has_gpu
            and str(perf_target.name or "").strip().lower() not in {"safe", "low_vram"}
        ):
            _fg_avail = max(
                combined_usable_vram_gb if has_multiple_gpus else free_vram,
                free_vram - 1.1,
            )
            _fg_is_hip = all(
                str(g.runtime_backend or "").strip().lower() in {"hip", "rocm"}
                for g in system.gpus
            )
            _fg_q4_per_tok = (
                base_k_mb * kv_quant_factor("q4_0")
                + base_v_mb * kv_quant_factor("q4_0")
            )
            _fg_safety = perf_target.moe_vram_safety_gb
            for _fg_ctx in (65536, 32768):
                _fg_kv = (_fg_ctx * _fg_q4_per_tok) / 1024.0
                _fg_comp = _qwen4exp_device_compute_gb(
                    _fg_ctx,
                    256,
                    n_parallel,
                    gpu_count=max(1, len(system.gpus)),
                    is_hip=_fg_is_hip,
                    cache_k="q4_0",
                    cache_v="q4_0",
                    has_embedded_mtp=bool(
                        model.has_embedded_mtp
                        and not embedded_mtp_draft_unusable(model)
                    ),
                    build_number=_qwen_build,
                )[0]
                _fg_need = (
                    placement_model_size_gb
                    + vision_vram_gb
                    + _fg_kv
                    + _fg_comp
                    + recurrent_state_total_gb
                    + _fg_safety
                )
                if _fg_need <= _fg_avail:
                    _saved_fg = int(n_cpu_moe)
                    ngl = 999
                    n_cpu_moe = None
                    model_vram = placement_model_size_gb
                    model_ram = input_ram_gb
                    full_off = True
                    _qwen_full_gpu_vram_cap = _fg_avail
                    runtime_vram_overhead_gb = (
                        (
                            DIFFUSION_GEMMA_RUNTIME_VRAM_OVERHEAD_GB
                            if is_diffusion_gemma
                            else 0.0
                        )
                        + _fg_comp
                    )
                    runtime_cap_notes.append(
                        f"Eliminated remaining {_saved_fg} CPU MoE layer(s) to run "
                        f"full-GPU (all {n_layers} layers in VRAM) for maximum prefill throughput."
                    )
                    break

        if ngl <= 0:
            # Fully CPU-resident fallback: --n-cpu-moe is redundant and would
            # incorrectly select the large MoE GPU-hybrid batch regime.
            n_cpu_moe = None
        elif n_cpu_moe == 0:
            n_cpu_moe = None
    else:
        _qwen_full_gpu_vram_cap = 0.0
        # Reserve VRAM for the KV cache before placing dense weight layers,
        # sized by the tier's dense_kv_reserve_ctx (0 for low_vram, whose KV
        # goes to RAM instead). Reserve for the preferred Q8_0 pair so layer
        # placement and final context are planned against one cache contract.
        # Capped at the model's native context so we never
        # reserve for tokens the model can't address.
        #
        # Reserve only when weights + the tier's desired KV target do not fit
        # together. A roomy GPU remains full-offload; a near-full GPU spills a
        # few weight layers to CPU so the VRAM-resident KV cache is real rather
        # than being (incorrectly) supplemented with host RAM.
        desired_dense_kv_reserve_gb = state_vram_reserve_for_placement
        if not perf_target.kv_to_ram and perf_target.dense_kv_reserve_ctx > 0:
            reserve_ctx = perf_target.dense_kv_reserve_ctx
            if native_ctx > 0:
                reserve_ctx = min(reserve_ctx, native_ctx)
            desired_dense_kv_reserve_gb += (
                reserve_ctx * placement_kv_per_tok
            ) / 1024.0
        model_weights_fit_vram = (
            placement_model_size_gb
            + FULL_OFF_HEADROOM_GB
            + state_vram_reserve_for_placement
            <= effective_free_vram - dense_placement_safety_gb
        )
        model_and_kv_fit_vram = (
            placement_model_size_gb + FULL_OFF_HEADROOM_GB + desired_dense_kv_reserve_gb
            <= effective_free_vram - dense_placement_safety_gb
        )
        # Preserve established multi-GPU full-offload behavior when the model
        # weights fit across the pool. Context is then limited by the genuine
        # post-weight VRAM remainder (never by a fictitious RAM supplement).
        if has_multiple_gpus and model_weights_fit_vram:
            model_and_kv_fit_vram = True
        dense_kv_reserve_gb = (
            0.0 if model_and_kv_fit_vram else desired_dense_kv_reserve_gb
        )
        ngl, model_vram, model_ram, full_off = _decide_offload(
            model_size_gb=placement_model_size_gb,
            free_vram_gb=effective_free_vram,
            n_layers=n_layers,
            has_gpu=has_gpu,
            vram_headroom_gb=dense_placement_safety_gb,
            kv_reserve_gb=dense_kv_reserve_gb,
            free_ram_gb=effective_free_ram_for_weights,
        )
        # Auto mode tight-VRAM dense optimization: when a dense VLM spills
        # transformer layers to CPU RAM, offload mmproj (>= 100 MiB) to host
        # RAM if doing so puts more layers (or the entire model) onto GPU.
        if (
            user_ctx is None
            and force_ngl is None
            and has_gpu
            and not full_off
            and 0 < ngl < n_layers
            and vision_vram_gb >= 0.10
            and not no_mmproj_offload
            and not unified_memory
            and effective_free_ram_for_weights >= model_ram + vision_vram_gb + 1.0
        ):
            _retry_dense_vram = effective_free_vram + vision_vram_gb
            _retry_dense_ram = max(0.0, effective_free_ram_for_weights - vision_vram_gb)
            _retry_w_fit = (
                placement_model_size_gb
                + FULL_OFF_HEADROOM_GB
                + state_vram_reserve_for_placement
                <= _retry_dense_vram - dense_placement_safety_gb
            )
            _retry_w_kv_fit = (
                placement_model_size_gb
                + FULL_OFF_HEADROOM_GB
                + desired_dense_kv_reserve_gb
                <= _retry_dense_vram - dense_placement_safety_gb
            )
            if has_multiple_gpus and _retry_w_fit:
                _retry_w_kv_fit = True
            _retry_kv_res = (
                0.0 if _retry_w_kv_fit else desired_dense_kv_reserve_gb
            )
            try:
                ngl_d, vram_d, ram_d, full_d = _decide_offload(
                    model_size_gb=placement_model_size_gb,
                    free_vram_gb=_retry_dense_vram,
                    n_layers=n_layers,
                    has_gpu=has_gpu,
                    vram_headroom_gb=dense_placement_safety_gb,
                    kv_reserve_gb=_retry_kv_res,
                    free_ram_gb=_retry_dense_ram,
                )
            except MemoryError:
                pass
            else:
                if full_d or ngl_d > ngl:
                    gained = (n_layers if full_d else ngl_d) - ngl
                    no_mmproj_offload = True
                    vision_ram_gb = vision_vram_gb
                    vision_vram_gb = 0.0
                    effective_free_vram = _retry_dense_vram
                    effective_primary_free_vram += vision_ram_gb
                    effective_free_ram_for_weights = _retry_dense_ram
                    ngl, model_vram, model_ram, full_off = (
                        ngl_d,
                        vram_d,
                        ram_d,
                        full_d,
                    )
                    runtime_cap_notes.append(
                        f"Auto-offloaded vision projector ({vision_ram_gb:.2f} GiB) "
                        f"to host RAM (--no-mmproj-offload) to keep {gained} additional "
                        "layer(s) on GPU."
                    )

    # ---- (1.5) Expert overrides: force_ngl / force_n_cpu_moe -----------
    # Applied AFTER the automatic placement so model_vram / model_ram
    # estimates reflect the user's pinned values. The user owns the
    # consequences (over/undercommit); we only redistribute the model
    # size estimate to match the new layer split.
    if (
        force_n_cpu_moe is not None
        and is_moe
        and has_gpu
        and n_layers > 0
        and not disable_moe_placement
    ):
        new_cpu_moe = max(0, min(n_layers, int(force_n_cpu_moe)))
        # Re-derive model_vram/ram from the new split, holding shared
        # overhead constant (it scales with model size, not layer
        # placement).
        shared_overhead_gb = placement_model_size_gb * 0.08
        per_layer_expert_gb = max(
            0.001, (placement_model_size_gb - shared_overhead_gb) / n_layers
        )
        layers_on_gpu = n_layers - new_cpu_moe
        model_vram = shared_overhead_gb + layers_on_gpu * per_layer_expert_gb
        model_ram = new_cpu_moe * per_layer_expert_gb
        if expert_layer_gb is not None:
            model_ram = input_ram_gb + sum(expert_layer_gb[:new_cpu_moe])
            model_vram = placement_model_size_gb - model_ram
        n_cpu_moe = new_cpu_moe if new_cpu_moe > 0 else None
        full_off = new_cpu_moe == 0
        ngl = 999

    if (
        force_ngl is not None
        and n_layers > 0
        and not (is_moe and has_gpu and not disable_moe_placement)
    ):
        new_ngl = max(0, min(n_layers, int(force_ngl)))
        per_layer_gb = placement_model_size_gb / n_layers
        ngl = new_ngl if new_ngl < n_layers else 999
        if new_ngl >= n_layers:
            model_vram = placement_model_size_gb
            model_ram = 0.0
            full_off = True
        else:
            model_vram = new_ngl * per_layer_gb
            residual_overhead = placement_model_size_gb * 0.02
            model_ram = (n_layers - new_ngl) * per_layer_gb + residual_overhead
            full_off = False

    if cpu_tied_output and ngl > 0:
        # All transformer blocks can stay on GPU while the tied output uses
        # the existing CPU embedding. Avoid a second huge vocabulary tensor.
        ngl = n_layers
        full_off = False

    # Fixed recurrent state follows K/Q/V offload placement but does not grow
    # with context. Account for it separately from attention KV.
    if perf_target.kv_to_ram or not has_gpu or ngl <= 0:
        recurrent_state_vram_gb = 0.0
        recurrent_state_ram_gb = recurrent_state_total_gb
    elif full_off or ngl == 999 or n_layers <= 0:
        recurrent_state_vram_gb = recurrent_state_total_gb
        recurrent_state_ram_gb = 0.0
    else:
        recurrent_gpu_fraction = min(1.0, max(0.0, ngl / n_layers))
        recurrent_state_vram_gb = recurrent_state_total_gb * recurrent_gpu_fraction
        recurrent_state_ram_gb = recurrent_state_total_gb - recurrent_state_vram_gb

    # ---- (1.9) MoE Cache (device VRAM cache + experimental PR #33248 SSD->RAM host cache)
    # Integrated with placement and memory pools BEFORE KV sizing so neither
    # VRAM nor RAM is ever double-counted.
    effective_vram_safety = (
        perf_target.moe_vram_safety_gb if n_cpu_moe is not None else vram_safety_gb
    )
    if unified_memory:
        effective_vram_safety = max(effective_vram_safety, ram_safety_gb)
    moe_batch_vram_reserve_gb = (
        perf_target.moe_batch_vram_reserve_gb
        if n_cpu_moe is not None and n_cpu_moe > 0 and ngl > 0
        else 0.0
    )
    moe_cache_plan = MoeCachePlan()
    moe_cache_vram_gb = 0.0
    moe_cache_host_ram_gb = 0.0
    moe_disk_backed_gb = 0.0
    auto_dio_moe_streaming = False
    use_moe_cache_fit = False
    memory_disable_draft = False
    _dio_vk_ub_cap = 2048
    _dio_hip_ub_cap = 4096
    resolved_storage: Optional[StorageInfo] = storage_info
    moe_cache_requested = bool(
        moe_cache_auto
        or int(moe_cache_mib or 0) > 0
        or moe_cache_host_enabled
        or int(moe_cache_host_mib or 0) > 0
        or float(moe_cache_cpu_share or 0.0) > 0.0
    )
    is_capacity_mode = (
        str(getattr(perf_target, "optimization_goal", "balanced")).lower() == "capacity"
    )
    _dio_moe_candidate = bool(
        is_moe
        and has_gpu
        and ngl > 0
        and n_layers > 0
        and not disable_moe_placement
        and not unified_memory
        and force_n_cpu_moe is None
        and force_ngl is None
        and int(moe_cache_mib or 0) == 0
        and not moe_cache_host_enabled
        and int(moe_cache_host_mib or 0) == 0
        and n_cpu_moe is not None
        and n_cpu_moe > 0
        and model_ram > max(1.0, system.free_ram_gb) * 1.2
        and runtime_caps is not None
        and runtime_caps.probed
        and runtime_caps.supports_moe_cache_mib
        and runtime_caps.build_number is not None
        and runtime_caps.build_number >= 13022
    )
    if resolved_storage is None and (
        moe_cache_requested
        or _dio_moe_candidate
        or (is_moe and is_capacity_mode and moe_cache_host_enabled)
    ):
        resolved_storage = detect_model_storage(getattr(model, "path", None))
    if _dio_moe_candidate and (
        resolved_storage is None or resolved_storage.tier not in ("hdd", "network")
    ):
        moe_cache_requested = True

    if (
        is_moe
        and has_gpu
        and ngl > 0
        and not disable_moe_placement
        and moe_cache_requested
    ):
        if runtime_caps is not None and runtime_caps.probed:
            supports_dev_cache = runtime_caps.supports_moe_cache_mib
            supports_host_cache = runtime_caps.supports_moe_cache_host_mib
            supports_share_cache = runtime_caps.supports_moe_cache_cpu_share
        else:
            # Fail closed on experimental --moe-cache-host-mib when no binary
            # capabilities were probed; allow manual mainline --moe-cache-mib /
            # --moe-cache-cpu-share (build_command / prepare_command_for_binary
            # still gate on the real binary before launch).
            supports_dev_cache = bool(int(moe_cache_mib or 0) > 0 or moe_cache_auto)
            supports_host_cache = False
            supports_share_cache = float(moe_cache_cpu_share or 0.0) > 0.0

        if (
            moe_cache_host_enabled or int(moe_cache_host_mib or 0) > 0
        ) and not supports_host_cache:
            runtime_cap_notes.append(
                "SSD-backed MoE host cache (--moe-cache-host-mib) is unavailable "
                "in the selected llama-server build (requires PR #33248)."
            )
        if int(moe_cache_mib or 0) > 0 and not supports_dev_cache:
            runtime_cap_notes.append(
                "GPU MoE cache (--moe-cache-mib) is unavailable in the selected "
                "llama-server build (requires b11538+)."
            )

        _active_exp_gb = (
            expert_layer_gb
            if expert_layer_gb is not None
            else scanned_expert_layer_gb
        )
        if _active_exp_gb is not None:
            total_expert_gb = sum(_active_exp_gb)
            fixed_cpu_gb_local = input_ram_gb if expert_layer_gb is not None else 0.0
            shared_gpu_gb = max(
                0.0, placement_model_size_gb - total_expert_gb - fixed_cpu_gb_local
            )
            if expert_layer_gb is not None:
                cpu_expert_gb = max(0.0, model_ram - fixed_cpu_gb_local)
            elif n_cpu_moe is not None:
                _cpu_k = max(0, min(n_layers, int(n_cpu_moe)))
                cpu_expert_gb = sum(_active_exp_gb[:_cpu_k])
            else:
                cpu_expert_gb = 0.0
            gpu_expert_gb = max(0.0, total_expert_gb - cpu_expert_gb)
        else:
            _exp_cnt_19 = _moe_expert_count(model)
            _shared_frac_19 = (
                0.055 if (_dio_moe_candidate and _exp_cnt_19 >= 128) else 0.08
            )
            shared_gpu_gb = placement_model_size_gb * _shared_frac_19
            fixed_cpu_gb_local = 0.0
            total_expert_gb = max(0.0, placement_model_size_gb - shared_gpu_gb)
            cpu_expert_gb = max(0.0, min(total_expert_gb, model_ram))
            gpu_expert_gb = max(0.0, total_expert_gb - cpu_expert_gb)

        storage_fast_ssd = bool(
            resolved_storage is not None
            and resolved_storage.suitable_for_moe_host_cache
        )
        req_host_mib = max(0, int(moe_cache_host_mib or 0))
        req_dev_mib = max(0, int(moe_cache_mib or 0))
        req_share_bps = max(
            0, min(10000, int(round(float(moe_cache_cpu_share or 0.0) * 10000)))
        )
        will_use_disk_host_cache = bool(
            supports_host_cache
            and moe_cache_host_enabled
            and (
                req_host_mib > 0
                or (
                    moe_cache_auto
                    and is_capacity_mode
                    and storage_fast_ssd
                    and cpu_expert_gb > 0.001
                )
            )
        )

        # Estimate VRAM and RAM genuinely available for MoE caches without
        # starving the minimum working KV cache.
        vram_pool_for_cache = (
            combined_usable_vram_gb
            if (has_multiple_gpus and not (forced_gpu is not None))
            else free_vram
        )

        # ---- Auto Direct-I/O Huge-MoE GPU Cache Promotion (b13022+) --------
        # When spilled MoE experts exceed 1.2x free RAM (llama.cpp's PR #33698
        # Direct-I/O threshold), keeping a few full layers statically in VRAM
        # leaves too little VRAM for the dynamic MoE cache (causing near-100%
        # cache misses on all remaining layers). Keeping all routed experts in
        # host/mmap (-ncmoe <all>) and dedicating all post-model/KV/compute
        # VRAM to --moe-cache-mib mirrors upstream b13435 --moe-cache-fit and
        # was live-verified on DeepSeek-V4.1-Flash (146 GiB experts on 48 GiB
        # RAM / dual RDNA4): 6.1–7.8 tok/s on HIP (+compute-buffer borrowing)
        # and 4.4–4.5 tok/s on Vulkan without OS page-fault thrashing.
        _dio_streaming_auto_dev_mib = 0
        if (
            _dio_moe_candidate
            and supports_dev_cache
            and not will_use_disk_host_cache
            and (
                resolved_storage is None
                or resolved_storage.tier not in ("hdd", "network")
            )
        ):
            # In Auto mode on Direct-I/O Huge-MoE streaming, host experts stream
            # unbuffered from SSD so system RAM is largely free while every GiB
            # of VRAM goes directly into the dynamic GPU MoE cache (amplified
            # across multi-GPU tensor split). Move mmproj (>= 100 MiB) to host
            # RAM automatically (verified +9.1% speed and -8.8 GiB SSD I/O on
            # GLM-5.4 HIP, and required headroom on Vulkan).
            if (
                user_ctx is None
                and vision_vram_gb >= 0.10
                and not no_mmproj_offload
                and not unified_memory
                and system.free_ram_gb
                >= vision_vram_gb
                + prompt_cache_ram_gb
                + runtime_ram_overhead_gb
                + ram_safety_gb
                + 2.0
            ):
                no_mmproj_offload = True
                vision_ram_gb = vision_vram_gb
                vision_vram_gb = 0.0
                effective_free_vram += vision_ram_gb
                effective_primary_free_vram += vision_ram_gb
                effective_moe_vram += vision_ram_gb
                runtime_cap_notes.append(
                    f"Auto-offloaded vision projector ({vision_ram_gb:.2f} GiB) "
                    "to host RAM (--no-mmproj-offload) to maximize dynamic GPU "
                    "MoE cache headroom."
                )

            _dio_backend = detect_execution_backend(system, ngl)
            _sys_os = str(getattr(system, "os_name", "") or "").strip().lower()
            _dio_is_win_amd_vk = (
                (
                    _sys_os.startswith("win")
                    if _sys_os
                    else platform.system() == "Windows"
                )
                and _dio_backend == "vulkan"
                and any(
                    str(g.vendor or "").strip().lower() == "amd"
                    for g in (system.gpus or [])
                )
            )
            _dio_gpus = (
                [forced_gpu]
                if forced_gpu is not None
                else (
                    list(system.gpus)
                    if (has_multiple_gpus and system.gpus)
                    else ([primary_gpu] if primary_gpu is not None else [])
                )
            )
            _dio_n_embd = _metadata_arch_int(
                model.metadata or {}, str(model.architecture or ""), "embedding_length"
            )
            _dio_large_embd = _dio_n_embd >= 4096
            _dio_planned_ctx = (
                int(user_ctx)
                if user_ctx is not None
                else min(
                    131072,
                    max(
                        16384,
                        int(native_ctx_total or profile_max_total or 131072),
                    ),
                )
            )
            _dio_swa_gb = (
                0.0
                if perf_target.kv_to_ram
                else swa_kv_cache_gb_from_metadata(
                    model.metadata or {},
                    cache_k=placement_k,
                    cache_v=placement_v,
                    n_parallel=n_parallel,
                    ubatch=2048,
                )
            )
            _dio_est_kv_gb = (
                0.0
                if perf_target.kv_to_ram
                else max(
                    1.0,
                    (_dio_planned_ctx * placement_kv_per_tok) / 1024.0
                    + _dio_swa_gb
                    + 0.35,
                )
            )
            _dio_kv_reserve_gb = _dio_est_kv_gb
            _dio_gpu_safety_gb = 1.75 if _dio_is_win_amd_vk else 1.0

            def _calc_dio_cache_mib(cur_draft_gb: float) -> Tuple[int, int, int]:
                # Heavy shared-weight backbones (e.g. GLM-5.4 15.85 GiB,
                # NemoChonk-422B 16.51 GiB) step down ubatch on Vulkan (and to
                # 2048 on HIP, matching upstream common_moe_cache_fit) so
                # compute buffers leave maximum VRAM for --moe-cache-mib.
                vk_ub = 2048
                hip_ub = 4096
                if _dio_backend == "vulkan":
                    if shared_gpu_gb + cur_draft_gb >= 20.0:
                        vk_ub = 512
                        prim_comp, peer_comp = 2.8, 1.8
                    elif shared_gpu_gb >= 14.0:
                        vk_ub = 1024
                        prim_comp, peer_comp = 3.8, 2.4
                    else:
                        prim_comp = 6.0 if _dio_large_embd else 3.5
                        peer_comp = 3.5 if _dio_large_embd else 2.2
                else:
                    if shared_gpu_gb >= 14.0 and model_arch != "deepseek41":
                        hip_ub = 2048
                        prim_comp, peer_comp = 3.8, 2.5
                    else:
                        prim_comp = 5.8 if _dio_large_embd else 3.2
                        peer_comp = 5.0 if _dio_large_embd else 2.5
                draft_comp = 1.5 if cur_draft_gb >= 4.0 else 0.0
                prim_extras = (
                    vision_vram_gb
                    + cur_draft_gb
                    + draft_comp
                    + lora_vram_gb
                    + runtime_vram_overhead_gb
                    + recurrent_state_vram_gb
                )
                weights: List[float] = []
                for _g in _dio_gpus:
                    _g_free = max(0.0, float(_g.free_vram_mb) / 1024.0)
                    _w = max(0.0, _g_free - _dio_gpu_safety_gb)
                    if _g is primary_gpu:
                        _w = max(0.0, _w - prim_extras)
                    weights.append(max(0.1, _w))
                w_sum = sum(weights) or 1.0
                total_cap_gb = float("inf")
                for _idx, _g in enumerate(_dio_gpus):
                    _g_free = max(0.0, float(_g.free_vram_mb) / 1024.0)
                    _w_frac = weights[_idx] / w_sum
                    _g_comp = prim_comp if _g is primary_gpu else peer_comp
                    _g_used = (
                        _w_frac * (shared_gpu_gb + _dio_kv_reserve_gb)
                        + _g_comp
                        + _dio_gpu_safety_gb
                        + (prim_extras if _g is primary_gpu else 0.0)
                    )
                    _g_room = max(0.0, _g_free - _g_used)
                    if _dio_is_win_amd_vk:
                        _g_room = min(_g_room, 11.5)
                    total_cap_gb = min(
                        total_cap_gb,
                        _g_room / _w_frac if _w_frac > 0 else 0.0,
                    )
                if total_cap_gb == float("inf"):
                    total_cap_gb = 0.0
                mib = (int(min(total_cap_gb, total_expert_gb) * 1024) // 256) * 256
                return mib, vk_ub, hip_ub

            _dio_target_mib, _dio_vk_ub_cap, _dio_hip_ub_cap = _calc_dio_cache_mib(
                draft_vram_gb
            )
            # Windows AMD Vulkan enforces a 2 GiB single-buffer limit per 3D
            # cache bank tensor. On uniform-quant fused/latent MoEs (e.g.
            # NemoChonk-Flash-422B-Q2_K with moe_latent_size > 0), one bank
            # tensor holds 2/3 of a device's cache, capping safe Vulkan
            # --moe-cache-mib at <= 4352 MiB. Keep the extra VRAM busy by
            # holding trailing MoE layers statically in GPU VRAM (R9700 first).
            _dio_win_vk_uniform_2bank = bool(
                _dio_is_win_amd_vk
                and _metadata_arch_int(
                    model.metadata or {},
                    str(model.architecture or ""),
                    "moe_latent_size",
                )
                > 0
            )
            if _dio_win_vk_uniform_2bank and _dio_target_mib > 4352:
                _dio_target_mib = 4352
                _dio_vk_ub_cap = max(_dio_vk_ub_cap, 1024)

            # On Windows/Vulkan Direct-I/O, a multi-GiB external drafter beside
            # a heavy shared backbone can starve the MoE cache or push Vulkan
            # into WDDM shared RAM. When the draft leaves < 4 GiB of Vulkan MoE
            # cache in Auto mode, auto-disable the draft so Vulkan boots cleanly
            # and advise ROCm/HIP for MTP + Direct-I/O.
            if (
                _dio_backend == "vulkan"
                and not _dio_win_vk_uniform_2bank
                and user_ctx is None
                and draft_model is not None
                and draft_vram_gb >= 5.0
                and _dio_target_mib < 4096
            ):
                _no_draft_mib, _no_draft_vk_ub, _no_draft_hip_ub = _calc_dio_cache_mib(
                    0.0
                )
                if _no_draft_mib >= max(4096, _dio_target_mib + 2048):
                    _dropped_draft_gb = draft_vram_gb
                    _dropped_draft_name = draft_model.name
                    memory_disable_draft = True
                    draft_model = None
                    draft_vram_gb = 0.0
                    effective_free_vram += _dropped_draft_gb
                    effective_primary_free_vram += _dropped_draft_gb
                    effective_moe_vram += _dropped_draft_gb
                    _dio_target_mib = _no_draft_mib
                    _dio_vk_ub_cap = _no_draft_vk_ub
                    _dio_hip_ub_cap = _no_draft_hip_ub
                    runtime_cap_notes.append(
                        f"Disabled large external draft ({_dropped_draft_name}, "
                        f"{_dropped_draft_gb:.1f} GiB) on Vulkan Direct-I/O so the "
                        f"GPU MoE cache stays at {_dio_target_mib} MiB without "
                        "WDDM shared-RAM overflow (use ROCm/HIP to run MTP + Direct-I/O)."
                    )
            if _dio_target_mib >= 2048:
                # Default: all routed experts on host (-ncmoe <all>) + dynamic
                # GPU MoE cache. On Windows AMD Vulkan 2-bank uniform MoEs
                # capped at 4352 MiB, pack trailing full MoE layers statically
                # into remaining VRAM so the 32 GB GPU does not sit half-empty.
                _static_exp_gb = 0.0
                _dio_ncmoe = n_layers
                if _dio_win_vk_uniform_2bank and _active_exp_gb is not None:
                    _rem_static_vram = max(
                        0.0,
                        vram_pool_for_cache
                        - (
                            shared_gpu_gb
                            + _dio_kv_reserve_gb
                            + vision_vram_gb
                            + draft_vram_gb
                            + lora_vram_gb
                            + runtime_vram_overhead_gb
                            + recurrent_state_vram_gb
                            + (_dio_target_mib / 1024.0)
                            + 5.0
                            + 1.5 * max(1, len(_dio_gpus))
                        ),
                    )
                    _cutoff = n_layers
                    for _li in range(n_layers - 1, -1, -1):
                        _eb = _active_exp_gb[_li]
                        if _eb <= 0.0:
                            _cutoff = _li
                            continue
                        if _static_exp_gb + _eb <= _rem_static_vram:
                            _static_exp_gb += _eb
                            _cutoff = _li
                        else:
                            break
                    if _static_exp_gb > 0.0 and 0 < _cutoff < n_layers:
                        _dio_ncmoe = _cutoff
                n_cpu_moe = _dio_ncmoe
                full_off = False
                ngl = 999
                model_vram = shared_gpu_gb + _static_exp_gb
                model_ram = max(0.0, placement_model_size_gb - model_vram)
                cpu_expert_gb = max(0.0, total_expert_gb - _static_exp_gb)
                gpu_expert_gb = _static_exp_gb
                _dio_streaming_auto_dev_mib = _dio_target_mib
                auto_dio_moe_streaming = True
                # On b13435+ builds with --moe-cache-fit (except Windows AMD
                # Vulkan uniform 2-bank MoEs that need the explicit 4352 MiB
                # cap + static layers), let llama-server measure exact live
                # device/graph/drafter allocations at load time and fill both
                # GPUs up to the safe margin without conservative headroom loss.
                use_moe_cache_fit = bool(
                    not _dio_win_vk_uniform_2bank
                    and _dio_ncmoe == n_layers
                    and runtime_caps is not None
                    and runtime_caps.probed
                    and runtime_caps.supports_moe_cache_fit
                )
                if _static_exp_gb > 0.0:
                    runtime_cap_notes.append(
                        f"Auto Direct-I/O hybrid: {n_layers - _dio_ncmoe} trailing "
                        f"layer(s) ({_static_exp_gb:.1f} GB experts) kept statically in "
                        f"VRAM beside {_dio_target_mib} MiB Vulkan MoE cache "
                        f"(respects Windows AMD Vulkan 2 GiB single-buffer cap)."
                    )
                else:
                    runtime_cap_notes.append(
                        f"Auto Direct-I/O MoE streaming: all {n_layers} expert layers kept on host "
                        f"({total_expert_gb:.1f} GB) with {_dio_target_mib} MiB dynamic GPU MoE cache "
                        f"(avoids OS page-fault thrashing when experts exceed 1.2x free RAM)."
                    )
                if _dio_is_win_amd_vk:
                    runtime_cap_notes.append(
                        "Windows AMD Vulkan caps single MoE cache buffers at 2 GiB "
                        "(max_buffer_size) and cannot borrow compute buffers; GPU MoE cache "
                        "is safely capped. Use ROCm/HIP for a larger cache (+compute-buffer "
                        "borrowing) and higher speed."
                    )

        def _cache_free_budgets(disk_host_mode: bool) -> Tuple[int, int]:
            # Keep at least resident weights + vision + draft + runtime + safety +
            # a small working KV margin (1 GiB) free in VRAM.
            vram_weights = shared_gpu_gb if disk_host_mode else model_vram
            ram_weights = fixed_cpu_gb_local if disk_host_mode else model_ram
            base_vram_used = (
                vram_weights
                + vision_vram_gb
                + draft_vram_gb
                + runtime_vram_overhead_gb
                + moe_batch_vram_reserve_gb
                + recurrent_state_vram_gb
                + effective_vram_safety
                + (0.0 if perf_target.kv_to_ram else 1.0)
            )
            free_vram_mib_local = max(
                0, int((vram_pool_for_cache - base_vram_used) * 1024)
            )
            base_ram_used = (
                ram_weights
                + mapped_model_resident_gb
                + vision_ram_gb
                + prompt_cache_ram_gb
                + runtime_ram_overhead_gb
                + recurrent_state_ram_gb
                + ram_safety_gb
            )
            free_ram_mib_local = max(
                0, int((system.free_ram_gb - base_ram_used) * 1024)
            )
            if unified_memory:
                shared_avail_mib = max(
                    0,
                    int(
                        (
                            min(free_vram, max(0.0, system.free_ram_gb))
                            - max(effective_vram_safety, ram_safety_gb)
                            - vram_weights
                            - ram_weights
                            - mapped_model_resident_gb
                            - vision_vram_gb
                            - vision_ram_gb
                            - draft_vram_gb
                            - prompt_cache_ram_gb
                            - runtime_vram_overhead_gb
                            - runtime_ram_overhead_gb
                            - recurrent_state_total_gb
                            - 1.0
                        )
                        * 1024
                    ),
                )
                free_vram_mib_local = min(free_vram_mib_local, shared_avail_mib)
                free_ram_mib_local = min(free_ram_mib_local, shared_avail_mib)
            return free_vram_mib_local, free_ram_mib_local

        free_vram_for_cache_mib, free_ram_for_cache_mib = _cache_free_budgets(
            will_use_disk_host_cache
        )
        _eff_auto_size = bool(moe_cache_auto or auto_dio_moe_streaming)
        _eff_req_dev_mib = (
            _dio_streaming_auto_dev_mib if auto_dio_moe_streaming else req_dev_mib
        )
        moe_cache_plan = plan_moe_cache(
            is_moe=is_moe,
            has_gpu=has_gpu,
            unified_memory=unified_memory,
            total_expert_mib=int(round(total_expert_gb * 1024)),
            cpu_expert_mib=int(round(cpu_expert_gb * 1024)),
            free_vram_for_cache_mib=free_vram_for_cache_mib,
            free_ram_for_cache_mib=free_ram_for_cache_mib,
            supports_device_cache=supports_dev_cache,
            supports_host_cache=supports_host_cache,
            supports_cpu_share=supports_share_cache,
            storage_is_fast_ssd=storage_fast_ssd,
            is_capacity_mode=is_capacity_mode,
            enable_host_opt_in=bool(moe_cache_host_enabled),
            auto_size=_eff_auto_size,
            requested_device_mib=_eff_req_dev_mib,
            requested_host_mib=req_host_mib,
            requested_cpu_share_bps=req_share_bps,
        )
        if will_use_disk_host_cache and moe_cache_plan.host_mib == 0:
            # Host cache did not activate (e.g. insufficient RAM/VRAM for both
            # tiers), so GPU-resident experts remain in VRAM — re-plan against
            # the true post-model_vram headroom so VRAM is never over-allocated.
            free_vram_for_cache_mib, free_ram_for_cache_mib = _cache_free_budgets(False)
            moe_cache_plan = plan_moe_cache(
                is_moe=is_moe,
                has_gpu=has_gpu,
                unified_memory=unified_memory,
                total_expert_mib=int(round(total_expert_gb * 1024)),
                cpu_expert_mib=int(round(cpu_expert_gb * 1024)),
                free_vram_for_cache_mib=free_vram_for_cache_mib,
                free_ram_for_cache_mib=free_ram_for_cache_mib,
                supports_device_cache=supports_dev_cache,
                supports_host_cache=False,
                supports_cpu_share=supports_share_cache,
                storage_is_fast_ssd=storage_fast_ssd,
                is_capacity_mode=is_capacity_mode,
                enable_host_opt_in=False,
                auto_size=bool(moe_cache_auto),
                requested_device_mib=req_dev_mib,
                requested_host_mib=0,
                requested_cpu_share_bps=req_share_bps,
            )
        moe_cache_vram_gb = moe_cache_plan.device_mib / 1024.0
        moe_cache_host_ram_gb = moe_cache_plan.host_mib / 1024.0
        if moe_cache_plan.host_mib > 0:
            # PR #33248: routed experts become file-backed on disk (zero
            # double-counting in RAM/VRAM); device & host caches hold active
            # working sets in VRAM & RAM respectively.
            gpu_w_mib, cpu_w_mib, disk_mib = moe_weight_pools(
                int(round(shared_gpu_gb * 1024)),
                int(round(fixed_cpu_gb_local * 1024)),
                int(round(gpu_expert_gb * 1024)),
                int(round(cpu_expert_gb * 1024)),
                moe_cache_plan,
            )
            model_vram = gpu_w_mib / 1024.0
            model_ram = cpu_w_mib / 1024.0
            moe_disk_backed_gb = disk_mib / 1024.0
            n_cpu_moe = None
            full_off = False
            if (
                resolved_storage is not None
                and not resolved_storage.suitable_for_moe_host_cache
            ):
                runtime_cap_notes.append(
                    f"Model resides on '{resolved_storage.tier}' storage "
                    f"({resolved_storage.mount_point or 'unknown'}); SSD-backed MoE "
                    "host cache performs poorly on non-SSD/network media and may be slower than mmap."
                )
            if (
                resolved_storage is not None
                and resolved_storage.is_system_drive
                and 0.0 < resolved_storage.free_gb < 15.0
            ):
                runtime_cap_notes.append(
                    f"System drive ({resolved_storage.mount_point}) has only "
                    f"{resolved_storage.free_gb:.1f} GB free; avoid OS paging pressure."
                )
        elif (
            moe_cache_host_enabled
            and supports_host_cache
            and moe_cache_plan.host_mib == 0
        ):
            if not is_capacity_mode and req_host_mib == 0:
                runtime_cap_notes.append(
                    "Auto SSD-backed MoE host cache is reserved for Capacity (low_vram) mode "
                    "unless a positive host cache size is entered manually."
                )
            elif not storage_fast_ssd and req_host_mib == 0:
                tier_lbl = (
                    resolved_storage.tier if resolved_storage is not None else "unknown"
                )
                runtime_cap_notes.append(
                    f"Auto SSD-backed MoE host cache skipped: model storage tier is '{tier_lbl}' "
                    "(NVMe/SSD recommended; mmap/RAM offload stays active)."
                )
    if _deferred_moe_mem_err is not None and moe_cache_plan.host_mib <= 0:
        raise _deferred_moe_mem_err

    # ---- (2) Remaining KV budget — include vision/draft/state/moe-cache in total
    effective_vram_safety = (
        perf_target.moe_vram_safety_gb
        if (
            n_cpu_moe is not None
            or moe_cache_plan.device_mib > 0
            or _qwen_full_gpu_vram_cap > 0.0
        )
        else vram_safety_gb
    )
    if unified_memory:
        effective_vram_safety = max(effective_vram_safety, ram_safety_gb)
    moe_batch_vram_reserve_gb = (
        perf_target.moe_batch_vram_reserve_gb
        if n_cpu_moe is not None and n_cpu_moe > 0 and ngl > 0
        else 0.0
    )

    # Prefer one GPU when it can deliver the requested/model-maximum context
    # with the global Q8_0 cache default. Use a peer when Q8 needs its memory,
    # but never spread merely to obtain unquantised F16/BF16 KV.
    # Keep peers free whenever Q8 and the fixed footprint fit the primary.
    # A hard force_gpu pin remains authoritative even when it sacrifices context.
    planned_single_gpu = forced_gpu is not None
    vision_on_peer_gpu: Optional[GPUInfo] = None
    gpu_budget_free_vram = free_vram
    fixed_gpu_footprint = (
        model_vram
        + moe_cache_vram_gb
        + vision_vram_gb
        + draft_vram_gb
        + runtime_vram_overhead_gb
        + moe_batch_vram_reserve_gb
        + recurrent_state_vram_gb
    )
    if not planned_single_gpu and has_multiple_gpus and primary_gpu is not None:
        # A spread must respect the same per-card caps used by tensor placement;
        # raw summed free VRAM includes headroom that cannot safely host KV.
        gpu_budget_free_vram = max(combined_usable_vram_gb, _qwen_full_gpu_vram_cap)
        primary_cap = _gpu_usable_cap_gb(primary_gpu, True)
        if fixed_gpu_footprint <= primary_cap:
            quality_target_ctx = max(2048, int(target_ctx_for_placement))
            quality_rope_scaling = bool(
                force_rope_scale is True
                or profile_rope_scale
                or (
                    user_ctx is not None
                    and native_ctx > 0
                    and user_ctx > native_ctx
                    and (model.supports_rope_scale or profile_rope_scale)
                )
            )
            primary_raw_kv_budget = max(
                0.0,
                primary_cap - effective_vram_safety - fixed_gpu_footprint,
            )
            primary_usable_kv_budget = _usable_kv_budget_after_headroom(
                primary_raw_kv_budget,
                quality_target_ctx,
                n_parallel,
                quality_rope_scaling,
            )
            default_kv_gb = (
                quality_target_ctx * placement_kv_per_tok
            ) / 1024.0
            if default_kv_gb <= primary_usable_kv_budget * 0.98:
                planned_single_gpu = True
                gpu_budget_free_vram = primary_cap
        # For qwen4exp on b12977+ in Auto mode, if the full model + 64k KV fits
        # on the primary GPU once mmproj is hosted on an idle secondary GPU,
        # keep all transformer layers on primary_gpu (zero PCIe hops) and run
        # GPU-accelerated vision on the peer (--mmproj-device <peer>). Measured
        # live on Qwen4-35B-A3B: 579 -> 1,642-1,718 tok/s pp, 59.8 -> 86.9-100.4 t/s tg.
        if (
            not planned_single_gpu
            and _qwen_calibrated
            and user_ctx is None
            and full_off
        ):
            _peer_candidates = [
                g
                for g in system.gpus
                if g is not primary_gpu
                and gpu_usable_caps.get(id(g), 0.0) >= vision_vram_gb + 1.5
            ]
            _peer_gpu = (
                max(_peer_candidates, key=lambda g: gpu_usable_caps.get(id(g), 0.0))
                if (_peer_candidates and vision_vram_gb > 0 and not no_mmproj_offload)
                else None
            )
            _sg_is_throughput = (
                str(perf_target.name or "").strip().lower() == "throughput"
            )
            _sg_cap = (
                max(primary_cap, max(0.0, primary_free_vram_gb - 0.9))
                if _sg_is_throughput
                else primary_cap
            )
            _sg_ctx = min(_QWEN4EXP_SINGLE_GPU_MIN_CTX, int(target_ctx_for_placement))
            _sg_is_hip = (
                str(primary_gpu.runtime_backend or "").strip().lower() in {"hip", "rocm"}
            )
            _sg_compute_gb = _qwen4exp_device_compute_gb(
                _sg_ctx,
                256,
                n_parallel,
                gpu_count=1,
                is_hip=_sg_is_hip,
                cache_k=placement_k,
                cache_v=placement_v,
                has_embedded_mtp=bool(
                    draft_model is None
                    and model.has_embedded_mtp
                    and not embedded_mtp_draft_unusable(model)
                ),
                build_number=_qwen_build,
            )[0]
            _sg_fixed_gb = (
                model_vram
                + moe_cache_vram_gb
                + (0.0 if _peer_gpu is not None else vision_vram_gb)
                + draft_vram_gb
                + _sg_compute_gb
                + moe_batch_vram_reserve_gb
                + recurrent_state_vram_gb
            )
            _sg_safety = (
                perf_target.moe_vram_safety_gb
                if _sg_is_throughput
                else effective_vram_safety
            )
            if _sg_fixed_gb + _sg_safety < _sg_cap and _sg_ctx >= 16384:
                _sg_raw_kv = max(0.0, _sg_cap - _sg_safety - _sg_fixed_gb)
                _sg_usable_kv = (
                    _sg_raw_kv
                    if _sg_is_throughput
                    else _usable_kv_budget_after_headroom(
                        _sg_raw_kv, _sg_ctx, n_parallel, False
                    )
                )
                _sg_kv_gb = (_sg_ctx * placement_kv_per_tok) / 1024.0
                if _sg_kv_gb <= _sg_usable_kv * 0.98:
                    planned_single_gpu = True
                    vision_on_peer_gpu = _peer_gpu
                    gpu_budget_free_vram = _sg_cap
                    runtime_vram_overhead_gb = (
                        (
                            DIFFUSION_GEMMA_RUNTIME_VRAM_OVERHEAD_GB
                            if is_diffusion_gemma
                            else 0.0
                        )
                        + _sg_compute_gb
                    )

    _primary_vision_vram_gb = (
        0.0 if vision_on_peer_gpu is not None else vision_vram_gb
    )
    free_vram_after = max(
        0.0,
        gpu_budget_free_vram
        - effective_vram_safety
        - model_vram
        - moe_cache_vram_gb
        - _primary_vision_vram_gb
        - draft_vram_gb
        - runtime_vram_overhead_gb
        - moe_batch_vram_reserve_gb
        - recurrent_state_vram_gb,
    )
    # The RAM budget must also account for the mmproj when it is forced
    # into host RAM (--no-mmproj-offload → vision_ram_gb) and for the
    # host-memory prompt cache (prompt_cache_ram_gb) and MoE host cache
    # (moe_cache_host_ram_gb). Without these the KV-to-RAM budget (low_vram)
    # silently over-commits system RAM.
    free_ram_after = max(
        0.0,
        system.free_ram_gb
        - ram_safety_gb
        - model_ram
        - moe_cache_host_ram_gb
        - mapped_model_resident_gb
        - vision_ram_gb
        - prompt_cache_ram_gb
        - runtime_ram_overhead_gb
        - recurrent_state_ram_gb,
    )

    if unified_memory:
        # CPU and accelerator allocations consume one physical pool. Count all
        # resident components once and expose the same remainder to either
        # compute placement; never add RAM and VRAM capacities together.
        shared_available = min(free_vram, max(0.0, system.free_ram_gb))
        shared_remaining = max(
            0.0,
            shared_available
            - max(effective_vram_safety, ram_safety_gb)
            - model_vram
            - moe_cache_vram_gb
            - model_ram
            - moe_cache_host_ram_gb
            - mapped_model_resident_gb
            - vision_vram_gb
            - vision_ram_gb
            - draft_vram_gb
            - runtime_vram_overhead_gb
            - runtime_ram_overhead_gb
            - prompt_cache_ram_gb
            - moe_batch_vram_reserve_gb
            - recurrent_state_vram_gb
            - recurrent_state_ram_gb,
        )
        free_vram_after = shared_remaining
        free_ram_after = shared_remaining

    # KV-cache placement rules:
    #   - kv_to_ram (low_vram): the ENTIRE KV cache lives in system RAM via
    #     --no-kv-offload, regardless of model type. Attention compute
    #     follows the KV onto the CPU. This is the LOW-VRAM escape hatch —
    #     it lets an 8 GB-VRAM / 64 GB-RAM box reach 90k+ context on a
    #     20 GB MoE whose KV would never fit in the leftover VRAM. The
    #     experts are already mostly on CPU (--n-cpu-moe), so the marginal
    #     cost is slower attention, paid back with huge context headroom.
    #   - MoE on GPU: KV must live in VRAM only. The Vulkan backend
    #     crashes with GGML_ASSERT(addr) when MoE KV spills to RAM.
    #   - Dense full-offload: KV in VRAM only (it's already on GPU).
    #   - Dense partial: KV split MIRRORS layer split. The VRAM portion
    #     limits the total budget; RAM portion is intentionally capped
    #     so we never bleed multi-GB KV cache into slow main memory.
    #     This was the root cause of the gemma-31B-Q3-with-draft bug:
    #     the old code added free_ram_after wholesale and produced an
    #     11 GB KV cache living in RAM, dragging inference to a crawl.
    #   - CPU-only: KV lives entirely in RAM.
    #
    # The dense-hybrid RAM-KV cap is now tier-scaled (perf_target.
    # dense_kv_ram_cap_gb) and clamped to free RAM, replacing the old flat
    # 4 GB that ignored high-RAM systems. See the dense-hybrid branch below.

    no_kv_offload = False
    if is_diffusion_gemma and has_gpu:
        # The dedicated PR #24427 server keeps its F16 KV on the GPU and does
        # not copy common_params.no_kv_offload into its context params. This
        # runner-specific contract wins even over the generic low_vram tier:
        # budgeting against host RAM would approve a context the process still
        # allocates in VRAM.
        kv_budget_gb = free_vram_after
    elif perf_target.kv_to_ram and has_gpu:
        # LOW-VRAM mode: KV cache → system RAM via --no-kv-offload.
        # Budget is the RAM headroom (capped by the tier), NOT the VRAM
        # remainder — with KV offload disabled, no KV lands in VRAM.
        ram_kv = min(free_ram_after, perf_target.kv_ram_cap_gb)
        kv_budget_gb = ram_kv
        no_kv_offload = True
    elif unified_memory and has_gpu:
        # Placement changes which processor owns the cache, not physical
        # capacity. Both views point at the same deduplicated pool.
        kv_budget_gb = min(free_vram_after, free_ram_after)
    elif is_moe and has_gpu and ngl > 0 and not disable_moe_placement:
        if has_multiple_gpus and not planned_single_gpu:
            # MoE KV lives in VRAM and follows the layer split, so it must
            # fit inside the SAME per-card caps the spread enforces. Using
            # the raw free-VRAM remainder here (free_vram_after) hands the
            # KV sizing the per-card headroom the spread deliberately
            # reserves — the resulting context then physically cannot be
            # placed without pushing a card past its cap.
            kv_budget_gb = max(
                0.0,
                gpu_budget_free_vram
                - effective_vram_safety
                - model_vram
                - moe_cache_vram_gb
                - vision_vram_gb
                - draft_vram_gb
                - runtime_vram_overhead_gb
                - moe_batch_vram_reserve_gb
                - recurrent_state_vram_gb,
            )
        else:
            kv_budget_gb = free_vram_after
    elif full_off:
        # With KV offload enabled, every fully-offloaded layer allocates its
        # KV buffer on the GPU device. llama.cpp does not transparently spill
        # this cache into host RAM; only --no-kv-offload changes that. Budget
        # strictly from post-weight VRAM so the promised context can allocate.
        kv_budget_gb = free_vram_after
    elif ngl > 0 and n_layers > 0:
        # Dense hybrid: llama.cpp splits the KV cache BY LAYER — the KV of
        # GPU-resident layers lives in VRAM, the KV of CPU-resident layers in
        # RAM (no --no-kv-offload here). So the total context is bounded by
        # whichever SIDE fills first, not by a single additive pool:
        #     gpu_frac * kv_total <= free_vram_after   (VRAM side)
        #     cpu_frac * kv_total <= ram_cap           (RAM side)
        # => kv_total <= min(free_vram_after / gpu_frac, ram_cap / cpu_frac)
        #
        # This physically-correct per-side binding is only usable because
        # _decide_offload now RESERVES VRAM for KV (dense_kv_reserve_gb), so
        # free_vram_after is no longer ~0 and the VRAM term no longer collapses
        # to zero the way it did before the reservation existed (which is why
        # the old code fell back to an additive pool). The RAM cap is
        # tier-scaled and clamped to what is actually free — high-RAM systems
        # get a much larger CPU-side budget than the old flat 4 GB allowed.
        gpu_layer_fraction = ngl / n_layers
        ram_cap = min(free_ram_after, perf_target.dense_kv_ram_cap_gb)
        if gpu_layer_fraction >= 0.99:
            # Effectively full offload — treat KV as VRAM-only.
            kv_budget_gb = free_vram_after
        elif gpu_layer_fraction <= 0.0:
            # No GPU layers — should not happen (ngl > 0) but stay defensive.
            kv_budget_gb = ram_cap
        else:
            cpu_layer_fraction = 1.0 - gpu_layer_fraction
            vram_side = free_vram_after / gpu_layer_fraction
            ram_side = ram_cap / cpu_layer_fraction
            kv_budget_gb = max(0.0, min(vram_side, ram_side))
    else:
        # CPU-only — KV lives entirely in RAM.
        kv_budget_gb = free_ram_after

    # ---- (2.4) Experimental Q2 KV capability check (PR #33243 / RFC #33261)
    # Fail-closed: only active when the selected binary was probed, advertises
    # q2_1 or q2_0m in --help, runs on CPU or Vulkan, Flash Attention is on,
    # head dims are 64-element aligned (QK2_1=64), TurboQuant is off, and the
    # user explicitly opted into experimental Q2 KV.
    q2_cap = resolve_q2_kv_capability(
        runtime_binary,
        system,
        model,
        flash_attn,
        ngl,
        experimental_opt_in=bool(experimental_q2_kv),
        is_turbo=bool(turbo_kv),
        capabilities=runtime_caps,
    )
    allow_q2_auto = bool(q2_cap["auto_eligible"]) and not is_diffusion_gemma
    q2_token = str(q2_cap.get("token") or Q2_KV_CANONICAL_TYPE)
    if experimental_q2_kv and not allow_q2_auto and q2_cap.get("reason"):
        runtime_cap_notes.append(
            f"Experimental Q2 KV fallback unavailable: {q2_cap['reason']}"
        )

    # ---- (2.5) RoPE-Scaling (YaRN) auto-detection
    # Aktiviere RoPE-Scaling automatisch wenn:
    # 1. Modell RoPE-Scaling unterstützt (qwen2 etc.) ODER das YAML-Profil
    #    rope_scale.enabled=true setzt (erlaubt Profil-Autoren, RoPE-Scaling
    #    für Architekturen zu aktivieren die nicht in _ROPE_SCALE_SUPPORTED_ARCHS
    #    stehen — z.B. phi3/Phi-4 mit nativem 16k-Kontext aber 128k-Kapazität)
    # 2. Genügend Speicher für Context > native_ctx vorhanden ist
    # 3. Entweder profil-configured (rope_scale.enabled=true) ODER
    #    berechneter max_fit_ctx überschreitet native_ctx
    rope_scaled_ctx = 0
    rope_scaling_active = False

    if (
        (model.supports_rope_scale or profile_rope_scale)
        and native_ctx > 0
        and native_ctx < profile_rope_max
    ):
        # The RoPE capacity ceiling must include the Q4 memory fallback (or Q2
        # when explicitly enabled and runtime-verified); final selection still
        # prefers Q8 if the resulting target fits.
        kv_per_tok_min = base_kv_mb * kv_quant_factor(
            q2_token if allow_q2_auto else KV_CAPACITY_FALLBACK_TYPE
        )

        # ---- RoPE-Ziel-Context ----------------------------------------
        # Wie weit wir via YaRN ausdehnen wollen. Das alte Gate prüfte
        # `desired_ctx > native_ctx` mit desired_ctx = profile.max_context
        # — da jedes Profil max_context sinnvollerweise auf den NATIVEN
        # Context setzt (z.B. qwen3_5-3_6.yaml: 262144 = nativ), war das
        # strukturell nie erfüllt: RoPE-Scaling aktivierte in KEINEM Modus,
        # nicht einmal bei rope_scale.enabled=true (der Schalter war Dead
        # Code). YaRN wurde ausschließlich über den GUI-Expert-Schalter
        # (force_rope_scale) emittiert.
        #
        # Opt-in-Reihenfolge (erster Treffer gewinnt):
        #   1. Profil rope_scale.enabled=true  → profile_rope_max (z.B. 1M)
        #   2. User pinnt user_ctx > native   → genau dieser Wert
        #   3. Sonst (Auto, enabled=false)     → keine Ausdehnung
        # Fall 3 respektiert bewusst die Profil-Default-Entscheidung
        # („Standard aus"): YaRN über native hinaus hat einen
        # Qualitätspreis und darf nicht still für jedes Qwen-Modell
        # aktiviert werden, nur weil RAM vorhanden ist.
        if profile_rope_scale:
            rope_target_ctx = (
                user_ctx if user_ctx is not None else profile_rope_max_total
            )
        elif user_ctx is not None and user_ctx > native_ctx_total:
            rope_target_ctx = user_ctx
        else:
            rope_target_ctx = 0

        if rope_target_ctx > native_ctx_total:
            # llama-server's -c is the TOTAL KV pool across all slots (1x),
            # while _kv_headroom_reserve accounts for 0.6 GB/slot workspace.
            kv_budget_per_slot_gb = kv_budget_gb

            budget_ctx = (
                int((kv_budget_per_slot_gb * 1024) / kv_per_tok_min)
                if kv_per_tok_min > 0
                else 0
            )

            # PARTIELLE Aktivierung: schon einschalten, sobald das Budget
            # MEHR als native_ctx_total zulässt.
            if budget_ctx > native_ctx_total:
                rope_scaled_ctx = min(
                    budget_ctx, rope_target_ctx, profile_rope_max_total
                )
                rope_scaling_active = True

    # Expert override: force_rope_scale = True turns it on unconditionally;
    # force_rope_scale = False turns it off. Either choice respects native_ctx_total
    # as a hard upper bound unless forced.
    if force_rope_scale is True:
        rope_scaled_ctx = min(
            (user_ctx if user_ctx is not None else profile_rope_max_total),
            profile_rope_max_total,
        )
        rope_scaling_active = True
    elif force_rope_scale is False:
        rope_scaled_ctx = 0
        rope_scaling_active = False

    # ---- (2.6) Compute-buffer reserve (long-context / YaRN OOM guard)
    # The KV budget accounts for the KV cache itself but NOT for the GPU
    # compute buffer / flash-attention scratch that llama.cpp's Vulkan/ROCm
    # backend allocates on top. That scratch grows with context length and
    # YaRN amplifies it; at ~1 M tokens it reaches several GB. With only the
    # thin safety band (0.15–0.30 GB) + a 0.5 % rounding factor reserved, the
    # card was driven to ~99.5 % utilisation and vkAllocateMemory failed
    # ("Vulkan buffer error"), crashing the server on the retry. We withhold
    # a context-scaled headroom so no mode can reach that brink.
    _reserve_target_ctx = (
        user_ctx
        if user_ctx is not None
        else (rope_scaled_ctx if rope_scaling_active else profile_max_total)
    )
    if n_parallel > 1 and not no_kv_offload and not is_qwen4exp:
        _swa_est_gb = swa_kv_cache_gb_from_metadata(
            model.metadata or {},
            cache_k=placement_k,
            cache_v=placement_v,
            n_parallel=n_parallel,
            ubatch=512,
        )
        _extra_swa_gb = max(0.0, _swa_est_gb - 0.35 * n_parallel)
        if _extra_swa_gb > 0:
            kv_budget_gb = max(0.0, kv_budget_gb - _extra_swa_gb)
    raw_kv_budget_gb = kv_budget_gb
    _apply_kv_headroom = not (
        _qwen_full_gpu_vram_cap > 0.0
        or (
            planned_single_gpu
            and vision_on_peer_gpu is not None
            and str(perf_target.name or "").strip().lower() == "throughput"
        )
    )
    if _apply_kv_headroom:
        kv_budget_gb = _usable_kv_budget_after_headroom(
            kv_budget_gb,
            _reserve_target_ctx,
            n_parallel,
            rope_scaling_active,
        )

    # ---- (3) Context + KV quant

    # Bestimme das effektive Modell-Maximum für die KV-Quantisierung:
    # - rope_scaled_ctx: erweiterbares Maximum via YaRN (wenn aktiviert)
    # - native_ctx_total: natives Maximum × nicht-unifizierte Slots
    model_ctx_limit = rope_scaled_ctx if rope_scaled_ctx > 0 else native_ctx_total
    if model_ctx_limit <= 0:
        model_ctx_limit = profile_max_total
    # DiffusionGemma's dedicated server has a huge F16 KV cache that OOMs
    # long before the generic 32k auto floor would ever bind, and its
    # canvas-based generation (256-token blocks) needs little context. Cap
    # the model limit at the profile's max_context (4096) so the auto path
    # honours it instead of being overridden by native_ctx (262144).
    if is_diffusion_gemma and user_ctx is None:
        model_ctx_limit = min(model_ctx_limit, profile_max_total)
    # Decision models answer one short typed prompt per request and generate
    # nothing; a 262k window inherited from the Qwen/Gemma backbone would only
    # allocate KV that /v1/systemone never fills.
    # Non-causal encoders (embedding models) read every input in one physical
    # batch, so a native window beyond the profile's limit is unusable too
    # (EmbeddingGemma 2 reports 262144 but encodes at most 8192 tokens).
    if (
        decision_model_type(model) or single_batch_prompt_tokens(model)
    ) and user_ctx is None:
        model_ctx_limit = min(model_ctx_limit, profile_max_total)
    # Profiles whose GGUF declares a larger context_length than the model's
    # validated / recommended window (e.g. Edama Petit 0.1: 262,144 GGUF vs
    # 65,536 validated preview; Mage-VL: 262,144 vs 32,768; Nemotron-3-Nano-Omni:
    # 1M vs 256k practical default; OCR models) opt into capping Auto context
    # at profile.max_context while still allowing manual user_ctx overrides.
    if (
        getattr(profile, "cap_auto_context", False)
        and user_ctx is None
        and profile_max_total > 0
    ):
        model_ctx_limit = min(model_ctx_limit, profile_max_total)
    # Direct-I/O MoE streaming (huge MoE > 1.2x RAM) pairs a large dynamic GPU
    # MoE cache with large prefill ubatches (-ub 2048/4096). Keep default Auto
    # context at <= 128k so ctx x ubatch compute buffers stay bounded and max
    # VRAM goes to the GPU MoE cache; users can still slide context up to 1M
    # manually and Section (4b) steps ubatch down proportionally.
    if auto_dio_moe_streaming and user_ctx is None:
        _dio_auto_ctx_cap = 131072 * (
            1 if kv_unified_effective else max(1, n_parallel)
        )
        model_ctx_limit = min(model_ctx_limit, _dio_auto_ctx_cap)

    # Pick precision against the context Auto will actually attempt. The old
    # target used profile_max even when the final auto branch aimed at a larger
    # native/YaRN limit. Once F16 upgrades became possible this mismatch chose
    # F16 for an easy 8k profile target, then discovered it could only hold
    # 152k of a 262k+ model — sacrificing context despite denser KV fitting it.
    target_ctx = user_ctx if user_ctx is not None else model_ctx_limit

    # Expert overrides for KV-quant: when both K and V are pinned we
    # respect the user's pair as-is; when only one is pinned we still
    # let _pick_kv_quant decide the other within budget.
    #
    # Default CUDA FA builds require supported symmetric quant pairs.
    # Auto therefore stays symmetric on all vendors; keep the legacy
    # asymmetric argument for caller compatibility. Manual pins are untouched.
    primary_vendor = (
        primary_gpu.vendor if primary_gpu else system.primary_vendor
    ).lower()
    auto_asymmetric_kv = primary_vendor != "nvidia"

    kv_quant_strategy = "symmetric"
    if is_diffusion_gemma:
        # PR #24427's llama-diffusion-gemma-server ignores -ctk/-ctv (its
        # model/context params do not apply cache_type_k/v), so any denser
        # quant the AutoTuner would pick is a lie. Surface the honest F16
        # estimate (base_kv_mb is already metadata-F16) and F16 labels so
        # the displayed KV footprint matches what the server actually
        # allocates, hardening the placement against the Vulkan OOM.
        cache_k, cache_v = "f16", "f16"
        kv_quant_strategy = "symmetric"
    elif force_cache_k is not None and force_cache_v is not None:
        cache_k, cache_v = force_cache_k, force_cache_v
        if turbo_kv:
            cache_k = _turbo_quant_for(cache_k)
            cache_v = _turbo_quant_for(cache_v)
            kv_quant_strategy = "manual+turbo"
        else:
            kv_quant_strategy = "manual"
    else:
        if kv_compatibility_reason:
            cache_k, cache_v = "f16", "f16"
            kv_quant_strategy = "compatibility-f16"
        else:
            cache_k, cache_v = _pick_kv_quant(
                profile.recommended_kv_quant,
                target_ctx,
                base_kv_mb,
                kv_budget_gb,
                model_ctx_limit,
                turbo=turbo_kv,
                asymmetric=auto_asymmetric_kv,
                base_k_per_token_mb=base_k_mb,
                base_v_per_token_mb=base_v_mb,
                force_cache_k=force_cache_k,
                force_cache_v=force_cache_v,
                allow_q2_fallback=allow_q2_auto,
                q2_label=q2_token,
            )
        if force_cache_k is not None:
            cache_k = _turbo_quant_for(force_cache_k) if turbo_kv else force_cache_k
        if force_cache_v is not None:
            cache_v = _turbo_quant_for(force_cache_v) if turbo_kv else force_cache_v
        if cache_k != cache_v:
            kv_quant_strategy = "asymmetric"
        if turbo_kv and not kv_compatibility_reason:
            kv_quant_strategy = (
                f"{kv_quant_strategy}+turbo"
                if kv_quant_strategy != "symmetric"
                else "turbo"
            )

    # Never silently overwrite an explicit manual Q2 KV pin — surface a clear
    # runtime-compatibility warning instead so the user knows why it may fail.
    if (
        (is_q2_kv_type(force_cache_k) or is_q2_kv_type(force_cache_v))
        and not q2_cap.get("available")
        and q2_cap.get("reason")
    ):
        runtime_cap_notes.append(
            f"Manual Q2 KV selection ({cache_k}/{cache_v}): {q2_cap['reason']}"
        )

    # Resolve speculative drafter KV-cache quantization and per-token VRAM cost.
    draft_cache_k, draft_cache_v, draft_kv_notes = _resolve_draft_kv_config(
        draft_model,
        cache_k,
        cache_v,
        flash_attn,
        q2_cap,
        runtime_caps,
        force_draft_cache_k=force_draft_cache_k,
        force_draft_cache_v=force_draft_cache_v,
    )
    runtime_cap_notes.extend(draft_kv_notes)
    draft_k_mb, draft_v_mb = (
        kv_per_token_parts_mb_from_metadata(draft_model.metadata)
        if draft_model is not None
        else (0.0, 0.0)
    )
    draft_per_tok_mb = (
        draft_k_mb * kv_quant_factor(draft_cache_k or "f16")
        + draft_v_mb * kv_quant_factor(draft_cache_v or "f16")
        if (draft_k_mb + draft_v_mb) > 0
        else 0.0
    )

    # Embedded MTP (draft-mtp) allocates its NextN KV (and QSA indexer) cache
    # in F16 unconditionally (common/speculative.cpp), even when the target
    # uses quantized -ctk/-ctv. Add the (1.0 - factor) F16 premium so high-ctx
    # plans on Qwen4-35B-A3B (+1.70 GiB at 1M q4_0) and Qwen3.8-27B do not
    # under-budget the trailing MTP layer.
    embedded_mtp_active = bool(
        draft_model is None
        and model.has_embedded_mtp
        and not embedded_mtp_draft_unusable(model)
    )
    mtp_k_mb, mtp_v_mb = (
        _embedded_mtp_kv_parts_mb(model, base_k_mb, base_v_mb)
        if embedded_mtp_active
        else (0.0, 0.0)
    )
    _fk = kv_quant_factor(cache_k)
    _fv = kv_quant_factor(cache_v)
    actual_k_per_tok_mb = base_k_mb * _fk + mtp_k_mb * max(0.0, 1.0 - _fk)
    actual_v_per_tok_mb = base_v_mb * _fv + mtp_v_mb * max(0.0, 1.0 - _fv)
    actual_per_tok_mb = actual_k_per_tok_mb + actual_v_per_tok_mb
    effective_kv_per_tok_for_budget = actual_per_tok_mb + (
        0.0 if no_kv_offload else draft_per_tok_mb
    )

    # Memory-safe ceiling — computed ONCE and used by both the auto and
    # the user-pin paths. Dividiere durch n_parallel, da llama-server N
    # Slots anlegt (jeder Slot braucht einen vollen KV-Buffer der
    # angeforderten Größe). Ohne diese Division würde llama-server "auto"
    # n_parallel auf z.B. 4 setzen und 4× das Budget belegen.
    #
    # Beispiel: 21 GB KV-Budget, n_parallel=1 →
    #   max_fit_ctx bei Q8 (0.060 MB/tok) = 356k → cap auf 262k ✓
    #   RAM-Nutzung ~3 GB statt ~60 GB (bei n_parallel=4 ohne diesen Fix).
    max_fit_ctx: int = 0  # also surfaced to the floor guard below
    pin_clamped_to_budget: Optional[int] = None
    kv_budget_per_slot_gb = kv_budget_gb
    if effective_kv_per_tok_for_budget > 0:
        if is_qwen4exp and user_ctx is not None:
            # Avoid double-penalizing high manual user_ctx: free_vram_after
            # already subtracted qwen_gpu_plan_gb evaluated at target_ctx, and
            # _usable_kv_budget_after_headroom evaluated at user_ctx would
            # shrink max_fit_ctx whenever user_ctx exceeds capacity. Re-fold
            # qwen_gpu_plan_gb into the raw pool and solve monotonically with
            # the true per-token QSA + KV cost.
            _qfit_gpus = (
                [g for g in system.gpus if gpu_usable_caps.get(id(g), 0.0) > 0]
                if (has_multiple_gpus and not planned_single_gpu)
                else ([primary_gpu] if primary_gpu is not None else [])
            )
            _qfit_gpu_count = max(1, len(_qfit_gpus))
            _qfit_is_hip = bool(_qfit_gpus) and all(
                str(g.runtime_backend or "").strip().lower() in {"hip", "rocm"}
                for g in _qfit_gpus
            )
            _qfit_ub = min(qwen4exp_ubatch, 64) if user_ctx > 262144 else qwen4exp_ubatch
            _qfit_gpu_per_tok_mb = (
                _qwen4exp_device_compute_gb(
                    1,
                    _qfit_ub,
                    n_parallel,
                    gpu_count=_qfit_gpu_count,
                    is_hip=_qfit_is_hip,
                    cache_k=cache_k,
                    cache_v=cache_v,
                    has_embedded_mtp=embedded_mtp_active,
                    build_number=_qwen_build,
                )[0]
                * 1024.0
            )
            _qfit_host_per_tok_mb = (
                _qwen4exp_host_runtime_gb(
                    1, _qfit_ub, n_parallel, build_number=_qwen_build
                )[1]
                * 1024.0
            )
            _qfit_raw_gb = raw_kv_budget_gb + (
                qwen_gpu_plan_gb + qwen_host_plan_gb
                if unified_memory
                else (0.0 if no_kv_offload else qwen_gpu_plan_gb)
            )
            _qfit_per_tok_mb = effective_kv_per_tok_for_budget + (
                _qfit_gpu_per_tok_mb + _qfit_host_per_tok_mb
                if unified_memory
                else (
                    _qfit_host_per_tok_mb
                    if no_kv_offload
                    else _qfit_gpu_per_tok_mb
                )
            )
            max_fit_ctx = _solve_max_fit_ctx_with_headroom(
                _qfit_raw_gb,
                _qfit_per_tok_mb,
                n_parallel,
                rope_scaling_active,
                apply_headroom=_apply_kv_headroom,
            )
        else:
            max_fit_ctx = _solve_max_fit_ctx_with_headroom(
                raw_kv_budget_gb,
                effective_kv_per_tok_for_budget,
                n_parallel,
                rope_scaling_active,
                apply_headroom=_apply_kv_headroom,
            )
    else:
        max_fit_ctx = profile_max_total

    _align_step = (
        256 * n_parallel if (n_parallel > 1 and not kv_unified_effective) else 0
    )
    _ctx_floor = max(2048, _align_step) if _align_step > 0 else 2048

    # A UI minimum is not a memory budget. Returning 2k when even that
    # cannot allocate hides exhausted RAM behind an apparently valid config.
    if actual_per_tok_mb > 0 and max_fit_ctx < _ctx_floor:
        raise MemoryError(
            f"Insufficient KV/compute memory for the minimum {_ctx_floor:,}-token "
            f"context (estimated capacity: {max_fit_ctx:,} tokens). "
            "Disable vision/drafting or the host prompt cache, free memory, "
            "or use a smaller model; low_vram requires spare system RAM."
        )

    if user_ctx is not None:
        ctx = user_ctx
        if model_ctx_limit > 0 and ctx > model_ctx_limit:
            ctx = model_ctx_limit
        if actual_per_tok_mb > 0 and ctx > max_fit_ctx:
            pin_clamped_to_budget = ctx
            ctx = max_fit_ctx
            if _align_step > 0:
                ctx = max(_ctx_floor, (ctx // _align_step) * _align_step)
    else:
        if model_ctx_limit > 0:
            ctx = min(max_fit_ctx, model_ctx_limit)
        else:
            ctx = min(max_fit_ctx, profile_max_total * 3)

    if user_ctx is None:
        _PREF_MIN_CTX = 32768
        effective_min = _PREF_MIN_CTX
        if model_ctx_limit > 0 and model_ctx_limit < effective_min:
            effective_min = (model_ctx_limit // 1024) * 1024
        if actual_per_tok_mb > 0 and max_fit_ctx < effective_min:
            effective_min = max(_ctx_floor, (max_fit_ctx // 1024) * 1024)
        ctx = max(effective_min, (ctx // 1024) * 1024)
        if _align_step > 0:
            ctx = max(_ctx_floor, (ctx // _align_step) * _align_step)
        if _qwen_calibrated and ctx > _QWEN4EXP_AUTO_FAST_MAX_CTX:
            ctx = _QWEN4EXP_AUTO_FAST_MAX_CTX
        if (
            _qwen_calibrated
            and (
                _qwen_full_gpu_vram_cap > 0.0
                or (
                    planned_single_gpu
                    and vision_on_peer_gpu is not None
                    and str(perf_target.name or "").strip().lower() == "throughput"
                )
            )
            and ctx > _QWEN4EXP_SINGLE_GPU_MIN_CTX
        ):
            ctx = _QWEN4EXP_SINGLE_GPU_MIN_CTX
    else:
        ctx = max(_ctx_floor, ctx)

    # qwen4exp's QSA graph is not represented by ordinary KV bytes. Apply a
    # final physical two-pool ceiling now that cache precision and placement
    # are known. Multi-GPU HIP quantized-KV builds allocate a ~2.8x larger QSA
    # workspace on *every* GPU plus an embedded MTP compute buffer on the last
    # GPU (measured on b13007 dual-RDNA4).
    qwen_per_gpu_actual_gb = 0.0
    qwen_last_gpu_mtp_gb = 0.0
    if is_qwen4exp:
        base_runtime_vram_gb = (
            DIFFUSION_GEMMA_RUNTIME_VRAM_OVERHEAD_GB if is_diffusion_gemma else 0.0
        )
        _qwen_active_gpus = (
            [g for g in system.gpus if gpu_usable_caps.get(id(g), 0.0) > 0]
            if (has_multiple_gpus and not planned_single_gpu)
            else ([primary_gpu] if primary_gpu is not None else [])
        )
        _qwen_gpu_count = max(1, len(_qwen_active_gpus))
        _qwen_is_hip = bool(_qwen_active_gpus) and all(
            str(g.runtime_backend or "").strip().lower() in {"hip", "rocm"}
            for g in _qwen_active_gpus
        )
        kv_per_ctx_gb = actual_per_tok_mb / 1024.0
        qwen_gpu_per_ctx_gb = _qwen4exp_device_compute_gb(
            1,
            qwen4exp_ubatch,
            n_parallel,
            gpu_count=_qwen_gpu_count,
            is_hip=_qwen_is_hip,
            cache_k=cache_k,
            cache_v=cache_v,
            has_embedded_mtp=embedded_mtp_active,
            build_number=_qwen_build,
        )[0]
        _q_fixed_host_gb, qwen_host_per_ctx_gb = _qwen4exp_host_runtime_gb(
            1, qwen4exp_ubatch, n_parallel, build_number=_qwen_build
        )

        if unified_memory:
            shared_fixed_gb = (
                model_vram
                + moe_cache_vram_gb
                + model_ram
                + moe_cache_host_ram_gb
                + mapped_model_resident_gb
                + vision_vram_gb
                + vision_ram_gb
                + draft_vram_gb
                + base_runtime_vram_gb
                + _q_fixed_host_gb
                + prompt_cache_ram_gb
                + moe_batch_vram_reserve_gb
                + recurrent_state_total_gb
                + max(effective_vram_safety, ram_safety_gb)
            )
            shared_dynamic_per_ctx_gb = (
                qwen_gpu_per_ctx_gb
                + qwen_host_per_ctx_gb
                + kv_per_ctx_gb
                + draft_per_tok_mb / 1024.0
            )
            shared_cap_gb = min(free_vram, max(0.0, system.free_ram_gb))
            qwen_physical_max_ctx = int(
                max(0.0, shared_cap_gb - shared_fixed_gb)
                / max(shared_dynamic_per_ctx_gb, 1e-12)
            )
        else:
            gpu_fixed_gb = (
                model_vram
                + moe_cache_vram_gb
                + _primary_vision_vram_gb
                + draft_vram_gb
                + base_runtime_vram_gb
                + moe_batch_vram_reserve_gb
                + recurrent_state_vram_gb
                + effective_vram_safety
            )
            host_fixed_gb = (
                model_ram
                + moe_cache_host_ram_gb
                + mapped_model_resident_gb
                + vision_ram_gb
                + prompt_cache_ram_gb
                + recurrent_state_ram_gb
                + _q_fixed_host_gb
                + ram_safety_gb
            )
            gpu_dynamic_per_ctx_gb = (
                qwen_gpu_per_ctx_gb
                + (0.0 if no_kv_offload else kv_per_ctx_gb)
                + draft_per_tok_mb / 1024.0
            )
            host_dynamic_per_ctx_gb = qwen_host_per_ctx_gb + (
                kv_per_ctx_gb if no_kv_offload else 0.0
            )
            gpu_max_ctx = int(
                max(0.0, gpu_budget_free_vram - gpu_fixed_gb)
                / max(gpu_dynamic_per_ctx_gb, 1e-12)
            )
            host_max_ctx = int(
                max(0.0, system.free_ram_gb - host_fixed_gb)
                / max(host_dynamic_per_ctx_gb, 1e-12)
            )
            qwen_physical_max_ctx = min(gpu_max_ctx, host_max_ctx)

        if ctx > qwen_physical_max_ctx and user_ctx is not None and qwen4exp_ubatch > 64:
            # Explicit long-context pin (e.g. 512k/1M): step ubatch down toward
            # 64 before sacrificing the user's requested context length.
            for _step_ub in (128, 64):
                if _step_ub >= qwen4exp_ubatch:
                    continue
                _step_gpu_per = _qwen4exp_device_compute_gb(
                    1,
                    _step_ub,
                    n_parallel,
                    gpu_count=_qwen_gpu_count,
                    is_hip=_qwen_is_hip,
                    cache_k=cache_k,
                    cache_v=cache_v,
                    has_embedded_mtp=embedded_mtp_active,
                    build_number=_qwen_build,
                )[0]
                _step_fh, _step_host_per = _qwen4exp_host_runtime_gb(
                    1, _step_ub, n_parallel, build_number=_qwen_build
                )
                if unified_memory:
                    _step_dyn = (
                        _step_gpu_per
                        + _step_host_per
                        + kv_per_ctx_gb
                        + draft_per_tok_mb / 1024.0
                    )
                    _step_max = int(
                        max(
                            0.0,
                            shared_cap_gb - (shared_fixed_gb - _q_fixed_host_gb + _step_fh),
                        )
                        / max(_step_dyn, 1e-12)
                    )
                else:
                    _step_gdyn = (
                        _step_gpu_per
                        + (0.0 if no_kv_offload else kv_per_ctx_gb)
                        + draft_per_tok_mb / 1024.0
                    )
                    _step_hdyn = _step_host_per + (
                        kv_per_ctx_gb if no_kv_offload else 0.0
                    )
                    _step_gmax = int(
                        max(0.0, gpu_budget_free_vram - gpu_fixed_gb)
                        / max(_step_gdyn, 1e-12)
                    )
                    _step_hmax = int(
                        max(
                            0.0,
                            system.free_ram_gb
                            - (host_fixed_gb - _q_fixed_host_gb + _step_fh),
                        )
                        / max(_step_hdyn, 1e-12)
                    )
                    _step_max = min(_step_gmax, _step_hmax)
                if _step_max > qwen_physical_max_ctx:
                    qwen4exp_ubatch = _step_ub
                    qwen_physical_max_ctx = _step_max
                    if qwen_physical_max_ctx >= ctx:
                        break

        if qwen_physical_max_ctx < _ctx_floor:
            raise MemoryError(
                "qwen4exp fixed model/runtime reservations leave insufficient "
                f"RAM or VRAM for the minimum {_ctx_floor:,}-token context"
            )
        if ctx > qwen_physical_max_ctx:
            if user_ctx is not None and pin_clamped_to_budget is None:
                pin_clamped_to_budget = ctx
            ctx = qwen_physical_max_ctx
            if _align_step > 0:
                ctx = max(_ctx_floor, (ctx // _align_step) * _align_step)

        _eff_indexer_topk = int(resolved_indexer_top_k or 0)
        _def_indexer_topk = int(_indexer_ov_info["default"] or 2048)
        # On b12977+, upgrade qwen4exp ubatch for faster prefill (live-verified
        # +130% pp at 131k on Qwen4-35B-A3B and +6× on Q3.8-FN) when the final
        # context fits comfortably inside physical GPU & RAM budgets.
        if _qwen_calibrated:
            _tname = str(perf_target.name or "").strip().lower()
            if ctx <= 131072:
                _want_ub = 256 if _tname in {"safe", "low_vram"} else 512
            elif ctx <= 262144:
                _want_ub = 128 if _tname in {"safe", "low_vram"} else 256
            else:
                _want_ub = qwen4exp_ubatch
            for _cand_ub in sorted(
                {
                    u
                    for u in (_want_ub, 256, 128)
                    if qwen4exp_ubatch < u <= _want_ub
                },
                reverse=True,
            ):
                _cg = _qwen4exp_device_compute_gb(
                    ctx,
                    _cand_ub,
                    n_parallel,
                    gpu_count=_qwen_gpu_count,
                    is_hip=_qwen_is_hip,
                    cache_k=cache_k,
                    cache_v=cache_v,
                    has_embedded_mtp=embedded_mtp_active,
                    indexer_top_k=_eff_indexer_topk,
                    indexer_top_k_default=_def_indexer_topk,
                    build_number=_qwen_build,
                )[0]
                _cfh, _ch = _qwen4exp_host_runtime_gb(
                    ctx, _cand_ub, n_parallel, build_number=_qwen_build
                )
                _kv_now = (ctx * actual_per_tok_mb) / 1024.0
                _dkv_now = (ctx * draft_per_tok_mb) / 1024.0
                if unified_memory:
                    _ok_ub = (
                        shared_fixed_gb
                        - _q_fixed_host_gb
                        + _cfh
                        + _cg
                        + _ch
                        + _kv_now
                        + _dkv_now
                        <= shared_cap_gb
                    )
                else:
                    _ok_ub = (
                        gpu_fixed_gb
                        + _cg
                        + (0.0 if no_kv_offload else _kv_now)
                        + _dkv_now
                        <= gpu_budget_free_vram
                        and host_fixed_gb
                        - _q_fixed_host_gb
                        + _cfh
                        + _ch
                        + (_kv_now if no_kv_offload else 0.0)
                        <= system.free_ram_gb
                    )
                if _ok_ub:
                    qwen4exp_ubatch = _cand_ub
                    break
        _q_fixed_actual_gb, qwen_host_actual_gb = _qwen4exp_host_runtime_gb(
            ctx, qwen4exp_ubatch, n_parallel, build_number=_qwen_build
        )
        (
            qwen_gpu_actual_gb,
            qwen_per_gpu_actual_gb,
            qwen_last_gpu_mtp_gb,
        ) = _qwen4exp_device_compute_gb(
            ctx,
            qwen4exp_ubatch,
            n_parallel,
            gpu_count=_qwen_gpu_count,
            is_hip=_qwen_is_hip,
            cache_k=cache_k,
            cache_v=cache_v,
            has_embedded_mtp=embedded_mtp_active,
            indexer_top_k=_eff_indexer_topk,
            indexer_top_k_default=_def_indexer_topk,
            build_number=_qwen_build,
        )
        runtime_vram_overhead_gb = base_runtime_vram_gb + qwen_gpu_actual_gb
        runtime_ram_overhead_gb = _q_fixed_actual_gb + qwen_host_actual_gb

        # A host/QSA cap can make the eventual context much smaller than the
        # target used to choose Q4. Reconsider Q8 at that exact context, without
        # sacrificing tokens or bypassing either physical memory pool.
        if (
            not turbo_kv
            and not kv_compatibility_reason
            and force_cache_k is None
            and force_cache_v is None
            and cache_k == cache_v == KV_CAPACITY_FALLBACK_TYPE
        ):
            candidate = _pick_kv_quant(
                profile.recommended_kv_quant,
                ctx,
                base_kv_mb,
                kv_budget_gb,
                model_ctx_limit,
                base_k_per_token_mb=base_k_mb,
                base_v_per_token_mb=base_v_mb,
            )
            _cfk = kv_quant_factor(candidate[0])
            _cfv = kv_quant_factor(candidate[1])
            cand_k_per_tok = base_k_mb * _cfk + mtp_k_mb * max(0.0, 1.0 - _cfk)
            cand_v_per_tok = base_v_mb * _cfv + mtp_v_mb * max(0.0, 1.0 - _cfv)
            candidate_per_tok = cand_k_per_tok + cand_v_per_tok
            candidate_gb = ctx * candidate_per_tok / 1024.0
            cand_gpu_gb, cand_per_gpu_gb, cand_mtp_gb = _qwen4exp_device_compute_gb(
                ctx,
                qwen4exp_ubatch,
                n_parallel,
                gpu_count=_qwen_gpu_count,
                is_hip=_qwen_is_hip,
                cache_k=candidate[0],
                cache_v=candidate[1],
                has_embedded_mtp=embedded_mtp_active,
                indexer_top_k=_eff_indexer_topk,
                indexer_top_k_default=_def_indexer_topk,
                build_number=_qwen_build,
            )
            if unified_memory:
                candidate_fits = (
                    shared_fixed_gb
                    + cand_gpu_gb
                    + qwen_host_actual_gb
                    + candidate_gb
                    <= shared_cap_gb
                )
            else:
                candidate_fits = (
                    gpu_fixed_gb
                    + cand_gpu_gb
                    + (0.0 if no_kv_offload else candidate_gb)
                    <= gpu_budget_free_vram
                    and host_fixed_gb
                    + qwen_host_actual_gb
                    + (candidate_gb if no_kv_offload else 0.0)
                    <= system.free_ram_gb
                )
            if candidate_fits:
                cache_k, cache_v = candidate
                actual_k_per_tok_mb = cand_k_per_tok
                actual_v_per_tok_mb = cand_v_per_tok
                actual_per_tok_mb = candidate_per_tok
                qwen_gpu_actual_gb = cand_gpu_gb
                qwen_per_gpu_actual_gb = cand_per_gpu_gb
                qwen_last_gpu_mtp_gb = cand_mtp_gb
                runtime_vram_overhead_gb = base_runtime_vram_gb + qwen_gpu_actual_gb

    # ---- Tight full-GPU vision-to-RAM auto-offload (KV / context recovery) ---
    # When a full-GPU VLM is VRAM-tight enough that mmproj (>= 100 MiB) forced
    # Q4_0 KV fallback or clamped Auto context by >= 8192 tokens, move mmproj
    # to spare host RAM (--no-mmproj-offload) to recover Q8_0 KV or context.
    if (
        user_ctx is None
        and full_off
        and has_gpu
        and not no_kv_offload
        and not unified_memory
        and not is_diffusion_gemma
        and not is_qwen4exp
        and vision_vram_gb >= 0.10
        and not no_mmproj_offload
        and vision_on_peer_gpu is None
        and force_cache_k is None
        and force_cache_v is None
        and not kv_compatibility_reason
        and not turbo_kv
        and free_ram_after >= vision_vram_gb + 2.0
        and (
            cache_k == KV_CAPACITY_FALLBACK_TYPE
            or (model_ctx_limit > 0 and ctx < model_ctx_limit)
        )
    ):
        _vis_freed_raw_kv = raw_kv_budget_gb + vision_vram_gb
        _vis_freed_kv = (
            _usable_kv_budget_after_headroom(
                _vis_freed_raw_kv,
                _reserve_target_ctx,
                n_parallel,
                rope_scaling_active,
            )
            if _apply_kv_headroom
            else _vis_freed_raw_kv
        )
        _vk_cand_k, _vk_cand_v = _pick_kv_quant(
            profile.recommended_kv_quant,
            target_ctx,
            base_kv_mb,
            _vis_freed_kv,
            model_ctx_limit,
            turbo=False,
            asymmetric=auto_asymmetric_kv,
            base_k_per_token_mb=base_k_mb,
            base_v_per_token_mb=base_v_mb,
            allow_q2_fallback=allow_q2_auto,
            q2_label=q2_token,
        )
        _vfk = kv_quant_factor(_vk_cand_k)
        _vfv = kv_quant_factor(_vk_cand_v)
        _vk_act_k = base_k_mb * _vfk + mtp_k_mb * max(0.0, 1.0 - _vfk)
        _vk_act_v = base_v_mb * _vfv + mtp_v_mb * max(0.0, 1.0 - _vfv)
        _vk_act_tot = _vk_act_k + _vk_act_v
        _vk_eff_tot = _vk_act_tot + draft_per_tok_mb
        _vk_max_fit = (
            _solve_max_fit_ctx_with_headroom(
                _vis_freed_raw_kv,
                _vk_eff_tot,
                n_parallel,
                rope_scaling_active,
                apply_headroom=_apply_kv_headroom,
            )
            if _vk_eff_tot > 0
            else max_fit_ctx
        )
        _vk_new_ctx = (
            min(_vk_max_fit, model_ctx_limit)
            if model_ctx_limit > 0
            else min(_vk_max_fit, profile_max_total * 3)
        )
        _vk_new_ctx = max(_ctx_floor, (_vk_new_ctx // 1024) * 1024)
        if _align_step > 0:
            _vk_new_ctx = max(_ctx_floor, (_vk_new_ctx // _align_step) * _align_step)
        _upgraded_kv = (
            cache_k == KV_CAPACITY_FALLBACK_TYPE
            and _vk_cand_k != KV_CAPACITY_FALLBACK_TYPE
            and _vk_new_ctx >= ctx
        )
        _gained_ctx = _vk_new_ctx >= ctx + 8192
        if _upgraded_kv or _gained_ctx:
            _prev_ctx = ctx
            _prev_k = cache_k
            no_mmproj_offload = True
            vision_ram_gb = vision_vram_gb
            vision_vram_gb = 0.0
            _primary_vision_vram_gb = 0.0
            free_vram_after += vision_ram_gb
            free_ram_after = max(0.0, free_ram_after - vision_ram_gb)
            raw_kv_budget_gb = _vis_freed_raw_kv
            kv_budget_gb = _vis_freed_kv
            cache_k, cache_v = _vk_cand_k, _vk_cand_v
            kv_quant_strategy = "asymmetric" if cache_k != cache_v else "symmetric"
            actual_k_per_tok_mb = _vk_act_k
            actual_v_per_tok_mb = _vk_act_v
            actual_per_tok_mb = _vk_act_tot
            max_fit_ctx = _vk_max_fit
            ctx = _vk_new_ctx
            _gain_detail = (
                f"upgrade KV {_prev_k} -> {cache_k}"
                if _upgraded_kv and not _gained_ctx
                else (
                    f"upgrade KV {_prev_k} -> {cache_k} and expand context {_prev_ctx:,} -> {ctx:,}"
                    if _upgraded_kv
                    else f"expand context {_prev_ctx:,} -> {ctx:,}"
                )
            )
            runtime_cap_notes.append(
                f"Auto-offloaded vision projector ({vision_ram_gb:.2f} GiB) "
                f"to host RAM (--no-mmproj-offload) to {_gain_detail}."
            )

    embedded_mtp_kv_gb = (
        ctx * (mtp_k_mb + mtp_v_mb) / 1024.0
        if (embedded_mtp_active and not no_kv_offload)
        else 0.0
    )

    # Total KV across the configured -c pool: llama.cpp's -c IS the total
    # pool size shared across all n_parallel slots (divided per slot when
    # non-unified, or unified with --kv-unified).
    estimated_kv_gb = (ctx * actual_per_tok_mb) / 1024
    draft_kv_vram_gb = (ctx * draft_per_tok_mb) / 1024.0

    # ---- (3b) VRAM Overcommit Warning
    warning: Optional[str] = None
    if pin_clamped_to_budget is not None:
        # The user pinned a context larger than the reserved budget can
        # hold; we clamped it to the safe maximum. Tell them explicitly so
        # a "why isn't my 1 M pin honoured?" question answers itself.
        warning = (
            f"Requested context {pin_clamped_to_budget:,} exceeds the "
            f"safe KV/compute-memory budget; clamped to {ctx:,} to avoid "
            "VRAM/RAM OOM."
        )
    if kv_quant_strategy == "compatibility-f16":
        detail = f"F16 KV compatibility fallback: {kv_compatibility_reason}."
        warning = f"{warning} {detail}" if warning else detail
    elif (
        is_q2_kv_type(cache_v)
        and force_cache_k is None
        and force_cache_v is None
        and not turbo_kv
    ):
        if is_q2_kv_type(cache_k):
            kv_quant_strategy = "capacity-q2"
            detail = (
                f"Q4 KV cannot hold the target in the available memory; using "
                f"experimental {cache_k}/{cache_v} KV cache (PR #33243, {q2_cap['backend']})."
            )
        else:
            kv_quant_strategy = "capacity-q2-asymmetric"
            detail = (
                f"Q4 KV cannot hold the target in the available memory; using "
                f"asymmetric {cache_k}/{cache_v} KV cache (PR #33243, {q2_cap['backend']})."
            )
        warning = f"{warning} {detail}" if warning else detail
    elif (
        cache_k == cache_v == KV_CAPACITY_FALLBACK_TYPE
        and force_cache_k is None
        and force_cache_v is None
        and not turbo_kv
    ):
        kv_quant_strategy = "capacity-q4"
        detail = (
            "Q8 KV cannot hold the target in the available memory; using Q4. "
            "For long-context/tool-calling quality, reduce context or pin Q8."
        )
        warning = f"{warning} {detail}" if warning else detail
    if unified_memory:
        shared_total = (
            model_vram
            + moe_cache_vram_gb
            + model_ram
            + moe_cache_host_ram_gb
            + mapped_model_resident_gb
            + estimated_kv_gb
            + draft_kv_vram_gb
            + recurrent_state_total_gb
            + vision_vram_gb
            + vision_ram_gb
            + draft_vram_gb
            + runtime_vram_overhead_gb
            + runtime_ram_overhead_gb
            + prompt_cache_ram_gb
            + moe_batch_vram_reserve_gb
            + max(effective_vram_safety, ram_safety_gb)
        )
        shared_free = min(free_vram, max(0.0, system.free_ram_gb))
        if shared_total > shared_free * 0.98:
            tight = (
                f"Unified-memory budget tight: resident model "
                f"{model_vram + model_ram + mapped_model_resident_gb:.1f} "
                f"GB + KV {estimated_kv_gb + draft_kv_vram_gb:.1f} GB + overhead/reserves "
                f"{shared_total - model_vram - model_ram - mapped_model_resident_gb - estimated_kv_gb - draft_kv_vram_gb:.1f} "
                f"GB ≈ {shared_total:.1f} GB of {shared_free:.1f} GB available."
            )
            warning = f"{warning} {tight}" if warning else tight
    elif n_cpu_moe is not None or full_off or moe_cache_vram_gb > 0:
        # When --no-kv-offload is active the KV cache lives in system RAM,
        # so it must NOT count toward the dedicated-VRAM overcommit check.
        vram_kv_component = 0.0 if no_kv_offload else estimated_kv_gb
        gpu_total = (
            model_vram
            + moe_cache_vram_gb
            + vram_kv_component
            + draft_kv_vram_gb
            + runtime_vram_overhead_gb
            + moe_batch_vram_reserve_gb
            + recurrent_state_vram_gb
            + effective_vram_safety
        )
        if gpu_total > gpu_budget_free_vram * 0.98:
            tight = (
                f"VRAM budget tight: model {model_vram:.1f} GB + KV "
                f"{vram_kv_component + draft_kv_vram_gb:.1f} GB + runtime/cache/batch "
                f"{runtime_vram_overhead_gb + moe_cache_vram_gb + moe_batch_vram_reserve_gb:.1f} "
                f"GB + recurrent state {recurrent_state_vram_gb:.1f} GB + "
                f"safety {effective_vram_safety:.1f} GB ≈ "
                f"{gpu_total:.1f} GB of {gpu_budget_free_vram:.1f} GB free."
            )
            warning = f"{warning} {tight}" if warning else tight

    if not unified_memory:
        host_total = (
            model_ram
            + moe_cache_host_ram_gb
            + mapped_model_resident_gb
            + vision_ram_gb
            + prompt_cache_ram_gb
            + runtime_ram_overhead_gb
            + recurrent_state_ram_gb
            + (estimated_kv_gb if no_kv_offload else 0.0)
            + ram_safety_gb
        )
        _dio_streaming_active = bool(
            moe_cache_plan.device_mib > 0
            and moe_cache_plan.host_mib == 0
            and model_ram > max(0.0, system.free_ram_gb) * 1.2
            and runtime_caps is not None
            and runtime_caps.build_number is not None
            and runtime_caps.build_number >= 13022
        )
        if host_total > system.free_ram_gb * 0.98:
            if _dio_streaming_active:
                tight = (
                    f"Direct-I/O MoE streaming: host experts ({model_ram:.1f} GB) exceed "
                    f"{system.free_ram_gb:.1f} GB free RAM and stream on demand from storage "
                    f"via 8-thread unbuffered Direct I/O (~64 MiB pinned host ring/GPU) into "
                    f"the {moe_cache_plan.device_mib} MiB GPU MoE cache."
                )
            else:
                tight = (
                    f"RAM budget tight: CPU weights {model_ram:.1f} GB + lazy-map "
                    f"resident budget {mapped_model_resident_gb:.1f} GB + runtime/cache/state "
                    f"{host_total - model_ram - mapped_model_resident_gb - ram_safety_gb:.1f} "
                    f"GB + safety {ram_safety_gb:.1f} GB ≈ {host_total:.1f} GB "
                    f"of {system.free_ram_gb:.1f} GB free."
                )
            warning = f"{warning} {tight}" if warning else tight

        full_lazy_pressure_gb = (
            host_total - mapped_model_resident_gb + mapped_model_ram_gb
        )
        if (
            mapped_model_ram_gb > mapped_model_resident_gb + 0.05
            and full_lazy_pressure_gb > system.free_ram_gb * 0.98
        ):
            paging = (
                f"Lazy tensor map is {mapped_model_ram_gb:.1f} GB file-backed "
                f"({mapped_model_resident_gb:.1f} GB active-row budget); Windows/OS "
                "may reclaim or page cold rows under current RAM pressure."
            )
            warning = f"{warning} {paging}" if warning else paging

    # ---- (4) Threads — weniger Threads für bessere Performance
    # start_llama.py verwendet: cpu_count // 2 (max 8 bei <16 cores)
    physical = system.cpu_cores_physical
    logical = system.cpu_cores_logical
    optimal_threads = (logical // 2) if logical > 8 else logical

    if full_off:
        threads = min(optimal_threads, 16)
        batch_threads = min(physical, 16)
    elif n_cpu_moe is not None and n_cpu_moe > 0:
        threads = min(optimal_threads, 24)
        batch_threads = min(logical, 32)
    elif ngl > 0:
        threads = min(optimal_threads, 20)
        batch_threads = min(logical, 32)
    else:
        threads = min(optimal_threads, 32)
        batch_threads = min(logical, 64)

    # ---- (4b) Batch / ubatch sizing
    # Three regimes, picked in order:
    #
    #   1. MoE with CPU-resident experts (`--n-cpu-moe` > 0): use the
    #      perf_target's moe_hybrid_batch/ubatch. Larger batches let
    #      llama.cpp's op-offload prompt processing copy CPU-resident
    #      expert tensors to the GPU as a single batched operation,
    #      which is much faster than per-token round-trips. Reference:
    #      HuggingFace MoE-offload guide (Doctor-Shotgun, Feb 2026) and
    #      the gfx1151 ROCm/Vulkan benchmark in llama.cpp issue #21284,
    #      both showing near-linear PP scaling up to -ub 2048/4096.
    #
    #   2. Full GPU offload of a large dense model (>30 GB) OR long
    #      context (>32k): 1024/1024 — keeps the compute buffer modest
    #      so the model itself doesn't get squeezed.
    #
    #   3. Everything else (small-to-mid dense, short ctx): 2048/512 —
    #      the historical default that's optimal for pure GPU inference.
    if single_batch_prompt_tokens(model) > 0:
        # Non-causal encoders and joint decision heads read their outputs from
        # one physical batch: llama-server rejects a prompt longer than
        # --ubatch-size instead of splitting it.
        batch = ubatch = max(512, min(ctx, single_batch_prompt_tokens(model)))
    elif is_qwen4exp:
        # QSA's ctx×ubatch graph scales with context × ubatch. On b12977+
        # qwen4exp_ubatch was promoted up to 256/512 when headroom permitted;
        # pair ubatch >= 256 with batch=2048 for maximum prompt throughput.
        batch = 2048 if qwen4exp_ubatch >= 256 else 1024
        ubatch = qwen4exp_ubatch
    elif n_cpu_moe is not None and n_cpu_moe > 0:
        batch = perf_target.moe_hybrid_batch
        ubatch = perf_target.moe_hybrid_ubatch
        # When integrated MTP is active on a MoE model, the speculative hook
        # fires at every ubatch boundary during generation. With moe_hybrid_ubatch
        # at 2048 or 4096 the D2H transfer overhead per token grows and write speed
        # regresses below baseline. Cap ubatch at 512 for MTP MoE models so the
        # generation phase has the same granularity the community uses (b 2048 ub 512).
        # Prompt processing (PP) is unaffected because PP fills full batches anyway.
        if model.has_embedded_mtp and ubatch > 512:
            ubatch = 512
        elif auto_dio_moe_streaming:
            _dio_ub_backend = detect_execution_backend(system, ngl)
            _dio_can_borrow = _dio_ub_backend in ("cuda", "hip")
            _dio_ub_ceiling = _dio_hip_ub_cap if _dio_can_borrow else _dio_vk_ub_cap
            if ubatch > _dio_ub_ceiling:
                ubatch = _dio_ub_ceiling
            # Keep ctx * ubatch bounded so huge contexts (262k..1M) do not
            # blow up multi-GPU attention/indexer compute buffers beside the
            # GPU MoE cache (live-verified on b13435/b13710 heavyweights).
            _dio_max_ctx_ub = 131072 * _dio_ub_ceiling
            while ubatch > 512 and ctx * ubatch > _dio_max_ctx_ub:
                ubatch //= 2
            batch = max(
                ubatch,
                min(
                    batch,
                    4096 if _dio_can_borrow else min(2048, _dio_ub_ceiling * 2),
                ),
            )
    elif placement_model_size_gb > 30 or ctx > 32768 or placement_model_size_gb > 10:
        batch, ubatch = 1024, 1024
    else:
        batch, ubatch = 2048, 512

    # Causal decision types that read per-token embeddings (common.cpp:1798)
    # require n_batch <= n_ubatch; otherwise llama-server emits a warning and
    # shrinks n_batch down to n_ubatch (e.g. Kev-4B 2048/512 -> 512/512).
    if decision_model_type(model) in {"kev", "minicpm-ocr-jev"} and batch > ubatch:
        ubatch = batch

    # Non-causal projectors (Gemma 4) decode an image in ONE physical batch.
    # b11327+ (PR #29773) silently caps the projector's image budget to
    # --ubatch-size, older builds reject the image; keep the full budget.
    vision_ubatch = noncausal_vision_token_budget(model.mmproj)
    if vision_ubatch > ubatch and not is_qwen4exp:
        ubatch = vision_ubatch
        batch = max(batch, ubatch)

    # ---- (4c) mlock + no_mmap (Windows Admin Check)
    ram_resident_gb = model_ram

    is_windows = platform.system() == "Windows"
    is_admin = False
    if is_windows:
        if ctypes:
            try:
                is_admin = ctypes.windll.shell32.IsUserAnAdmin() != 0
            except Exception:
                is_admin = False
    else:
        # Auf Linux/Mac prüfen wir auf Root
        try:
            # Benutze getattr, damit Pylance nicht direkt nach dem Attribut sucht
            getuid = getattr(os, "getuid", None)
            is_admin = getuid() == 0 if getuid else True
        except Exception:
            is_admin = True

    # Option A: VRAM-basierte Bedingung für full-off Modelle
    # Wenn das Modell vollständig auf der GPU ist (full_off=True), kann mlock/no-mmap
    # trotzdem sinnvoll sein, um VRAM-Paging zu verhindern.
    vram_resident_gb = model_vram
    has_enough_vram = system.total_vram_gb > 8

    if force_mlock:
        # Forced locking also applies on CPU-only hosts, subject to their
        # physical RAM budget and the platform privilege/memlock checks below.
        cpu_lock_fits = (
            not has_gpu
            and model_ram > 0
            and model_ram
            + estimated_kv_gb
            + mapped_model_resident_gb
            + recurrent_state_total_gb
            + runtime_ram_overhead_gb
            + vision_ram_gb
            + prompt_cache_ram_gb
            + ram_safety_gb
            < system.free_ram_gb
        )
        mlock = (has_enough_vram or vram_resident_gb > 0 or cpu_lock_fits) and (
            is_windows and is_admin or not is_windows
        )
    else:
        # Automatische Logik: zwei Fälle
        if full_off:
            # Full GPU offload: prüfe VRAM statt RAM
            mlock = (
                has_enough_vram
                and vram_resident_gb > 0
                and vram_resident_gb < (system.free_vram_gb - 2)
                and (not is_windows or is_admin)
            )
        else:
            # Partial/CPU offload: prüfe RAM
            mlock = (
                system.total_ram_gb > 32
                and ram_resident_gb > 0
                and ram_resident_gb < (system.free_ram_gb - 8)
                and (not is_windows or is_admin)
            )
    # Keep automatic locking off for giant mappings. Current llama.cpp maps
    # lazy tensors independently of ordinary --load-mode and skips locking
    # them; none/dio/mlock do NOT themselves disable lazy PLE loading.
    # Avoid platform/older-runtime locking surprises unless explicitly forced.
    if mlock and read_lazy_table_gb > 0 and not force_mlock:
        mlock = False

    # GPU-Gate: llama.cpp b9895 bricht mit --mlock IMMER ab, sobald das
    # Vulkan-Backend geladen ist — unabhängig von RLIMIT_MEMLOCK und auch
    # mit -ngl 0 (auf RDNA4 reproduziert). Ursache: CPU-Gewichte landen im
    # "host"-(pinned)-Buffer des GPU-Backends; ggml_vk_host_malloc kann
    # nullptr OHNE Exception liefern (der CPU-Fallback greift nur bei
    # vk::SystemError), llama-model.cpp ruft dann mlock.init(NULL) und
    # llama_mlock::grow_to stirbt an GGML_ASSERT(addr) (llama-mmap.cpp:744).
    # Bis das upstream gefixt ist: mit GPUs im System kein automatisches
    # mlock. --force-mlock übergeht das bewusst (z. B. für gefixte Builds).
    # Dieselbe Regel greift als finales Sicherheitsnetz in veto_unsafe_mlock(),
    # falls GUI-Overrides mlock nach compute_config wieder einschalten.
    if mlock and _mlock_unsafe_with_gpu(system, force_mlock):
        mlock = False
    # POSIX-Gate: mlock ist durch RLIMIT_MEMLOCK gedeckelt (Desktop-Linux
    # default: 8 MiB). Ein nicht-root Prozess kann damit kein Modell pinnen;
    # mlock daher nur aktivieren, wenn das Limit das komplette Modell
    # abdeckt (root/CAP_IPC_LOCK umgeht das Limit → is_admin reicht).
    if mlock and not is_windows and not is_admin:
        memlock_limit_gb = _memlock_limit_gb()
        model_total_gb = ram_resident_gb + vram_resident_gb
        if memlock_limit_gb is not None and memlock_limit_gb < model_total_gb + 0.25:
            mlock = False
    no_mmap = mlock
    planned_load_mode = "auto"
    if moe_cache_plan.host_mib > 0 and not force_mlock:
        # Upstream PR #33248 recommends --load-mode none with --moe-cache-host-mib
        # so the OS mmap page cache does not duplicate the managed host cache in RAM.
        mlock = False
        no_mmap = True
        planned_load_mode = "none"
        if ubatch > MOE_CACHE_MAX_UBATCH_TOKENS:
            runtime_cap_notes.append(
                f"PR #33248 MoE cache accelerates decode (ubatch ≤ {MOE_CACHE_MAX_UBATCH_TOKENS}); "
                f"prefill batches above {MOE_CACHE_MAX_UBATCH_TOKENS} fall back to OS mmap."
            )
    elif (
        moe_cache_plan.device_mib > 0
        and planned_load_mode in ("auto", "mmap")
        and model_ram > max(0.0, system.free_ram_gb) * 1.2
        and runtime_caps is not None
        and runtime_caps.build_number is not None
        and runtime_caps.build_number >= 13022
    ):
        # llama.cpp b13022+ (PR #33698) switches mmap'd MoE cache uploads to
        # 8-thread pipelined Direct I/O (64 MiB pinned host ring buffer per GPU)
        # whenever mmap'd host experts exceed 1.2x available RAM.
        runtime_cap_notes.append(
            "b13022+ (PR #33698) pipelined Direct I/O active for mmap'd MoE cache "
            "uploads (~64 MiB pinned host ring/GPU; override via LLAMA_MOE_CACHE_DIRECT_IO=0|1)."
        )
    if (
        moe_cache_plan.device_mib > 0
        and planned_load_mode == "auto"
        and not no_mmap
        and str(getattr(system, "os_name", "") or "").strip().lower().startswith("win")
        and detect_execution_backend(system, ngl) == "cuda"
        and runtime_caps is not None
        and runtime_caps.build_number is not None
        and runtime_caps.build_number >= 13042
    ):
        # llama.cpp b13042+ (PR #33612) enables GGML_CUDA_REGISTER_HOST by default
        # on Windows CUDA (not HIP/MUSA/Linux) and page-locks mmap'd host experts
        # in place under -lm auto, up to half of total RAM minus 4 GiB.
        pin_cap_gb = max(0.0, system.total_ram_gb / 2.0 - 4.0)
        runtime_cap_notes.append(
            f"b13042+ (PR #33612) pins mmap'd host experts in place on Windows CUDA "
            f"with -lm auto (up to ~{pin_cap_gb:.1f} GiB; disable with -lm mmap, "
            "--no-host, or GGML_CUDA_REGISTER_HOST=0)."
        )

    # ---- Resident PLE / n-gram table promotion (b12977+, non-HIP) --------
    # When a giant read-lazy table (e.g. qwen4exp per_layer_token_embd: 20.3 GiB
    # on Qwen4-35B-A3B, 26.8 GiB on Qwen3.8-Flash-Next) fits comfortably inside
    # free DDR5 RAM alongside CPU weights, cache, runtime and safety cushion,
    # load it resident in normal CPU RAM (--lazy-mode off --load-mode none
    # -ot per_layer_token_embd=CPU). Live-verified on b13044 Vulkan: eliminates
    # random NVMe page faults, cuts load time by ~31% on IQ3_XXS, boosts decode
    # +6–12%, and reduces process RSS by 3.4–9.1 GiB (no double mmap cache).
    # Excluded on Windows ROCm/HIP where --load-mode none --lazy-mode off triggers
    # WDDM hipMemcpyAsync / ROCm_Host pinned-allocation failures on dual GPUs.
    ple_resident_in_ram = False
    ple_auto_lazy_for_ctx = False
    _exec_backend = detect_execution_backend(system, ngl)
    _paired_ple_shard = getattr(model, "ple_shard", None)
    if _paired_ple_shard is not None:
        runtime_cap_notes.append(
            f"External PLE/n-gram shard paired via --ple: {_paired_ple_shard.name} "
            f"({read_lazy_table_gb:.1f} GiB)."
        )
    if (
        _qwen_calibrated
        and read_lazy_table_gb > 0
        and not unified_memory
        and planned_load_mode in ("auto", "none")
        and not mlock
        and _exec_backend != "hip"
    ):
        _ple_host_total = (
            model_ram
            + read_lazy_table_gb
            + moe_cache_host_ram_gb
            + vision_ram_gb
            + prompt_cache_ram_gb
            + runtime_ram_overhead_gb
            + recurrent_state_ram_gb
            + (estimated_kv_gb if no_kv_offload else 0.0)
            + ram_safety_gb
        )
        _ple_gpu_total = (
            model_vram
            + moe_cache_vram_gb
            + _primary_vision_vram_gb
            + draft_vram_gb
            + lora_vram_gb
            + runtime_vram_overhead_gb
            + moe_batch_vram_reserve_gb
            + recurrent_state_vram_gb
            + (0.0 if no_kv_offload else estimated_kv_gb)
        )
        _ple_vram_tight_for_user_ctx = bool(
            user_ctx is not None
            and (
                (n_cpu_moe is not None and n_cpu_moe > 0)
                or (has_gpu and not full_off)
                or no_kv_offload
                or pin_clamped_to_budget is not None
                or (
                    has_gpu
                    and gpu_budget_free_vram > 0
                    and _ple_gpu_total >= gpu_budget_free_vram - 1.5
                )
            )
        )
        _ple_cushion_gb = (
            _PLE_RESIDENT_TIGHT_VRAM_RAM_CUSHION_GB
            if _ple_vram_tight_for_user_ctx
            else _PLE_RESIDENT_RAM_CUSHION_GB
        )
        if _ple_host_total <= system.free_ram_gb - _ple_cushion_gb:
            ple_resident_in_ram = True
            planned_load_mode = "none"
            no_mmap = True
            model_ram += read_lazy_table_gb
            mapped_model_ram_gb = 0.0
            mapped_model_resident_gb = 0.0
            runtime_cap_notes.append(
                f"PLE n-gram table ({read_lazy_table_gb:.1f} GiB) kept resident "
                "in host RAM (--lazy-mode off --load-mode none -ot "
                "per_layer_token_embd=CPU) to avoid NVMe page faults."
            )
        elif user_ctx is not None:
            # Check if the PLE table would have fit resident at baseline RAM
            # without the extra memory pressure from raising context.
            _ple_base_without_ctx_spill = (
                read_lazy_table_gb
                + vision_ram_gb
                + prompt_cache_ram_gb
                + _QWEN4EXP_B12977_FIXED_HOST_RUNTIME_GB
                + ram_safety_gb
            )
            if (
                _ple_vram_tight_for_user_ctx
                or _ple_base_without_ctx_spill
                <= system.free_ram_gb - _PLE_RESIDENT_RAM_CUSHION_GB
            ):
                ple_auto_lazy_for_ctx = True
                runtime_cap_notes.append(
                    f"Context set to {ctx:,} tokens with tight RAM/VRAM — PLE/n-gram "
                    f"table ({read_lazy_table_gb:.1f} GiB) switched automatically to "
                    "lazy-load (--lazy-mode on)."
                )

    # ---- (4d) Multi-GPU placement & device visibility.
    #
    # Runs for BOTH dense and MoE configs.  The previous version skipped
    # MoE entirely (`n_cpu_moe is None` gate), which left llama.cpp to
    # default to Vulkan0 — the 16 GB gaming GPU — and crash with
    # ErrorOutOfDeviceMemory while building the (MTP) draft context, even
    # though the 32 GB R9700 sat idle at Vulkan1.
    #
    # Fill strategy (matches the requested target: ~30/32 GB on the R9700,
    # ~13/16 GB on the RX 9070 XT, *then* system RAM):
    #
    #   1. Compute a per-card usable cap = total_vram − headroom, where the
    #      headroom keeps a card breathing for the OS/compositor/OBS.  The
    #      primary keeps ~2 GB, secondary cards keep ~3 GB (OBS encode).
    #   2. If the whole GPU footprint (weights + KV + vision + draft) fits in
    #      the PRIMARY's cap → pin everything to the primary and hide the
    #      secondary GPU completely, so it stays free for gaming/OBS.
    #   3. Otherwise → SEQUENTIALLY fill the primary up to its cap, then spill
    #      the remainder onto the secondary (and so on).  Only once every GPU
    #      cap is exhausted does llama.cpp fall back to RAM (dense: reduced
    #      ngl handled upstream; MoE: --n-cpu-moe).
    #
    # Device visibility / indices come from gpu.hip_index, resolved in
    # hardware.py by PCI-device-id (vulkaninfo --summary) → --list-devices →
    # vulkaninfo name match.  We NEVER use the Windows registry/detection
    # position as a device index (it is the opposite order on this system).
    # The exact runtime backend selects the visibility mechanism: CUDA,
    # HIP, Vulkan, or SYCL/oneAPI. Legacy unprobeable homogeneous systems
    # receive conservative vendor-appropriate selectors.
    tensor_split: Optional[str] = None
    main_gpu: Optional[int] = None
    device_order: Optional[str] = None
    mmproj_device: Optional[str] = None
    draft_device: Optional[str] = None
    env_overrides: Dict[str, str] = {}
    _device_order_keeps_original_names = False

    if has_gpu and len(system.gpus) > 1 and primary_gpu is not None:
        primary_pos = system.gpus.index(primary_gpu)
        hip_known = all(g.hip_index is not None for g in system.gpus)
        # An MoE that fits entirely on the GPUs returns n_cpu_moe=None +
        # full_off=True, so "n_cpu_moe is not None" would mis-classify it as
        # dense and route it through the priority-weighted spread — leaving
        # the secondary card half-empty. Use the architectural is_moe flag
        # (combined with has_gpu) so EVERY MoE that spreads uses the
        # capacity-fill strategy, whether or not any experts spilled to CPU.
        is_moe_cfg = is_moe and has_gpu and ngl > 0 and not disable_moe_placement

        primary_cap = _gpu_usable_cap_gb(primary_gpu, True)

        # Full GPU footprint we need to place. --no-kv-offload keeps the KV
        # cache in RAM; every other full-offload/MoE path places it on GPUs.
        # A visibility pin hides every peer device, so approving this footprint
        # from aggregate VRAM would otherwise create a deterministic OOM.
        gpu_kv_footprint_gb = 0.0 if no_kv_offload or ngl <= 0 else estimated_kv_gb
        if not full_off and not is_moe_cfg and 0 < ngl < n_layers:
            # Dense partial offload keeps CPU-layer KV in RAM, not on the
            # primary. Counting it as VRAM can re-open an exhausted peer.
            gpu_kv_footprint_gb *= ngl / n_layers
        fixed_primary_footprint_gb = (
            model_vram
            + moe_cache_vram_gb
            + _primary_vision_vram_gb
            + draft_vram_gb
            + draft_kv_vram_gb
            + runtime_vram_overhead_gb
            + moe_batch_vram_reserve_gb
            + recurrent_state_vram_gb
        )
        model_footprint_gb = fixed_primary_footprint_gb + gpu_kv_footprint_gb

        # Pin only when the selected cache PLUS the same long-context scratch
        # reserve used during sizing fits the primary. Testing the raw footprint
        # alone can repin a config that borrowed aggregate VRAM, discarding the
        # reserve and recreating a single-card Vulkan OOM. An explicit Q4 pin
        # may fit one card even when preferred Q8 needed both.
        _pin_primary_cap = (
            max(primary_cap, gpu_budget_free_vram)
            if (planned_single_gpu and vision_on_peer_gpu is not None)
            else primary_cap
        )
        _pin_primary_safety = (
            perf_target.moe_vram_safety_gb
            if (
                planned_single_gpu
                and vision_on_peer_gpu is not None
                and str(perf_target.name or "").strip().lower() == "throughput"
            )
            else effective_vram_safety
        )
        primary_raw_kv_budget = max(
            0.0,
            _pin_primary_cap - _pin_primary_safety - fixed_primary_footprint_gb,
        )
        primary_usable_kv_budget = (
            primary_raw_kv_budget
            if (
                planned_single_gpu
                and vision_on_peer_gpu is not None
                and str(perf_target.name or "").strip().lower() == "throughput"
            )
            else _usable_kv_budget_after_headroom(
                primary_raw_kv_budget,
                ctx,
                n_parallel,
                rope_scaling_active,
            )
        )
        fixed_footprint_fits_primary = (
            fixed_primary_footprint_gb + _pin_primary_safety <= _pin_primary_cap
        )
        selected_cache_fits_primary = (
            fixed_footprint_fits_primary
            and gpu_kv_footprint_gb <= primary_usable_kv_budget * 0.98
        )

        # A user-supplied force_gpu ALWAYS pins exclusively: the user has
        # explicitly chosen the card this server boots on, so we hide every
        # other GPU and never spread — even if the model is overcommitted.
        pin_to_primary = (
            forced_gpu is not None
            or not has_multiple_gpus  # placement already excluded exhausted peers
            or (selected_cache_fits_primary and not auto_dio_moe_streaming)
        )

        if pin_to_primary:
            if vision_on_peer_gpu is not None and forced_gpu is None:
                # Keep all model layers on primary_gpu via one-hot tensor_split,
                # leaving peer GPUs visible so --mmproj-device can run the vision
                # projector on the idle secondary card (zero PCIe hops on decode).
                if hip_known:
                    idx_order = sorted(
                        range(len(system.gpus)),
                        key=lambda i: int(system.gpus[i].hip_index),  # type: ignore[arg-type]
                    )
                    parts = ["0.000"] * len(system.gpus)
                    parts[idx_order.index(primary_pos)] = "1.000"
                    tensor_split = ",".join(parts)
                    main_gpu = int(primary_gpu.hip_index)  # type: ignore[arg-type]
                else:
                    parts = ["0.000"] * len(system.gpus)
                    parts[primary_pos] = "1.000"
                    tensor_split = ",".join(parts)
                    main_gpu = primary_pos
            elif hip_known:
                primary_index = int(primary_gpu.hip_index)  # type: ignore[arg-type]
                selectors, remapped = _visibility_env_for_gpus(
                    [primary_gpu], [primary_index]
                )
                env_overrides.update(selectors)
                if remapped:
                    # The selected physical device is now visible as index 0.
                    main_gpu = 0
                else:
                    # Backend has no supported visibility remap. Steer weights
                    # with a runtime-order one-hot split and keep the original
                    # backend index for --main-gpu.
                    idx_order = sorted(
                        range(len(system.gpus)),
                        key=lambda i: int(system.gpus[i].hip_index),  # type: ignore[arg-type]
                    )
                    parts = ["0.000"] * len(system.gpus)
                    parts[idx_order.index(primary_pos)] = "1.000"
                    tensor_split = ",".join(parts)
                    main_gpu = primary_index
            else:
                # Index unknown — position-based steering cannot hide peers.
                parts = ["0.000"] * len(system.gpus)
                parts[primary_pos] = "1.000"
                tensor_split = ",".join(parts)
                main_gpu = primary_pos
        else:
            # Spreading across multiple GPUs already accounts for vision_vram_gb
            # on primary_gpu, so clear any single-GPU peer-vision routing.
            vision_on_peer_gpu = None
            # ---- Spread across GPUs -------------------------------------
            # Two distinct strategies, because dense and MoE want opposite
            # things from the second GPU:
            #
            #   • DENSE → priority-weighted. Keep the gaming GPU (low
            #     priority) as free as possible for OBS/desktop; push the
            #     bulk of the weights onto the high-priority AI card. A
            #     half-empty secondary is FINE here — the model runs fully
            #     on GPU either way, and the user wants the headroom.
            #
            #   • MoE → capacity-fill. Every expert layer that sits in VRAM
            #     instead of spilling to CPU (--n-cpu-moe) is a large speed
            #     win, so when an MoE has to use both cards we want them BOTH
            #     as full as possible. Priority-weighting here was Basti's
            #     reported bug #1: it left several GB unused on the
            #     secondary, forcing extra layers onto the CPU and slowing
            #     the MoE down. We distribute proportionally to each card's
            #     USABLE CAPACITY (not its priority) — and, crucially, we
            #     emit the split as LAYER COUNTS computed from per-layer
            #     GPU byte weights (report #2): with --n-cpu-moe the front
            #     layers are expert-stripped and ~10× lighter in VRAM, so a
            #     byte-FRACTION split (which llama.cpp maps onto layer
            #     counts) stranded the Vulkan-device-0 card at ~8/16 GB.
            ordered = sorted(
                system.gpus,
                key=_gpu_score,
                reverse=True,  # primary (highest score) first
            )
            if _qwen_full_gpu_vram_cap > 0.0:
                _fg_margin = 1.1 / max(1, len(ordered))
                caps = [
                    max(
                        _gpu_usable_cap_gb(g, g is primary_gpu),
                        max(0.0, g.free_vram_mb / 1024.0 - _fg_margin),
                    )
                    for g in ordered
                ]
            else:
                caps = [_gpu_usable_cap_gb(g, g is primary_gpu) for g in ordered]

            # Vision, external draft, and runner/batch workspaces live wholly
            # on main_gpu; tensor-split distributes only layer-owned weights,
            # KV, and recurrent state. Dense placement previously folded these
            # primary-only allocations into a proportional footprint, making a
            # split look cap-safe while the real primary exceeded its cap once
            # the complete mmproj was added back.
            primary_only_gpu_gb = (
                vision_vram_gb
                + draft_vram_gb
                + draft_kv_vram_gb
                + runtime_vram_overhead_gb
                + moe_batch_vram_reserve_gb
            )
            if is_moe_cfg:
                distribution_caps = list(caps)
                distribution_footprint_gb = model_footprint_gb
            else:
                distribution_caps = [
                    max(0.0, cap - primary_only_gpu_gb) if gpu is primary_gpu else cap
                    for gpu, cap in zip(ordered, caps)
                ]
                distribution_footprint_gb = max(
                    0.0, model_footprint_gb - primary_only_gpu_gb
                )
            total_cap = sum(distribution_caps)

            # ---- MoE per-layer GPU byte weights --------------------------
            # llama.cpp splits --tensor-split by LAYER COUNT (device 0 gets
            # the first chunk of layers), while --n-cpu-moe strips the
            # expert tensors of the FIRST n_cpu_moe layers to CPU. The GPU
            # byte weight per layer is therefore non-uniform: front layers
            # carry only attention/norm tensors (+ their KV slice), back
            # layers additionally carry the full expert weight. We model
            # that here and later emit --tensor-split as LAYER COUNTS
            # computed by _split_layers_by_bytes, so the BYTES land
            # capacity-proportionally on both cards. A plain byte-fraction
            # split (the old code) handed the Vulkan-device-0 card (the
            # 9070 XT) only expert-stripped front layers — ~8/16 GB used
            # while the R9700 ran at its limit (Basti's step-3.7 report).
            #
            # KV is included per layer because MoE KV must live in VRAM on
            # Vulkan and llama.cpp allocates each layer's KV on that
            # layer's device. estimated_kv_gb / n_layers is an average —
            # hybrid SWA/full-attention archs (step35, gemma…) deviate per
            # layer, but the error is small against expert-weight deltas.
            from scanner import metadata_loop_params

            _has_loop_slots = metadata_loop_params(model.metadata or {}) is not None
            layer_gpu_bytes: List[float] = []
            if (is_moe_cfg or _has_loop_slots) and n_layers > 0:
                _swa_gb = (
                    swa_kv_cache_gb_from_metadata(
                        model.metadata or {},
                        cache_k=cache_k,
                        cache_v=cache_v,
                        n_parallel=n_parallel,
                        ubatch=ubatch,
                    )
                    if _has_loop_slots
                    else 0.0
                )
                layer_gpu_bytes = _compute_slot_layer_gpu_bytes(
                    md=model.metadata or {},
                    n_phys=n_layers,
                    placement_model_size_gb=placement_model_size_gb,
                    is_moe_cfg=is_moe_cfg,
                    n_cpu_moe=n_cpu_moe,
                    estimated_kv_gb=estimated_kv_gb,
                    no_kv_offload=no_kv_offload,
                    recurrent_state_vram_gb=recurrent_state_vram_gb,
                    embedded_mtp_kv_gb=embedded_mtp_kv_gb,
                    last_gpu_mtp_compute_gb=(
                        qwen_last_gpu_mtp_gb if is_qwen4exp else 0.0
                    ),
                    swa_kv_gb=_swa_gb,
                )

            # Sequential primary-first waterfall allocation: fill the primary
            # (largest/highest-priority, e.g. 32 GB R9700) GPU up to its safe
            # cap FIRST, then spill only the remainder onto the secondary GPU
            # (e.g. 16 GB RX 9070 XT), and only after all GPU caps are filled
            # does upstream placement spill to system RAM.
            alloc: List[float] = []
            rem_fp = max(0.0, distribution_footprint_gb)
            for cap in distribution_caps:
                take = min(cap, rem_fp)
                alloc.append(take)
                rem_fp = max(0.0, rem_fp - take)
            if rem_fp > 1e-9:
                cap_sum = sum(distribution_caps) or 1.0
                alloc = [
                    used + rem_fp * (cap / cap_sum)
                    for used, cap in zip(alloc, distribution_caps)
                ]
            # Keep a tiny non-zero floor on participating cards when spreading
            # was required so tensor_split never collapses to 0.000,1.000.
            for idx_a, cap in enumerate(distribution_caps):
                if cap > 0 and alloc[idx_a] <= 0.0:
                    alloc[idx_a] = min(cap, 0.05)

            denom = sum(alloc) if sum(alloc) > 0 else (total_cap or 1.0)

            def _waterfall_layer_caps(
                raw_caps: List[float],
                dev_ordered_ranks: List[int],
                total_lay_gb: float,
            ) -> List[float]:
                """Fill highest-priority/largest GPU first up to its cap before
                spilling remaining layer bytes to smaller secondary GPUs.
                When all GPUs are needed at full capacity (total_lay_gb >=
                sum(raw_caps)) or a dynamic MoE cache fills remaining VRAM on
                every card, keep raw_caps unchanged."""
                if (
                    moe_cache_plan.device_mib > 0
                    or total_lay_gb <= 0.0
                    or total_lay_gb >= sum(raw_caps) - 1e-6
                ):
                    return raw_caps
                by_rank = sorted(
                    range(len(raw_caps)), key=lambda d: dev_ordered_ranks[d]
                )
                out = [0.0] * len(raw_caps)
                rem = total_lay_gb
                for d in by_rank:
                    c = raw_caps[d]
                    if c <= 0.0:
                        continue
                    take = min(c, max(0.25, rem))
                    out[d] = take
                    rem = max(0.0, rem - take)
                return out

            if hip_known:
                # Order by ascending device index so the visibility env vars and
                # the tensor_split fractions line up with what llama.cpp sees.
                idx_order = sorted(
                    range(len(ordered)),
                    key=lambda i: int(ordered[i].hip_index),  # type: ignore[arg-type]
                )
                # DFlash/EAGLE-style contexts can reuse the target's output
                # tensor. In layer split that tensor lives on the LAST device,
                # not --main-gpu. Keep the primary last when an external draft
                # is present, so its budget, weights AND shared head coincide.
                # HIP/CUDA/Vulkan visibility selectors preserve list order.
                ordered_backends = {
                    str(g.runtime_backend or "").strip().lower() for g in ordered
                }
                _needs_primary_last = (
                    draft_model is not None
                    and len(ordered_backends) == 1
                    and ordered_backends <= {"vulkan", "cuda", "hip", "rocm"}
                )
                _reordered = False
                if _needs_primary_last:
                    primary_index = ordered.index(primary_gpu)
                    if idx_order[-1] != primary_index:
                        idx_order.remove(primary_index)
                        idx_order.append(primary_index)
                        _reordered = True
                visible_gpus = [ordered[i] for i in idx_order]
                visible_indices = [
                    int(ordered[i].hip_index)  # type: ignore[arg-type]
                    for i in idx_order
                ]
                # Windows ROCm/HIP 7.2 does NOT reorder devices via
                # HIP_VISIBLE_DEVICES=1,0 (verified via llama-server --list-devices).
                # Keep HIP_VISIBLE_DEVICES sorted ascending and emit explicit
                # --device ROCm1,ROCm0 so model->devices places the primary last.
                if (
                    _reordered
                    and platform.system() == "Windows"
                    and ordered_backends <= {"hip", "rocm"}
                ):
                    asc_order = sorted(
                        range(len(ordered)),
                        key=lambda i: int(ordered[i].hip_index),  # type: ignore[arg-type]
                    )
                    selectors, remapped = _visibility_env_for_gpus(
                        [ordered[i] for i in asc_order],
                        [int(ordered[i].hip_index) for i in asc_order],  # type: ignore[arg-type]
                    )
                    env_overrides.update(selectors)
                    device_order = ",".join(
                        f"{str(ordered[i].runtime_backend).strip()}{int(ordered[i].hip_index)}"  # type: ignore[arg-type]
                        for i in idx_order
                    )
                    _device_order_keeps_original_names = True
                else:
                    selectors, remapped = _visibility_env_for_gpus(
                        visible_gpus, visible_indices
                    )
                    env_overrides.update(selectors)
                if layer_gpu_bytes:
                    # MoE / looped -> byte-aware LAYER-COUNT split.
                    # Subtract per-GPU qwen4exp QSA workspace from *every* GPU
                    # (HIP quantized-KV allocates ~2.8x larger scratch on each
                    # device, not just primary_gpu); place the remaining
                    # primary-only allocations on primary_gpu.
                    _shared_per_gpu_gb = (
                        qwen_per_gpu_actual_gb if is_qwen4exp else 0.0
                    )
                    _last_gpu_mtp_gb = (
                        qwen_last_gpu_mtp_gb if is_qwen4exp else 0.0
                    )
                    _primary_runtime_gb = max(
                        0.0,
                        runtime_vram_overhead_gb
                        - _shared_per_gpu_gb * len(idx_order)
                        - _last_gpu_mtp_gb,
                    )
                    caps_vis: List[float] = []
                    for i in idx_order:
                        c = max(0.0, caps[i] - _shared_per_gpu_gb)
                        if ordered[i] is primary_gpu:
                            c = max(
                                0.0,
                                c
                                - vision_vram_gb
                                - draft_vram_gb
                                - draft_kv_vram_gb
                                - _primary_runtime_gb
                                - moe_batch_vram_reserve_gb,
                            )
                        caps_vis.append(c)
                    eff_caps_vis = _waterfall_layer_caps(
                        caps_vis, list(idx_order), sum(layer_gpu_bytes)
                    )
                    counts_vis = _split_layers_by_bytes(layer_gpu_bytes, eff_caps_vis)
                    tensor_split = ",".join(f"{c:.3f}" for c in counts_vis)
                else:
                    tensor_split = ",".join(
                        f"{alloc[i] / denom:.3f}" for i in idx_order
                    )
                primary_visible_pos = idx_order.index(ordered.index(primary_gpu))
                # Visibility selectors remap devices to 0..N-1; otherwise
                # retain the runtime's original ordinal. When --device reorders
                # Windows HIP devices, main_gpu indexes into model->devices.
                main_gpu = (
                    primary_visible_pos
                    if (remapped or _device_order_keeps_original_names)
                    else int(primary_gpu.hip_index)  # type: ignore[arg-type]
                )
            else:
                # Indices unknown — position-based split in the system.gpus
                # order (may be wrong on Windows AMD; keep the llama binary /
                # vulkaninfo reachable so hip_index resolves).
                if layer_gpu_bytes:
                    # MoE / looped -> byte-aware layer counts, positional order.
                    _shared_per_gpu_gb = (
                        qwen_per_gpu_actual_gb if is_qwen4exp else 0.0
                    )
                    _last_gpu_mtp_gb = (
                        qwen_last_gpu_mtp_gb if is_qwen4exp else 0.0
                    )
                    _primary_runtime_gb = max(
                        0.0,
                        runtime_vram_overhead_gb
                        - _shared_per_gpu_gb * len(system.gpus)
                        - _last_gpu_mtp_gb,
                    )
                    caps_pos: List[float] = []
                    for g in system.gpus:
                        c = max(
                            0.0,
                            _gpu_usable_cap_gb(g, g is primary_gpu)
                            - _shared_per_gpu_gb,
                        )
                        if g is primary_gpu:
                            c = max(
                                0.0,
                                c
                                - vision_vram_gb
                                - draft_vram_gb
                                - draft_kv_vram_gb
                                - _primary_runtime_gb
                                - moe_batch_vram_reserve_gb,
                            )
                        caps_pos.append(c)
                    _pos_ranks = [ordered.index(g) for g in system.gpus]
                    eff_caps_pos = _waterfall_layer_caps(
                        caps_pos, _pos_ranks, sum(layer_gpu_bytes)
                    )
                    counts_pos = _split_layers_by_bytes(layer_gpu_bytes, eff_caps_pos)
                    tensor_split = ",".join(f"{c:.3f}" for c in counts_pos)
                else:
                    pos_alloc = {id(g): a for g, a in zip(ordered, alloc)}
                    tensor_split = ",".join(
                        f"{pos_alloc.get(id(g), 0.0) / denom:.3f}" for g in system.gpus
                    )
                main_gpu = primary_pos

    # b10541 lets MTMD select a projector device independently. Before this,
    # a dual-GPU launch budgeted the whole mmproj on ``main_gpu`` but upstream
    # silently initialized the first visible GPU instead. Keep planning and
    # runtime placement identical whenever the exact binary supplied a
    # backend-qualified device map. Visibility selectors renumber devices, so
    # use the post-remap ``main_gpu`` ordinal rather than the original one —
    # except when ``--device`` reordered Windows HIP devices without env remap,
    # where ``ggml_backend_dev_by_name`` expects the original backend ordinal.
    if primary_gpu is not None:
        primary_device: Optional[str] = None
        backend = str(primary_gpu.runtime_backend or "").strip()
        if (
            _device_order_keeps_original_names
            and primary_gpu.hip_index is not None
            and re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", backend)
        ):
            primary_device = f"{backend}{int(primary_gpu.hip_index)}"
        elif main_gpu is not None and re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", backend):
            primary_device = f"{backend}{main_gpu}"
        elif not any(
            k in env_overrides
            for k in (
                "CUDA_VISIBLE_DEVICES",
                "HIP_VISIBLE_DEVICES",
                "GGML_VK_VISIBLE_DEVICES",
                "ONEAPI_DEVICE_SELECTOR",
            )
        ):
            runtime_device = str(primary_gpu.runtime_device or "").strip()
            if re.fullmatch(r"[A-Za-z][A-Za-z0-9]*\d+", runtime_device):
                primary_device = runtime_device
        if model.mmproj is not None and not no_mmproj_offload:
            if vision_on_peer_gpu is not None:
                _p_back = str(vision_on_peer_gpu.runtime_backend or "").strip()
                if (
                    vision_on_peer_gpu.hip_index is not None
                    and re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", _p_back)
                ):
                    mmproj_device = f"{_p_back}{int(vision_on_peer_gpu.hip_index)}"
                else:
                    _p_dev = str(vision_on_peer_gpu.runtime_device or "").strip()
                    mmproj_device = _p_dev or primary_device
                if mmproj_device and mmproj_device != primary_device:
                    runtime_cap_notes.append(
                        f"Vision projector ({vision_vram_gb:.2f} GiB) routed to "
                        f"secondary GPU ({mmproj_device}) so all transformer layers "
                        f"stay on {primary_gpu.name} without PCIe split hops."
                    )
            else:
                mmproj_device = primary_device
        if draft_model is not None:
            draft_device = primary_device

    # Temporary ROCm/HIP stability workaround for official Qwen4 checkpoints
    # (verified through b13710): disable HIP graph capture/replay to prevent
    # intermittent amdhip64_7.dll+0x11897f crashes. Vulkan/CUDA/CPU unaffected.
    if qwen4_hip_disable_graphs_needed(model, _exec_backend, ngl):
        env_overrides["GGML_CUDA_DISABLE_GRAPHS"] = "1"
        runtime_cap_notes.append(
            f"Temporary HIP/ROCm workaround (verified through "
            f"b{_QWEN4_HIP_DISABLE_GRAPHS_VERIFIED_BUILD}): "
            "GGML_CUDA_DISABLE_GRAPHS=1 is set automatically for Qwen4 on HIP "
            "to prevent random amdhip64_7.dll+0x11897f HIP-graph crashes "
            "(not needed on Vulkan)."
        )

    # Windows ROCm/HIP MoE cache RAM pinning (b13042+ PR #33612): unlike
    # Windows CUDA (default 1), ggml-cuda.cu defaults GGML_CUDA_REGISTER_HOST
    # to 0 on HIP, leaving 20+ GiB of DDR5 RAM unused while Direct-I/O reads
    # repeatedly from SSD. Enabling GGML_CUDA_REGISTER_HOST=1 pins hot mmap'd
    # experts in DDR5 RAM (up to total_ram/2 - 4 GiB), live-verified +9.1%
    # speed and -8.8 GiB SSD reads on GLM-5.4 HIP (b13710).
    if (
        moe_cache_plan.device_mib > 0
        and planned_load_mode == "auto"
        and not no_mmap
        and str(getattr(system, "os_name", "") or "").strip().lower().startswith("win")
        and _exec_backend == "hip"
        and (
            runtime_caps is None
            or not runtime_caps.probed
            or runtime_caps.build_number is None
            or runtime_caps.build_number >= 13042
        )
    ):
        env_overrides.setdefault("GGML_CUDA_REGISTER_HOST", "1")
        pin_cap_gb = max(0.0, system.total_ram_gb / 2.0 - 4.0)
        runtime_cap_notes.append(
            f"Windows ROCm/HIP MoE cache RAM pinning enabled automatically "
            f"(GGML_CUDA_REGISTER_HOST=1, up to ~{pin_cap_gb:.1f} GiB of hot "
            "mmap'd experts pinned in DDR5 RAM to reduce SSD reads)."
        )

    # ---- (4d) NUMA — immer aktivieren bei genügend Kernen für bessere Performance
    numa = None
    if system.cpu_cores_physical >= 16:
        numa = "distribute"

    # ---- (4f) Sampling
    # Two YAML schema variants are supported:
    #   New (chat/coding split):   sampling: { chat: {...}, coding: {...} }
    #   Old (flat / shared):       sampling: { temperature: ..., top_k: ... }
    #
    # The flat form is detected by the ABSENCE of both "chat" and
    # "coding" sub-dicts — in that case we use the flat dict for every
    # mode. New-format profiles that define only one of the two modes
    # still fall back to the flat dict for the missing mode, so a
    # half-migrated file behaves predictably.
    raw_sampling = profile.sampling or {}
    has_chat_block = isinstance(raw_sampling.get("chat"), dict)
    has_coding_block = isinstance(raw_sampling.get("coding"), dict)
    has_split = has_chat_block or has_coding_block

    # Resolve to a concrete dict that the rest of the function can
    # call .get() on. Done in two passes (mode → fallback) so the
    # type checker can narrow sd to `dict` after the assignment.
    sd: Dict[str, Any] = {}
    if has_split:
        mode_block = raw_sampling.get(mode)
        if isinstance(mode_block, dict):
            sd = mode_block
        else:
            # Mode not defined in this profile — fall back to the other
            # mode if present.
            other = "coding" if mode == "chat" else "chat"
            other_block = raw_sampling.get(other)
            if isinstance(other_block, dict):
                sd = other_block
    else:
        # Old flat format: every mode shares the same sampling block.
        sd = {k: v for k, v in raw_sampling.items() if not isinstance(v, dict)}

    # ---- Sampling source priority ------------------------------------
    # Per field, highest priority wins:
    #   1. An explicit value in a MATCHED profile (non-empty patterns) —
    #      Basti hand-tuned these, so a real family profile always wins.
    #   2. The model author's GGUF recommendation (general.sampling.*),
    #      read via ModelEntry.recommended_sampling. This is what fixes
    #      loops / broken tool-calls on models that hit only the generic
    #      fallback profile: e.g. Qwen3.6 ships top_k 20 / temp 1.0, but
    #      _default.yaml would otherwise force top_k 40 / temp 0.7.
    #   3. The hard-coded generic default (last resort).
    #
    # The fallback profile (_default.yaml or the builtin) has EMPTY
    # patterns. Its values are treated as soft: GGUF metadata outranks
    # them. A matched profile's values are hard and outrank GGUF.
    gguf_sampling = model.recommended_sampling  # subset, may be empty
    profile_is_fallback = not profile.patterns

    _DEFAULTS = {
        "temperature": 0.7,
        "top_k": 40.0,
        "top_p": 0.9,
        "min_p": 0.05,
        "repeat_penalty": 1.05,
        "presence_penalty": 0.0,
    }

    def _resolve_sampling(field_name: str) -> float:
        profile_val = sd.get(field_name)
        gguf_val = gguf_sampling.get(field_name)
        if profile_is_fallback:
            # Soft profile: GGUF first, then profile (≈ default), then default.
            if gguf_val is not None:
                return gguf_val
            if profile_val is not None:
                return float(profile_val)
        else:
            # Matched profile: explicit profile value first, then GGUF, then default.
            if profile_val is not None:
                return float(profile_val)
            if gguf_val is not None:
                return gguf_val
        return _DEFAULTS[field_name]

    sampling = {
        "temperature": float(_resolve_sampling("temperature")),
        "top_k": int(_resolve_sampling("top_k")),
        "top_p": float(_resolve_sampling("top_p")),
        "min_p": float(_resolve_sampling("min_p")),
        "repeat_penalty": float(_resolve_sampling("repeat_penalty")),
        "presence_penalty": float(_resolve_sampling("presence_penalty")),
    }

    # no_context_shift für bessere Performance bei grossen Kontexten aktivieren
    no_context_shift = (ctx >= 32768) or full_off

    # ---- KV split between VRAM and RAM for display fidelity -----------
    # Mirrors the budget logic in step (2): no_kv_offload puts ALL KV in
    # RAM; MoE/full_off keep KV on GPU entirely; dense-hybrid splits
    # proportionally to the layer split; CPU-only keeps it all in RAM.
    if no_kv_offload:
        kv_vram_gb = 0.0
        kv_ram_gb = estimated_kv_gb
    elif is_moe and has_gpu and ngl > 0 and not disable_moe_placement:
        kv_vram_gb = estimated_kv_gb
        kv_ram_gb = 0.0
    elif full_off:
        kv_vram_gb = estimated_kv_gb
        kv_ram_gb = 0.0
    elif ngl > 0 and n_layers > 0:
        gpu_layer_fraction = min(1.0, ngl / n_layers)
        kv_vram_gb = estimated_kv_gb * gpu_layer_fraction
        kv_ram_gb = estimated_kv_gb * (1.0 - gpu_layer_fraction)
    else:
        kv_vram_gb = 0.0
        kv_ram_gb = estimated_kv_gb

    # ---- Seed extra_cli_flags with whatever the profile declares ------
    # Until now, profile.extra_args (e.g. "--jinja" for the reasoning
    # families) were appended directly in build_cmd, never landing in
    # cfg.extra_cli_flags. Result: the Expert panel's "--jinja" checkbox
    # stayed unchecked even for models whose profile demands it. We
    # surface them here so the GUI reflects the truth, and build_cmd
    # de-dupes when it emits the final argv.
    seed_extras: List[str] = []
    if getattr(profile, "extra_args", None):
        seed_extras = [str(a) for a in profile.extra_args if a]

    return TunedConfig(
        ctx=ctx,
        ngl=ngl,
        threads=threads,
        batch_threads=batch_threads,
        batch=batch,
        ubatch=ubatch,
        cache_k=cache_k,
        cache_v=cache_v,
        flash_attn=flash_attn,
        sampling=sampling,
        mlock=mlock,
        no_mmap=no_mmap,
        numa=numa,
        tensor_split=tensor_split,
        main_gpu=main_gpu,
        device_order=device_order,
        mmproj_device=mmproj_device,
        draft_device=draft_device,
        n_cpu_moe=n_cpu_moe,
        is_moe=is_moe,
        expert_count=expert_count,
        estimated_model_vram_gb=model_vram,
        estimated_model_ram_gb=model_ram,
        mapped_model_ram_gb=mapped_model_ram_gb,
        mapped_model_resident_gb=mapped_model_resident_gb,
        ple_resident_in_ram=ple_resident_in_ram,
        ple_auto_lazy_for_ctx=ple_auto_lazy_for_ctx,
        estimated_kv_gb=estimated_kv_gb,
        full_offload=full_off,
        unified_memory=unified_memory,
        vision_vram_gb=vision_vram_gb,
        vision_ram_gb=vision_ram_gb,
        draft_vram_gb=draft_vram_gb,
        memory_disable_draft=memory_disable_draft,
        no_mmproj_offload=bool(no_mmproj_offload and model.mmproj is not None),
        prompt_cache_ram_mib=prompt_cache_ram_mib,
        prompt_cache_ram_gb=prompt_cache_ram_gb,
        runtime_vram_overhead_gb=runtime_vram_overhead_gb,
        runtime_ram_overhead_gb=runtime_ram_overhead_gb,
        batch_vram_overhead_gb=moe_batch_vram_reserve_gb,
        kv_vram_gb=kv_vram_gb,
        kv_ram_gb=kv_ram_gb,
        kv_key_fraction=(
            actual_k_per_tok_mb / actual_per_tok_mb
            if actual_per_tok_mb > 0
            else 0.5
        ),
        recurrent_state_vram_gb=recurrent_state_vram_gb,
        recurrent_state_ram_gb=recurrent_state_ram_gb,
        kv_quant_strategy=kv_quant_strategy,
        no_context_shift=no_context_shift,
        no_kv_offload=no_kv_offload,
        load_mode=planned_load_mode,
        rope_scaling=(
            bool(
                rope_scaling_active
                and float(profile_rope_factor) > 1.0
                and (
                    force_rope_scale is True
                    or native_ctx <= 0
                    or (
                        ctx
                        if (n_parallel <= 1 or kv_unified_effective)
                        else max(256, ctx // max(1, n_parallel))
                    )
                    > native_ctx
                )
            )
        ),
        rope_scale_factor=(
            max(
                1.0,
                min(
                    float(profile_rope_factor),
                    float(
                        math.ceil(
                            (
                                ctx
                                if (n_parallel <= 1 or kv_unified_effective)
                                else max(256, ctx // max(1, n_parallel))
                            )
                            / native_ctx
                        )
                    )
                    if (rope_scaling_active and native_ctx > 0)
                    else float(profile_rope_factor),
                ),
            )
            if rope_scaling_active
            else 1.0
        ),
        performance_target=perf_target.name,
        n_parallel=n_parallel,
        n_parallel_forced=n_parallel_forced,
        n_parallel_clamped=n_parallel_clamped,
        kv_unified=kv_unified_mode,
        kv_unified_effective=kv_unified_effective,
        effective_ctx_per_slot=(
            ctx
            if (n_parallel <= 1 or kv_unified_effective)
            else max(256, ctx // max(1, n_parallel))
        ),
        draft_n_max=(
            max(1, int(force_draft_n_max))
            if force_draft_n_max is not None and int(force_draft_n_max) > 0
            else 0
        ),
        warning=warning,
        extra_cli_flags=seed_extras,
        env_overrides=env_overrides,
        moe_cache_auto=bool(moe_cache_auto or auto_dio_moe_streaming),
        moe_cache_fit=bool(use_moe_cache_fit and moe_cache_plan.device_mib > 0),
        moe_cache_mib=int(moe_cache_plan.device_mib),
        moe_cache_host_enabled=bool(moe_cache_host_enabled),
        moe_cache_host_mib=int(moe_cache_plan.host_mib),
        moe_cache_cpu_share=float(moe_cache_plan.cpu_share),
        moe_cache_vram_gb=float(moe_cache_vram_gb),
        moe_cache_host_ram_gb=float(moe_cache_host_ram_gb),
        moe_disk_backed_gb=float(moe_disk_backed_gb),
        model_storage_tier=(
            resolved_storage.tier if resolved_storage is not None else "unknown"
        ),
        model_storage_free_gb=(
            float(resolved_storage.free_gb) if resolved_storage is not None else 0.0
        ),
        model_storage_is_system_drive=(
            bool(resolved_storage.is_system_drive)
            if resolved_storage is not None
            else False
        ),
        experimental_q2_kv=bool(experimental_q2_kv),
        draft_cache_k=draft_cache_k,
        draft_cache_v=draft_cache_v,
        draft_kv_vram_gb=float(draft_kv_vram_gb),
        lora_vram_gb=float(lora_vram_gb),
        lora_adapters=[
            spec.to_dict() if hasattr(spec, "to_dict") else dict(spec)
            for spec in raw_lora_specs
            if hasattr(spec, "to_dict") or isinstance(spec, dict)
        ],
        lora_init_without_apply=bool(getattr(model, "lora_init_without_apply", False)),
        expert_used_count=resolved_expert_used,
        expert_used_count_default=int(_expert_ov_info["default"] or 0),
        indexer_top_k=resolved_indexer_top_k,
        indexer_top_k_default=int(_indexer_ov_info["default"] or 0),
        indexer_kpool=int(_indexer_ov_info["kpool"] or 0) if _indexer_ov_info["supported"] else 0,
        yarn_attn_factor=float(resolved_yarn_attn_factor),
        runtime_capabilities_note=" ".join(dict.fromkeys(runtime_cap_notes)),
    )


_COMPUTE_SIGNATURE = inspect.signature(_compute_config)


@wraps(_compute_config)
def compute_config(*args, **kwargs) -> TunedConfig:
    """Plan Auto options consistently for GUI, CLI, API and benchmarks."""
    from adaptive_memory import eligible, plan

    bound = _COMPUTE_SIGNATURE.bind(*args, **kwargs)
    bound.apply_defaults()
    arguments = bound.arguments
    if (
        eligible(arguments["model"], arguments["system"])
        and not arguments["force_mlock"]
        and arguments["profile"].runner != "llama-diffusion-gemma-server"
    ):
        return plan(_compute_config, arguments)
    config = _compute_config(*args, **kwargs)
    if arguments["profile"].runner == "llama-diffusion-gemma-server":
        return config
    model, system = arguments["model"], arguments["system"]
    overflow = _finalize_runtime_buffers(config, model, system)
    # Auto context only: a split plan whose compute buffers still do not fit
    # at the smallest physical batch gives up context instead of letting the
    # driver move several GiB into shared (host) memory.
    original_ctx = config.ctx
    _auto_offloaded_mmproj = bool(
        config.no_mmproj_offload and not arguments.get("no_mmproj_offload")
    )
    _auto_mmproj_note = (
        config.runtime_capabilities_note if _auto_offloaded_mmproj else ""
    )
    for _ in range(6):
        if overflow <= 0 or arguments["user_ctx"] is not None or config.ctx <= 16384:
            break
        per_token_gb = (
            config.kv_vram_gb
            + compute_buffer_estimate_gb(config.ctx, config.ubatch, True)[0]
        ) / max(1, config.ctx)
        if per_token_gb <= 0:
            break
        target = config.ctx - int((overflow + 0.25) / per_token_gb)
        target = max(16384, min(int(config.ctx * 0.97), target) // 1024 * 1024)
        try:
            _retry_args = {**arguments, "user_ctx": target}
            if _auto_offloaded_mmproj:
                _retry_args["no_mmproj_offload"] = True
            candidate = _compute_config(**_retry_args)
        except (MemoryError, ValueError):
            break
        if (
            _auto_mmproj_note
            and _auto_mmproj_note not in candidate.runtime_capabilities_note
        ):
            candidate.runtime_capabilities_note = (
                f"{_auto_mmproj_note} {candidate.runtime_capabilities_note}".strip()
            )
        overflow = _finalize_runtime_buffers(candidate, model, system)
        config = candidate
    if config.ctx != original_ctx:
        config.memory_adjustments.append(
            f"context {original_ctx} -> {config.ctx}: multi-GPU compute buffers "
            "would not fit beside the weights and KV cache"
        )
    config.effective_ctx_per_slot = (
        config.ctx
        if (config.n_parallel <= 1 or config.kv_unified_effective)
        else max(256, config.ctx // max(1, config.n_parallel))
    )
    return config


# ---------------------------------------------------------------------------
# Scheduler compute buffers and host footprint of a GPU plan
#
# Measured on llama.cpp b11371 (Vulkan and HIP, RX 9070 XT + R9700) with
# ``-lv 4`` buffer reports against Windows per-process GPU/host counters:
# the scheduler reserves the attention mask (n_ctx x n_ubatch, F16) about
# twice on a single device and about ten times once the layers are split
# across devices, plus activations that grow with the physical batch. The
# host keeps roughly one mask (single) or four (split) as pinned staging
# memory, the CPU-side input embeddings and a small fixed runtime. None of
# this was part of the displayed estimate, and on dual-GPU plans at 262k+
# context it exceeded the generic KV headroom and spilled into shared GPU
# memory.
_COMPUTE_MASK_COPIES_VRAM = (2.0, 10.0)  # (single device, split devices)
_COMPUTE_MASK_COPIES_RAM = (1.1, 4.3)
#: Activation workspace per (ubatch token x embedding dimension); 46 bytes
#: reproduce the 8192-token batches of Clef-Flash and the small encoders.
_COMPUTE_ACTIVATION_BYTES = 46
_COMPUTE_DEFAULT_EMBD = 4096
_HOST_RUNTIME_BASE_GB = 0.4
#: VRAM kept free per participating card before a split plan gives up
#: physical batch size (the mask lands unevenly on the devices).
_SPLIT_COMPUTE_RESERVE_GB_PER_GPU = 3.0
_MIN_SPLIT_UBATCH = 256


def compute_buffer_estimate_gb(
    ctx: int,
    ubatch: int,
    split_devices: bool,
    gpu: bool = True,
    n_embd: int = _COMPUTE_DEFAULT_EMBD,
) -> Tuple[float, float]:
    """Return llama.cpp's ``(VRAM, host RAM)`` compute buffers in GiB."""
    mask_gb = max(0, int(ctx)) * max(1, int(ubatch)) * 2 / (1024.0**3)
    width = int(n_embd) if int(n_embd or 0) > 0 else _COMPUTE_DEFAULT_EMBD
    activation_gb = (
        max(1, int(ubatch)) * width * _COMPUTE_ACTIVATION_BYTES / (1024.0**3)
    )
    index = 1 if split_devices else 0
    if not gpu:
        # CPU-only: every buffer is host memory.
        return 0.0, (_COMPUTE_MASK_COPIES_VRAM[0] + 1.0) * mask_gb + activation_gb
    return (
        _COMPUTE_MASK_COPIES_VRAM[index] * mask_gb + activation_gb,
        _COMPUTE_MASK_COPIES_RAM[index] * mask_gb,
    )


def _split_device_count(config: "TunedConfig") -> int:
    count = 0
    for part in str(config.tensor_split or "").split(","):
        try:
            count += float(part) > 0
        except ValueError:
            continue
    return count


def _finalize_runtime_buffers(
    config: "TunedConfig", model: ModelEntry, system: SystemInfo
) -> float:
    """Add compute buffers / host footprint to a finished plan, in place.

    Returns the GiB by which a multi-GPU plan still exceeds its budget after
    the physical batch was lowered (0.0 when it fits or does not apply).

    Also applies the two launch choices that follow from the measurement:
    a split plan whose compute buffers would not fit keeps its context and
    lowers ``-ub`` instead, and a fully offloaded Windows plan reads the
    weights without mmap so the model file does not stay in the working set.
    """
    if config.adaptive_memory or str(model.architecture or "").lower() == "qwen4exp":
        # Adaptive plans carry their own host reserve; qwen4exp models its
        # context x ubatch QSA graph explicitly.
        return 0.0
    overflow_gb = 0.0
    on_gpu = config.ngl > 0 and bool(system.gpus)
    devices = _split_device_count(config)
    split = devices > 1
    n_embd = _metadata_arch_int(
        model.metadata or {}, str(model.architecture or ""), "embedding_length"
    )
    fully_on_gpu = on_gpu and config.full_offload and not config.n_cpu_moe

    if split and fully_on_gpu and single_batch_prompt_tokens(model) == 0:
        free_gb = sum(
            sorted((g.free_vram_mb / 1024.0 for g in system.gpus), reverse=True)[
                :devices
            ]
        )
        fixed_gb = (
            config.estimated_model_vram_gb
            + config.moe_cache_vram_gb
            + config.vision_vram_gb
            + config.draft_vram_gb
            + config.draft_kv_vram_gb
            + config.kv_vram_gb
            + config.recurrent_state_vram_gb
            + config.runtime_vram_overhead_gb
            + config.batch_vram_overhead_gb
        )
        budget_gb = free_gb - _SPLIT_COMPUTE_RESERVE_GB_PER_GPU * devices
        floor = max(_MIN_SPLIT_UBATCH, noncausal_vision_token_budget(model.mmproj))
        ubatch = config.ubatch
        while (
            ubatch // 2 >= floor
            and fixed_gb
            + compute_buffer_estimate_gb(config.ctx, ubatch, True, True, n_embd)[0]
            > budget_gb
        ):
            ubatch //= 2
        config.ubatch = ubatch
        overflow_gb = max(
            0.0,
            fixed_gb
            + compute_buffer_estimate_gb(config.ctx, ubatch, True, True, n_embd)[0]
            - budget_gb,
        )

    # The ten-mask factor belongs to fully offloaded split plans. Hybrid plans
    # (CPU-resident layers or experts) measured like a single device: 3.1-4.0
    # GiB at ubatch 4096 including their op-offload batch reserve.
    compute_vram, compute_ram = compute_buffer_estimate_gb(
        config.ctx, config.ubatch, split and fully_on_gpu, on_gpu, n_embd
    )
    host_gb = compute_ram
    if on_gpu:
        host_gb += _HOST_RUNTIME_BASE_GB
        if fully_on_gpu and config.estimated_model_ram_gb < 0.05:
            # The input embedding table stays on the host even at -ngl all.
            # Only MoE scans record its exact size; otherwise assume 5 % of
            # the file, capped at the 0.6 GiB seen on 27-35B models.
            try:
                embedding_bytes = int(
                    (model.metadata or {}).get("__input_embedding_bytes__", 0) or 0
                )
            except (TypeError, ValueError):
                embedding_bytes = 0
            if embedding_bytes > 0:
                host_gb += embedding_bytes / (1024.0**3)
            else:
                host_gb += min(0.6, 0.05 * model.size_bytes / (1024.0**3))
    config.compute_vram_gb = round(compute_vram, 3)
    config.compute_ram_gb = round(host_gb, 3)

    if (
        str(system.os_name or "").lower().startswith("windows")
        and fully_on_gpu
        and not config.unified_memory
        and config.load_mode == "auto"
        and not config.mlock
        and not config.no_mmap
        and config.mapped_model_ram_gb <= 0
        and int(getattr(model, "read_lazy_size_bytes", 0) or 0) == 0
    ):
        # With mmap Windows keeps every page that was read for the upload in
        # the server's working set: a 26 GiB GPU-resident model also showed
        # 16 GiB of host RAM in use. Plain reads load faster here and leave
        # only the real host footprint (measured 16.4 -> 1.8 GiB, same speed).
        config.load_mode = "none"
        config.no_mmap = True
    elif (
        str(system.os_name or "").lower().startswith("windows")
        and on_gpu
        and config.is_moe
        and config.n_cpu_moe is not None
        and config.n_cpu_moe > 0
        and int(getattr(config, "moe_cache_mib", 0) or 0) == 0
        and detect_execution_backend(system, config.ngl) == "vulkan"
        and not config.unified_memory
        and config.load_mode == "auto"
        and not config.mlock
        and not config.no_mmap
        and not getattr(config, "ple_resident_in_ram", False)
        and config.mapped_model_ram_gb <= 0
        and int(getattr(model, "read_lazy_size_bytes", 0) or 0) == 0
    ):
        # llama.cpp b13698+ (PR #35518) skips startup mmap prefetch when
        # host experts exist, leaving CPU experts unfaulted on SSD while free
        # DDR5 RAM sits unused. On Windows Vulkan (NEVER Windows HIP, where
        # --load-mode none with CPU weights hits WDDM ROCm_Host pinned-memory
        # limits), eagerly read partial-MoE CPU experts into RAM whenever all
        # host allocations + 3.0 GiB OS cushion fit comfortably in free RAM.
        _vk_host_need_gb = (
            config.estimated_model_ram_gb
            + config.vision_ram_gb
            + config.kv_ram_gb
            + config.recurrent_state_ram_gb
            + config.runtime_ram_overhead_gb
            + float(getattr(config, "compute_ram_gb", 0.0) or 0.0)
            + config.prompt_cache_ram_gb
            + 3.0
        )
        if _vk_host_need_gb <= system.free_ram_gb:
            config.load_mode = "none"
            config.no_mmap = True
    return overflow_gb


#: Largest prompt AutoTuner sizes ``-b``/``-ub`` for when a model must see its
#: whole prompt in a single physical batch.
SINGLE_BATCH_PROMPT_TOKENS = 8192


def decision_model_type(model: ModelEntry) -> str:
    """Return ``<arch>.decision.type`` of a TypeSafe decision GGUF, else ``""``.

    b11361+ (PR #29818) serves these models through ``/v1/systemone`` only;
    the type selects the prompt/readout scheme (openjev, lev, kev, nimble,
    laya, clef).
    """
    metadata = model.metadata or {}
    arch = str(model.architecture or "").strip()
    value = metadata.get(f"{arch}.decision.type") if arch else None
    return str(value or "").strip().lower()


def single_batch_prompt_tokens(model: ModelEntry) -> int:
    """Prompt budget for models that cannot split a prompt across ubatches.

    Applies to non-causal encoders (``<arch>.attention.causal = false``:
    BERT-style embedding models and the laya/julia decision models) and to
    the joint clef decision head. Returns 0 for ordinary causal models.
    """
    metadata = model.metadata or {}
    arch = str(model.architecture or "").strip()
    non_causal = bool(arch) and metadata.get(f"{arch}.attention.causal") is False
    if non_causal or arch.lower() == "clef2" or decision_model_type(model) in {
        "laya",
        "clef",
        "cloudflare-clef-omni",
        "vllm-decision2",
    }:
        return SINGLE_BATCH_PROMPT_TOKENS
    return 0


#: Upper image-token budget of llama.cpp's Gemma 4 projectors
#: (``set_limit_image_tokens(70, 1120)`` in tools/mtmd/clip.cpp).
GEMMA4_IMAGE_MAX_TOKENS = 1120


@lru_cache(maxsize=64)
def _noncausal_vision_token_budget_cached(path: str, mtime_ns: int, size: int) -> int:
    try:
        from scanner import read_gguf_metadata

        metadata = read_gguf_metadata(Path(path)) or {}
    except Exception:
        return 0
    projector = str(metadata.get("clip.vision.projector_type") or "").lower()
    if projector == "gemma4uv":
        return GEMMA4_IMAGE_MAX_TOKENS
    if projector == "gemma4v":
        # E2B (1536) and E4B (2560) decode images causally and may split them.
        try:
            width = int(metadata.get("clip.vision.projection_dim") or 0)
        except (TypeError, ValueError):
            width = 0
        return 0 if width in (1536, 2560) else GEMMA4_IMAGE_MAX_TOKENS
    return 0


def noncausal_vision_token_budget(mmproj: Optional[Path]) -> int:
    """Image tokens a non-causal projector may emit for one image, else 0.

    llama.cpp evaluates such an image with non-causal attention, so the whole
    image must fit into ``--ubatch-size`` (``mtmd_decode_use_non_causal``).
    Only the Gemma 4 projectors have a variable budget above AutoTuner's
    smallest ubatch; Gemma 3 uses a fixed 256 tokens.
    """
    if not isinstance(mmproj, (str, os.PathLike)):
        return 0
    try:
        stat = Path(mmproj).stat()
    except OSError:
        return 0
    return _noncausal_vision_token_budget_cached(
        str(mmproj), stat.st_mtime_ns, stat.st_size
    )


def _has_integrated_mtp(model: ModelEntry) -> bool:
    """Detect models that ship an integrated MTP drafter inside the GGUF.

    Delegates to ``ModelEntry.has_embedded_mtp`` in scanner.py, which is
    the canonical source of truth for this detection.  Detection is
    metadata-first (``<arch>.nextn_predict_layers > 0`` or tensor-info
    scan) with a filename pattern (``MTP`` token) as fallback.  See that
    property for the full rationale and examples.
    """
    return model.has_embedded_mtp


# Diffusion algorithm names → llama.cpp's integer --diffusion-algorithm
# values (examples/diffusion/README.md, b9672):
#   0 ORIGIN, 1 ENTROPY_BASED, 2 MARGIN_BASED, 3 RANDOM, 4 CONFIDENCE_BASED
_DIFFUSION_ALGORITHMS = {
    "origin": 0,
    "entropy": 1,
    "entropy_based": 1,
    "margin": 2,
    "margin_based": 2,
    "random": 3,
    "confidence": 4,
    "confidence_based": 4,
}


def _diffusion_algorithm_value(raw: Any) -> Optional[int]:
    """Normalise a profile ``algorithm:`` value to the CLI integer.

    Accepts either the integer (0..4) or a friendly name
    ("confidence", "entropy", …). Returns None when unset/invalid so the
    builder simply omits the flag and lets the CLI use its own default
    (4 = confidence-based)."""
    if raw is None or raw == "":
        return None
    if isinstance(raw, bool):  # guard: bool is an int subclass
        return None
    if isinstance(raw, int):
        return raw if 0 <= raw <= 4 else None
    name = str(raw).strip().lower()
    if name.isdigit():
        v = int(name)
        return v if 0 <= v <= 4 else None
    return _DIFFUSION_ALGORITHMS.get(name)


def build_diffusion_command(
    model: ModelEntry,
    config: TunedConfig,
    profile: ModelProfile,
    diffusion_binary: str = "llama-diffusion-cli",
    prompt: Optional[str] = None,
    extra_args: Optional[List[str]] = None,
) -> List[str]:
    """Build a ``llama-diffusion-cli`` command line for a diffusion LLM.

    Diffusion text models (Dream, LLaDA, LLaDA-MoE, RND1 in mainline;
    DiffusionGemma in a fork) are NOT served by ``llama-server`` — as of
    b9672 the server has no diffusion path. They run through the single-
    shot ``llama-diffusion-cli`` example binary: it takes a prompt, runs a
    fixed number of denoising steps, prints the result and exits. There is
    no /health endpoint, no OpenAI API, no port.

    Flags emitted are mainline b9700 (examples/diffusion/README.md):
      -m / -p / -c / -ngl / -b / -ub  — standard load + batch knobs
      -ctk / -ctv / -fa               — enacted KV types/FA (b10839 verified)
      --diffusion-steps N             — denoising steps (profile, def 256)
      --diffusion-algorithm 0..4      — token-selection algorithm
      --diffusion-eps F  XOR  --diffusion-block-length N  — schedule
      --diffusion-visual              — live visualisation (optional)
      -n / --predict N                — max tokens (profile n_predict)
    plus any verbatim ``fork_args`` from the profile's ``diffusion`` block
    for fork-only flags mainline doesn't have (e.g. --diffusion-eb,
    --diffusion-kv-cache). User ``extra_args`` (CLI passthrough) come last.

    ``prompt`` is optional: when omitted the caller is expected to add a
    ``-p`` itself or run interactively. The diffusion CLI parses the
    same backend-placement flags as llama-server (``--main-gpu``,
    ``--tensor-split``, ``-ngl``), so we forward the multi-GPU placement
    computed by ``compute_config`` — critical for big models that must
    boot on the large card and would OOM if left on Vulkan device 0.
    """
    diff = profile.diffusion or {}

    cmd: List[str] = [
        diffusion_binary,
        "-m",
        str(model.path),
        "-c",
        str(config.ctx),
        "-ngl",
        str(config.ngl),
        "-b",
        str(config.batch),
        "-ub",
        str(config.ubatch),
    ]

    # Mainline diffusion-cli copies cache_type_k/v and flash_attn_type into
    # its context params: enact the cache that compute_config budgeted.
    cmd += ["-ctk", config.cache_k, "-ctv", config.cache_v]
    cmd += ["-fa", "on" if config.flash_attn else "off"]
    # Performance timings are enabled by default in current llama.cpp.
    # Assert --perf explicitly so fork defaults cannot hide prompt/eval timing
    # and tokens/s for single-shot diffusion runs.
    cmd.append("--perf")

    # ---- multi-GPU placement (mirror build_command) ------------------
    # DiffusionGemma (25 GB) must boot on the 32 GB card. Without these
    # flags the binary defaults to Vulkan device 0 — often the smaller
    # gaming GPU — and the KV-cache allocation fails with
    # ``alloc_tensor_range: failed to allocate Vulkan0 buffer of size
    # 1073741824``. The env_overrides (HIP/VK_VISIBLE_DEVICES) are applied
    # by the launcher separately; tensor-split/main-gpu cover the
    # hip-index-unknown (pure Vulkan) case where env hiding is not emitted.
    if config.tensor_split:
        cmd += ["--tensor-split", config.tensor_split]
    if config.main_gpu is not None:
        cmd += ["--main-gpu", str(config.main_gpu)]

    # ---- max tokens to generate (-n / --predict) ----------------------
    n_predict = diff.get("n_predict")
    if n_predict is not None:
        try:
            n = int(n_predict)
            if n > 0:
                cmd += ["-n", str(n)]
        except (TypeError, ValueError):
            pass

    # ---- denoising steps ----------------------------------------------
    steps = diff.get("steps")
    if steps is not None:
        try:
            s = int(steps)
            if s > 0:
                cmd += ["--diffusion-steps", str(s)]
        except (TypeError, ValueError):
            pass

    # ---- token-selection algorithm ------------------------------------
    alg = _diffusion_algorithm_value(diff.get("algorithm"))
    if alg is not None:
        cmd += ["--diffusion-algorithm", str(alg)]

    # ---- scheduling: eps XOR block-length -----------------------------
    # The CLI takes one or the other. If a profile (mistakenly) sets both,
    # prefer block-length and warn — silently dropping one would hide a
    # config error.
    eps = diff.get("eps")
    block_length = diff.get("block_length")
    if eps is not None and block_length is not None:
        print(
            "[AutoTuner] diffusion profile sets BOTH eps and block_length; "
            "using block_length (pick one to silence this)."
        )
        eps = None
    if block_length is not None:
        try:
            bl = int(block_length)
            if bl > 0:
                cmd += ["--diffusion-block-length", str(bl)]
        except (TypeError, ValueError):
            pass
    elif eps is not None:
        try:
            cmd += ["--diffusion-eps", str(float(eps))]
        except (TypeError, ValueError):
            pass

    # ---- live visualisation (optional) --------------------------------
    if bool(diff.get("visual", False)):
        cmd += ["--diffusion-visual"]

    # ---- sampling temperature (CLI uses --temp) -----------------------
    # Diffusion-cli honours --temp / --top-k / --top-p; pull temperature
    # from the profile's chat sampling if present (kept minimal — the
    # other samplers are rarely meaningful for diffusion decoding).
    chat_sampling = profile.sampling.get("chat") or profile.sampling or {}
    if isinstance(chat_sampling, dict):
        temp = chat_sampling.get("temperature")
        if temp is not None:
            try:
                cmd += ["--temp", str(float(temp))]
            except (TypeError, ValueError):
                pass

    # ---- prompt -------------------------------------------------------
    if prompt:
        cmd += ["-p", prompt]

    # ---- fork-only flags (verbatim passthrough) -----------------------
    # Mainline b9700 has no --diffusion-eb / --diffusion-kv-cache; the
    # DiffusionGemma fork does. Keeping them in a profile list means the
    # same schema serves both — mainline profiles just leave fork_args out.
    fork_args = diff.get("fork_args") or []
    if isinstance(fork_args, list):
        cmd += [str(a) for a in fork_args]

    # ---- user CLI passthrough (highest precedence) --------------------
    if extra_args:
        cmd += [str(a) for a in extra_args]

    return cmd


def build_diffusion_server_command(
    model: ModelEntry,
    config: TunedConfig,
    profile: ModelProfile,
    server_binary: str = "llama-diffusion-gemma-server",
    host: str = "127.0.0.1",
    port: int = 8080,
    alias: Optional[str] = None,
    extra_args: Optional[List[str]] = None,
    enable_metrics: Optional[bool] = None,
    enable_slots_api: Optional[bool] = None,
) -> List[str]:
    """Build a ``llama-diffusion-gemma-server`` command line.

    PR #24427 ships a dedicated OpenAI-compatible HTTP server for
    DiffusionGemma: it exposes ``/health``, ``/v1/chat/completions``,
    ``/props``, ``/metrics`` and binds ``--host``/``--port`` (defaults
    127.0.0.1:8080). Unlike the single-shot ``llama-diffusion-cli`` this is
    a PERSISTENT, queryable server — the right choice for DiffusionGemma.

    The fork's server uses a manual arg parser (the common llama.cpp flags
    PLUS --host/--port/--api-key/--metrics/--slots) and does NOT understand
    the llama-server-only flags (``--fit``, ``--jinja``, ``--spec-type``,
    ``--cache-ram`` …). Emitting any of those aborts with "unknown
    argument", so this builder keeps the flag set minimal and verified
    against the binary's own ``--help``.
    """
    diff = profile.diffusion or {}

    cmd: List[str] = [
        server_binary,
        "-m",
        str(model.path),
    ]
    _ple_shard = getattr(model, "ple_shard", None)
    if _ple_shard is not None:
        _user_supplied_ple = any(
            str(tok).split("=", 1)[0] in ("--ple", "--shard")
            for tok in (
                list(getattr(profile, "extra_args", None) or [])
                + list(config.extra_cli_flags or [])
                + list(extra_args or [])
            )
        )
        if not _user_supplied_ple:
            cmd += ["--ple", str(_ple_shard)]
    cmd += [
        "-c",
        str(config.ctx),
        "-ngl",
        str(config.ngl),
        "-b",
        str(config.batch),
        "-ub",
        str(config.ubatch),
    ]

    # Performance timings are enabled by default in current llama.cpp.
    # Assert --perf explicitly so fork defaults cannot hide throughput details
    # (tokens/s) for DiffusionGemma's persistent server.
    cmd.append("--perf")

    # ---- multi-GPU placement (mirror build_command) ------------------
    # DiffusionGemma (25 GB) must boot on the 32 GB card; without these
    # flags the binary defaults to Vulkan device 0 (often the smaller card)
    # and OOMs on KV allocation.
    if config.tensor_split:
        cmd += ["--tensor-split", config.tensor_split]
    if config.main_gpu is not None:
        cmd += ["--main-gpu", str(config.main_gpu)]

    # ---- multimodal projector (if present) ---------------------------
    if getattr(model, "mmproj", None):
        cmd += ["--mmproj", str(model.mmproj)]

    # ---- denoising steps (profile; Doku default 48) ------------------
    steps = diff.get("steps")
    if steps is not None:
        try:
            s = int(steps)
            if s > 0:
                cmd += ["--diffusion-steps", str(s)]
        except (TypeError, ValueError):
            pass

    # ---- sampling (temperature from chat block) ----------------------
    chat_sampling = profile.sampling.get("chat") or profile.sampling or {}
    if isinstance(chat_sampling, dict):
        temp = chat_sampling.get("temperature")
        if temp is not None:
            try:
                cmd += ["--temp", str(float(temp))]
            except (TypeError, ValueError):
                pass

    # ---- HTTP binding -------------------------------------------------
    cmd += ["--host", host, "--port", str(port)]

    # ---- optional diagnostics endpoints -------------------------------
    # Note: ``alias`` is accepted for caller compatibility but NOT forwarded:
    # PR #24427's llama-diffusion-gemma-server manual arg parser only accepts
    # --host/--port/--api-key/--metrics/--slots/--no-metrics/--no-slots plus
    # common llama.cpp params, and exits 1 with "error: invalid argument: -a".
    _ = alias
    metrics_on = (
        bool(getattr(config, "metrics_enabled", True))
        if enable_metrics is None
        else bool(enable_metrics)
    )
    slots_on = (
        bool(getattr(config, "slots_api_enabled", False))
        if enable_slots_api is None
        else bool(enable_slots_api)
    )
    if metrics_on:
        cmd.append("--metrics")
    if slots_on:
        cmd.append("--slots")

    # ---- user CLI passthrough (highest precedence) -------------------
    if extra_args:
        cmd += [str(a) for a in extra_args]

    return cmd


def resolve_lora_launch_plan(
    lora_adapters: Optional[Sequence[Any]],
    *,
    init_without_apply: bool = False,
    prefer_post_start_scales: bool = True,
) -> Tuple[List[str], List[Dict[str, Any]], bool]:
    """Compute safe llama-server LoRA CLI flags and optional post-start scales.

    Returns ``(cli_flags, startup_post_scales, uses_init_without_apply)``.

    llama.cpp's ``--lora-scaled`` parser splits on ``':'`` and rejects strings
    with more than one colon (breaking Windows drive paths like
    ``I:\\models\\...\\a.gguf:0.8``). Whenever custom scales or preloaded
    disabled adapters are requested and either ``prefer_post_start_scales`` is
    True or any path contains ``':'``, we emit repeated ``--lora <path>`` plus
    ``--lora-init-without-apply`` and return the desired startup scales so the
    caller applies them via ``POST /lora-adapters`` as soon as ``/health`` turns
    green.
    """
    normalised: List[Tuple[str, float, bool]] = []
    seen_paths: Set[str] = set()
    for raw in lora_adapters or []:
        if isinstance(raw, (str, Path)):
            path_str = str(raw).strip()
            scale = 1.0
            enabled = True
        elif hasattr(raw, "path"):
            path_str = str(getattr(raw, "path", "") or "").strip()
            scale = float(getattr(raw, "scale", 1.0))
            enabled = bool(getattr(raw, "enabled", True))
        elif isinstance(raw, dict):
            path_str = str(raw.get("path") or "").strip()
            try:
                scale = float(raw.get("scale", 1.0))
            except (TypeError, ValueError):
                scale = 1.0
            enabled = bool(raw.get("enabled", True))
        else:
            continue
        if not path_str:
            continue
        dedup_key = path_str.lower() if os.name == "nt" else path_str
        if dedup_key in seen_paths:
            continue
        seen_paths.add(dedup_key)
        normalised.append((path_str, scale, enabled))

    if not normalised:
        return ([], [], False)

    if init_without_apply:
        flags: List[str] = []
        post_scales: List[Dict[str, Any]] = []
        for idx, (path_str, _scale, _enabled) in enumerate(normalised):
            flags += ["--lora", path_str]
            # llama.cpp's --lora-init-without-apply skips applying adapters at
            # boot, but leaves params.lora_adapters[i].scale = 1.0 in memory so
            # GET /lora-adapters reports scale=1.0 until POST /lora-adapters
            # explicitly sets scale=0.0. Syncing 0.0 right after /health keeps
            # llama-server, AutoTuner, Pi, and SuperCalc 100% consistent.
            post_scales.append({"id": idx, "scale": 0.0, "path": path_str})
        flags.append("--lora-init-without-apply")
        return (flags, post_scales, True)

    all_unit_active = all(
        enabled and abs(scale - 1.0) <= 1e-6 for _p, scale, enabled in normalised
    )
    if all_unit_active:
        flags = []
        for path_str, _scale, _enabled in normalised:
            flags += ["--lora", path_str]
        return (flags, [], False)

    any_colon_in_path = any(":" in path_str for path_str, _s, _e in normalised)
    if prefer_post_start_scales or any_colon_in_path:
        flags = []
        post_scales: List[Dict[str, Any]] = []
        for idx, (path_str, scale, enabled) in enumerate(normalised):
            flags += ["--lora", path_str]
            eff = round(float(scale), 4) if enabled else 0.0
            post_scales.append({"id": idx, "scale": eff, "path": path_str})
        flags.append("--lora-init-without-apply")
        return (flags, post_scales, True)

    flags = []
    for path_str, scale, enabled in normalised:
        eff = round(float(scale), 4) if enabled else 0.0
        if abs(eff - 1.0) <= 1e-6:
            flags += ["--lora", path_str]
        else:
            flags += ["--lora-scaled", f"{path_str}:{eff:g}"]
    return (flags, [], False)


def _is_non_generative_model(
    model: ModelEntry,
    profile: ModelProfile,
    extra_args: Optional[List[str]] = None,
) -> bool:
    """True for decision (/v1/systemone) and non-causal embedding models.

    These models produce typed classifications or embeddings in a single
    forward pass and never sample autoregressive tokens, so speculative
    decoding flags (--spec-type / -md) and KV cache shifting (--cache-reuse)
    have no effect and only trigger startup warnings.
    """
    arch = str(model.architecture or "").strip().lower()
    if decision_model_type(model) or arch in {"clef", "clef2"}:
        return True
    if single_batch_prompt_tokens(model) > 0:
        return True
    all_extras = list(getattr(profile, "extra_args", None) or ()) + list(
        extra_args or ()
    )
    return any(tok in {"--embeddings", "--embedding"} for tok in all_extras)


#: Architectures whose KV cache implementation unconditionally returns
#: ``get_can_shift() == false`` (Step35 per-layer RoPE dims, DeepSeek-V4.1
#: compressed row cache, and the pre-b12xxx Raon-1 Nano hybrid fork).
_NON_SHIFTABLE_CACHE_ARCHS = frozenset(
    {"step35", "deepseek41", "raon1nano", "glm-loop"}
)


def _model_supports_cache_reuse(
    model: ModelEntry,
    config: TunedConfig,
    profile: ModelProfile,
    extra_args: Optional[List[str]] = None,
) -> bool:
    """Return True only when llama-server accepts ``--cache-reuse`` without
    immediately disabling it with a startup warning.

    Mirrors ``tools/server/server-context.cpp`` (lines 1538 & 1554) and
    ``llama_memory_can_shift()``:
      * Multimodal contexts (``--mmproj``) never support ``cache_reuse``.
      * Non-causal / embedding / decision contexts have no shiftable KV cache.
      * M-RoPE / IM-RoPE models (``<arch>.rope.dimension_sections``) have
        ``n_pos_per_embd() > 1`` so ``llama_kv_cache::get_can_shift()`` is false.
      * Partial sliding-window (ISWA) caches cannot shift when ``ctx > swa``
        unless ``--swa-full`` is active.
    """
    if model.mmproj is not None:
        return False
    if _is_non_generative_model(model, profile, extra_args):
        return False
    arch = str(model.architecture or "").strip().lower()
    if arch in _NON_SHIFTABLE_CACHE_ARCHS:
        return False
    md = model.metadata or {}
    if arch:
        dim_sections = md.get(f"{arch}.rope.dimension_sections")
        if isinstance(dim_sections, (list, tuple)) and any(
            int(v) > 0 for v in dim_sections if isinstance(v, (int, float))
        ):
            return False
        raw_swa = md.get(f"{arch}.attention.sliding_window")
        try:
            swa = int(raw_swa) if raw_swa is not None else 0
        except (TypeError, ValueError):
            swa = 0
        if swa > 0 and int(getattr(config, "ctx", 0) or 0) > swa:
            all_extras = (
                list(getattr(profile, "extra_args", None) or ())
                + list(getattr(config, "extra_cli_flags", None) or ())
                + list(extra_args or ())
            )
            if "--swa-full" not in all_extras:
                return False
    return True


def build_command(
    model: ModelEntry,
    config: TunedConfig,
    profile: ModelProfile,
    draft_model: Optional[ModelEntry] = None,
    server_binary: str = "llama-server",
    host: str = "127.0.0.1",
    port: int = 1234,
    extra_args: Optional[List[str]] = None,
    use_thinking: bool = False,
    enable_speculative: bool = True,
    enable_ngram: bool = False,
    enable_prompt_cache: bool = True,
    prompt_cache_ram_mib: Optional[int] = None,
    enable_metrics: Optional[bool] = None,
    enable_slots_api: Optional[bool] = None,
    lora_adapters: Optional[Sequence[Any]] = None,
    lora_init_without_apply: Optional[bool] = None,
    prefer_post_start_lora_scales: bool = True,
) -> List[str]:
    """Build the llama-server command line for ``model`` and ``config``.

    Speculative decoding paths
    --------------------------
    * ``draft_model`` is set → sibling-drafter path. Adds ``-md`` plus
      ``--spec-draft-n-max`` (no ``--spec-type``; mainline auto-detects from ``-md``).
      Skipped when vision is loaded (three model graphs in VRAM simultaneously
      is too risky on 16-GB-class cards).
    * ``draft_model`` is None and the model has embedded MTP (detected
      via ``<arch>.nextn_predict_layers`` metadata or tensor-info scan,
      with filename token ``MTP`` as fallback) →
      ``--spec-type draft-mtp`` + ``--spec-draft-n-max`` only (the drafter
      rides inside the GGUF). Compatible with ``--mmproj`` / vision since
      mainline b9180 (PR #22673, merged 2026-05-16).
    * ``enable_speculative=False`` overrides both paths and emits no
      speculative flags at all — for the case where the user explicitly
      unchecked Draft on an MTP-named model.
    * ``enable_ngram=True`` adds a draftless self-speculative method (Path C),
      selected by ``profile.ngram_method`` (default ``ngram-mod``). As of
      b9334 the choices are ``ngram-mod`` / ``ngram-map-k`` / ``ngram-map-k4v``
      / ``ngram-simple`` / ``ngram-cache``. It is model-agnostic — no draft
      model required — so it can run standalone on any GGUF, or be combined with
      an *external* sibling drafter (Path A, ``-md``). ``--spec-type`` is a
      comma-separated list and llama.cpp allows mixing a draft-model path with a
      draftless one.

      INTEGRATED MTP (Path B) coexistence: only ``ngram-mod`` conflicts with
      ``draft-mtp``. The pair ``draft-mtp,ngram-mod`` triggers random
      mid-generation crashes on MTP models such as Qwen3.6-27B-MTP — see
      llama.cpp issue #23154 (stale-closed, no verified fix; "issue not reproduced when
      ngram-mod is removed"). So on an MTP model with ``ngram_method ==
      ngram-mod`` the redundant ngram-mod is suppressed and ``draft-mtp`` wins.
      The ``ngram-map-*`` family is different: ggerganov's MTP clean-up
      (PR #23269) wired ``ngram-map-k4v`` into ``--spec-default`` and runs it
      together with ``draft-mtp`` by design, so setting
      ``ngram_method: ngram-map-k4v`` is the supported way to combine
      "MTP + ngram" on an MTP model.
    """
    if config.adaptive_memory:
        config = replace(
            config,
            batch=min(config.batch, 256),
            ubatch=min(config.ubatch, 128),
            load_mode="none",
            no_mmap=True,
            mlock=False,
        )
        # The plan wins over stale launch-option booleans/cache arguments.
        prompt_cache_ram_mib = config.prompt_cache_ram_mib
        if config.memory_disable_vision:
            model = replace(model, mmproj=None)
        if config.memory_disable_draft:
            enable_speculative = enable_ngram = False
            draft_model = None
    elif config.memory_disable_draft:
        draft_model = None
        enable_speculative = False
    blocked = getattr(
        profile, "runtime_block_reason", ""
    ) or _model_runtime_block_reason(model)
    if blocked:
        raise ValueError(blocked)
    if draft_model is not None and enable_speculative:
        blocked = _model_runtime_block_reason(draft_model)
        if blocked:
            raise ValueError(blocked)
        build = (
            probe_binary_build_number(server_binary)
            if model.mmproj is not None
            and model.architecture.lower() == "qwen35"
            and draft_model.is_dflash2_drafter
            else None
        )
        if (
            build is not None
            and QWEN35_VISION_DFLASH2_BROKEN_SINCE
            <= build
            < QWEN35_VISION_DFLASH2_FIXED_SINCE
        ):
            # Pinned M-RoPE rows caused draft position gaps/HTTP 500, reproduced
            # through b11302. Real b11319 HIP/Vulkan image and follow-up requests
            # pass with accepted drafts. Use the first qualified build as the
            # upper bound; do not infer support for untested intermediate tags.
            raise ValueError(
                f"llama.cpp b{build} cannot reliably combine Qwen3.5/3.8 vision "
                "with DFlash2: since b10896 (verified through b11249; "
                "rechecked on b11302) image "
                "requests fail with inconsistent draft cache positions "
                "(HTTP 500). Disable Draft to use images, or disable Vision "
                "for text-only DFlash2, or upgrade to b11319 or newer."
            )
    cmd: List[str] = [
        server_binary,
        "-m",
        str(model.path),
    ]
    _ple_shard = getattr(model, "ple_shard", None)
    if _ple_shard is not None:
        _user_supplied_ple = any(
            str(tok).split("=", 1)[0] in ("--ple", "--shard")
            for tok in (
                list(getattr(profile, "extra_args", None) or [])
                + list(config.extra_cli_flags or [])
                + list(extra_args or [])
            )
        )
        if not _user_supplied_ple:
            cmd += ["--ple", str(_ple_shard)]

    _effective_loras = (
        list(lora_adapters)
        if lora_adapters is not None
        else list(getattr(model, "lora_adapters", None) or [])
    )
    _effective_lora_init = (
        bool(lora_init_without_apply)
        if lora_init_without_apply is not None
        else bool(getattr(model, "lora_init_without_apply", False))
    )
    if _effective_loras:
        _lora_flags, _lora_post_scales, _lora_uses_init = resolve_lora_launch_plan(
            _effective_loras,
            init_without_apply=_effective_lora_init,
            prefer_post_start_scales=prefer_post_start_lora_scales,
        )
        cmd += _lora_flags
    cmd += [
        "-c",
        str(config.ctx),
        "-ngl",
        str(config.ngl),
        "-t",
        str(config.threads),
        "-tb",
        str(config.batch_threads),
        "-b",
        str(config.batch),
        "-ub",
        str(config.ubatch),
        "-ctk",
        config.cache_k,
        "-ctv",
        config.cache_v,
        "--host",
        host,
        "--port",
        str(port),
    ]

    # ---- AutoTuner authority over memory placement --------------------
    # Mainline llama.cpp gained an auto-fit pass (`--fit`, default 'on')
    # that silently adjusts UNSET arguments to fit device memory. The
    # AutoTuner deliberately computes ngl / ctx / n-cpu-moe / tensor-split,
    # so we turn auto-fit OFF: the values we computed and logged are the
    # ones that run. If they overcommit we want a visible, debuggable OOM
    # — not a silent ctx/ngl downscale that desyncs the running config
    # from what the launcher reported.
    # NOTE: `--fit` (env LLAMA_ARG_FIT, default 'on') is confirmed present in
    # b9334. If a server binary predates it, this will abort with
    # "unknown argument"; in that case drop the two tokens below.
    cmd += ["--fit", "off"]

    # b10867 lets AUTO eagerly load even giant tables when a selected device
    # lacks mmap support (notably iGPUs). Our active-row RAM budget requires
    # explicit ON, which also exists in legacy --tensor-read-lazy builds.
    # This may trade iGPU throughput for on-demand residency; never let
    # AUTO silently turn a 26.8-GiB PLE map into an unbudgeted eager allocation.
    # ON also maps small marked tables: conservative overbudgeting is safe.
    # Models without a large table acquire no new runtime requirement.
    has_lazy_table = (
        model.read_lazy_size_bytes > 0 or model.architecture.lower() == "qwen4exp"
    )
    ple_resident = bool(getattr(config, "ple_resident_in_ram", False)) and has_lazy_table
    lazy_required = has_lazy_table and not ple_resident
    if ple_resident:
        cmd += ["--lazy-mode", "off", "-ot", "per_layer_token_embd=CPU"]
    elif lazy_required:
        cmd += ["--lazy-mode", "on"]

    # ---- Performance timings + optional diagnostics endpoints ----------
    # b10743 defaults performance timings off. Assert --perf explicitly so
    # fork/current defaults cannot hide prompt/eval timing
    # and tokens/s. Users can still append --no-perf for a quieter server.
    # --metrics exposes GET /metrics on the SAME host:port as inference.
    # Current mainline defaults /slots ON, so emit the positive or negative
    # flag explicitly to make the Expert toggle authoritative.
    cmd.append("--perf")
    metrics_on = (
        bool(getattr(config, "metrics_enabled", True))
        if enable_metrics is None
        else bool(enable_metrics)
    )
    slots_on = (
        bool(getattr(config, "slots_api_enabled", False))
        if enable_slots_api is None
        else bool(enable_slots_api)
    )
    if metrics_on:
        cmd.append("--metrics")
    cmd.append("--slots" if slots_on else "--no-slots")

    # ---- Host-memory prompt caching (-cram / --cache-ram) -------------
    # ggerganov's PR #16391 added a host-RAM cache for computed prompt
    # prefixes. Repeated system prompts / RAG scaffolds can then skip most
    # prefill work. -1 means unlimited, 0 disables, positive values are MiB.
    #
    # Older builds cannot safely combine this cache with mtmd. Mainline b10045
    # (PR #25076) lifted the blanket mtmd state restriction, and b10058 was
    # runtime-verified with Gemma 4 + an actual image: the repeated request
    # reported cached_tokens=279 and completed ~10x faster. Keep old forks safe
    # by requiring a numeric --version build at or above b10045; an unknown
    # version conservatively retains the historic --cache-ram 0 behaviour.
    vision_active = model.mmproj is not None
    vision_cache_ok = not vision_active
    if vision_active:
        build_number = _probe_binary_build_number(server_binary)
        vision_cache_ok = bool(
            build_number is not None and build_number >= _MIN_VISION_PROMPT_CACHE_BUILD
        )

    non_generative = _is_non_generative_model(model, profile, extra_args)
    if non_generative:
        enable_speculative = False
        enable_ngram = False

    resolved_cache_ram_mib = (
        int(config.prompt_cache_ram_mib)
        if prompt_cache_ram_mib is None
        else int(prompt_cache_ram_mib)
    )
    if enable_prompt_cache and vision_cache_ok:
        cmd += ["--cache-ram", str(resolved_cache_ram_mib)]
        if resolved_cache_ram_mib == 0:
            # llama-server enables --cache-idle-slots by default and logs a
            # warning whenever --cache-ram 0 is passed without disabling it.
            # Older builds that lack --no-cache-idle-slots strip it cleanly in
            # prepare_command_for_binary.
            cmd.append("--no-cache-idle-slots")
        elif _model_supports_cache_reuse(model, config, profile, extra_args):
            # Partial-prefix reuse via KV shifting (see the constant's note).
            # Older binaries without the flag drop it in the compatibility
            # filter; only emit when the context actually supports shifting.
            cmd += ["--cache-reuse", str(PROMPT_CACHE_REUSE_MIN_CHUNK)]
    else:
        cmd += ["--cache-ram", "0", "--no-cache-idle-slots"]

    _explicit_mmproj_gpu = any(
        str(tok).split("=", 1)[0] == "--mmproj-offload"
        for tok in (
            list(getattr(profile, "extra_args", None) or [])
            + list(config.extra_cli_flags or [])
            + list(extra_args or [])
        )
    )
    if vision_active and config.no_mmproj_offload and not _explicit_mmproj_gpu:
        cmd.append("--no-mmproj-offload")

    # Speculative decoding — composable paths combined into one --spec-type:
    #   - sibling drafter passed in        → Path A (-md, auto-detected type)
    #   - integrated MTP                    → Path B (--spec-type draft-mtp)
    #   - n-gram (enable_ngram)             → Path C (--spec-type <ngram_method>)
    #   - enable_speculative=False          → suppresses Path A and B; Path C
    #                                         (ngram) is independent and still
    #                                         honours its own enable_ngram flag.
    #
    # --spec-type accepts a comma-separated list and llama.cpp allows mixing a
    # draft-model path (draft-mtp) with a draftless one, so we assemble the
    # active types and emit a single token (e.g. "draft-mtp,ngram-map-k4v").
    #
    # Vision / draft compatibility:
    #   - OLD builds (before the --spec-type speculative rework, pre-b9190)
    #     abort when -md and --mmproj are both given ("speculative decoding
    #     is not supported with multimodal") — Path A is skipped for those.
    #   - CURRENT builds load draft + mmproj side by side: verified against
    #     b9940 server-context.cpp (unverändert bis einschließlich b9963) —
    #     the draft/MTP context and mtmd_init
    #     coexist and can_speculate() ignores mctx entirely. Path A must
    #     stay ACTIVE there: every Gemma 4 GGUF ships with an mmproj, so the
    #     old unconditional "vision wins" skip silently disabled the Gemma
    #     drafter whenever the Vision checkbox was on — the "Gemma drafter
    #     doesn't work on mainline" report. VRAM for both graphs is already
    #     budgeted by compute_config (vision_vram_gb + draft_vram_gb).
    #   - Integrated MTP (Path B) embeds the drafter inside the main GGUF —
    #     no second model-load conflict on any build. Vision and embedded MTP
    #     can coexist; Qwen3.6-MTP models in fact require the mmproj.
    #   - n-gram (Path C) loads no model at all → always compatible.
    # Precedence for --spec-draft-n-max: Expert-panel override (config,
    # 0 = unset) → YAML profile draft_max → 2.
    draft_val = resolve_draft_n_max(
        profile,
        draft_model,
        int(getattr(config, "draft_n_max", 0) or 0) or None,
    )
    # Qwen3.8's profile p-min=0.75 is calibrated for its embedded MTP head.
    # DFlash2's candidate selector already performs its own lattice pruning;
    # the model author's PR #27342 command intentionally uses the upstream
    # p-min=0.0 default. Keep that path explicit so a shared target profile
    # cannot accidentally apply MTP confidence tuning to the external drafter.
    draft_p_min = resolve_draft_p_min(profile, draft_model)
    vision_loaded = model.mmproj is not None
    # Path A gating with vision: allow -md alongside --mmproj only when the
    # selected binary advertises --spec-type (the new spec system, whose
    # server no longer rejects the combination). Unprobeable binaries keep
    # the conservative skip so an old build never aborts at startup.
    vision_blocks_external = vision_loaded
    if vision_loaded and enable_speculative and draft_model is not None:
        _bin_flags = _probe_supported_flags(server_binary)
        vision_blocks_external = not (
            _bin_flags is not None and "--spec-type" in _bin_flags
        )
    use_external = (
        enable_speculative and draft_model is not None and not vision_blocks_external
    )
    # An external MTP head is NOT a plain sibling draft model and therefore
    # is not auto-detected from -md alone. Gemma 4 exposes this through its
    # ``gemma4-assistant`` architecture, while Tess-4's Qwen3.5-based sidecar
    # keeps ``general.architecture=qwen35`` and declares
    # ``qwen35.nextn_predict_layers=1``. Both need the dedicated draft-mtp
    # path; loading Tess's 18-tensor head as a normal draft model crashes
    # llama-server with 0xC0000005 before startup. ``has_embedded_mtp`` is
    # safe here because draft_model is already an external draft candidate.
    # A plain sibling drafter still keeps the auto-detected -md path.
    external_is_mtp_head = use_external and bool(
        getattr(draft_model, "is_standalone_drafter", False)
        or getattr(draft_model, "has_embedded_mtp", False)
    )
    # The spec-type token an EXTERNAL drafter needs, if any. Plain sibling
    # drafters (auto-detected from -md) need no token. Standalone MTP heads
    # (Gemma 4 assistant) need "draft-mtp"; EAGLE-3 draft models need
    # "draft-eagle3"; DFlash needs "draft-dflash"; and b10164+ DSpark needs
    # "draft-dspark" because its DFlash-derived graph carries an additional
    # Markov head. EAGLE-3 reads the target's hidden states for higher
    # acceptance than a plain draft of the same size.
    external_spec_type: Optional[str] = None
    if use_external:
        external_spec_type = getattr(draft_model, "drafter_spec_type", None)
    # Path B: integrated MTP (draft-mtp) — compatible with vision (--mmproj)
    # since mainline b9180 (PR #22673, merged 2026-05-16). The MTP draft head
    # lives inside the same GGUF as the main model; llama.cpp loads it as part
    # of the same graph so there is no second-model-load conflict.
    use_integrated = (
        enable_speculative
        and _has_integrated_mtp(model)
        and draft_model is None
        # Skip legacy Qwen3.8-Flash-Next preview MTP and architectures whose
        # llama.cpp loader skips trailing NextN tensors without a DECODER_MTP
        # graph (e.g. glm4 / GLM-OCR).
        and not embedded_mtp_draft_unusable(model)
    )

    # ---- Draftless ("ngram") method selection (b9334) ------------------
    # As of b9334 the draftless --spec-type vocabulary is a family:
    #   ngram-mod, ngram-map-k, ngram-map-k4v, ngram-simple, ngram-cache.
    # The profile picks one (default "ngram-mod" -> unchanged behaviour). It is
    # validated at load time in settings_loader, so it is always a known token.
    ngram_method = (
        getattr(profile, "ngram_method", "ngram-mod") or "ngram-mod"
    ).lower()

    # Only ngram-mod conflicts with integrated MTP. Combining draft-mtp,ngram-mod
    # in one --spec-type list causes random mid-generation crashes on MTP models
    # (e.g. Qwen3.6-27B-MTP): CUDA/Vulkan device error, or the model stalling
    # mid-thought. Issue #23154 was stale-closed, not fixed (b11105 audit); the
    # reporter confirms "issue not reproduced when ngram-mod is removed". Both
    # speculators write into the same decode graph and corrupt each other's
    # draft state.
    #
    # The ngram-map-* family is different: ggerganov's MTP clean-up (PR #23269)
    # wired ngram-map-k4v into --spec-default and demonstrates draft-mtp +
    # ngram-map-k4v running together, so those methods ARE allowed alongside
    # integrated MTP. That is exactly how to combine "MTP + ngram" on an MTP
    # model — set ngram_method: ngram-map-k4v in the profile.
    #
    # Resolution when the conflicting pair would occur: on an MTP model with
    # ngram_method == ngram-mod, draft-mtp wins (it is the trained, model-native
    # draft head with higher acceptance than a generic hash lookup), and the
    # redundant ngram-mod is suppressed. Every other case keeps ngram active:
    # standalone (dense / MoE-without-MTP), alongside an external sibling drafter
    # (Path A, -md, separate context — no conflict), or any ngram-map-* method
    # next to integrated MTP.
    ngram_conflicts_with_mtp = ngram_method == "ngram-mod"
    use_ngram = enable_ngram and not (use_integrated and ngram_conflicts_with_mtp)

    # Assemble the --spec-type list (embedded-draft + draftless types) and emit
    # it BEFORE the per-path parameter flags. -md (Path A) is auto-detected by
    # mainline, so it contributes no type token — only its parameter flags.
    spec_types: List[str] = []
    if use_integrated:
        spec_types.append("draft-mtp")
    elif external_is_mtp_head:
        # External standalone MTP head (Gemma 4 assistant) — needs the
        # explicit draft-mtp path; it is not auto-detected from -md.
        spec_types.append("draft-mtp")
    elif external_spec_type == "eagle3":
        # EAGLE-3 draft model: a one-layer transformer that reads the target's
        # hidden states. Loaded via -md but requires the explicit token
        # (mainline does NOT auto-detect eagle3 from -md).
        spec_types.append("draft-eagle3")
    elif external_spec_type == "dflash":
        # DFlash block-diffusion draft model: emits a whole block per step.
        spec_types.append("draft-dflash")
    elif external_spec_type == "dspark":
        # DSpark extends DFlash with an anchor-first Markov proposal head.
        # prepare_command_for_binary removes this whole path on pre-b10164
        # binaries because flag-name probing cannot validate enum values.
        spec_types.append("draft-dspark")
    if use_ngram:
        spec_types.append(ngram_method)
    if spec_types:
        cmd += ["--spec-type", ",".join(spec_types)]

    if use_external:
        # Path A — sibling drafter file.
        # -md MUST come before --spec-draft-n-max (llama-server parses
        # left-to-right). For a plain sibling drafter mainline auto-detects
        # the draft path from -md, so no --spec-type token is needed. A
        # standalone MTP head (gemma4-assistant) is the exception: its
        # "draft-mtp" type was already added to --spec-type above
        # (external_is_mtp_head), because -md alone does not select that path.
        # If ngram is also enabled it was added to --spec-type too and runs as
        # the draftless path alongside -md.
        assert draft_model is not None  # guaranteed by use_external condition
        cmd += ["-md", str(draft_model.path)]
        from scanner import metadata_effective_layer_count

        _eff_target_layers = max(
            model.n_layers, metadata_effective_layer_count(model.metadata or {})
        )
        if (
            config.tensor_split
            and draft_model.drafter_spec_type in {"eagle3", "dflash", "dspark"}
            and config.ngl > _eff_target_layers > 0
        ):
            output_device = max(
                (
                    i
                    for i, part in enumerate(config.tensor_split.split(","))
                    if float(part) > 0
                ),
                default=-1,
            )
            if config.main_gpu != output_device:
                raise ValueError(
                    "The external drafter shares the target output tensor, but "
                    "the multi-GPU plan places it outside the budgeted draft GPU. "
                    "Use a single GPU or a runtime with verified device reordering."
                )
        # Single-GPU DSpark shares embeddings and the LM head with the target,
        # so omit --spec-draft-device (-devd) when running without tensor-split.
        # On multi-GPU plans keep the explicit pin to the shared output GPU so
        # llama.cpp does not split the 3-layer DSpark across cards.
        if config.draft_device and not (
            external_spec_type == "dspark" and not config.tensor_split
        ):
            cmd += ["--spec-draft-device", config.draft_device]
        elif config.tensor_split:
            raise ValueError(
                "Cannot pin the external drafter to its budgeted GPU: the "
                "multi-GPU plan has no exact backend device identity. "
                "Re-detect hardware with the selected llama-server or disable "
                "the external drafter."
            )
        cmd += ["--spec-draft-ngl", "99"]
        cmd += ["--spec-draft-n-max", str(draft_val)]
        cmd += ["--spec-draft-p-min", str(draft_p_min)]
        if getattr(config, "draft_cache_k", ""):
            cmd += ["--spec-draft-type-k", str(config.draft_cache_k)]
        if getattr(config, "draft_cache_v", ""):
            cmd += ["--spec-draft-type-v", str(config.draft_cache_v)]
        if (
            draft_model.drafter_spec_type in _SMALL_DRAFT_UBATCH_TYPES
            or external_is_mtp_head
        ):
            # b11629+ (PR #30459): these drafters only see the drafted tokens,
            # so their context does not need the target's -ub. Measured on
            # b11669: -1.26 GiB VRAM for Qwen3.8-27B + DFlash2 on Vulkan,
            # -0.22 GiB for Gemma 4 31B + MTP head, same prefill, decode and
            # accepted drafts. Older builds drop the flag with its value.
            cmd += [
                "--spec-draft-n-ubatch",
                str(min(_DRAFT_CONTEXT_UBATCH, max(1, int(config.ubatch or 0)))),
            ]
    elif use_integrated:
        # Path B — integrated MTP drafter inside the main GGUF.
        # `--spec-draft-ngl 99` keeps the MTP head on GPU; without it the
        # drafter layers fall back to CPU and the speedup vanishes.
        # `--spec-draft-p-min` is emitted explicitly: as of b9334 (PR #23269
        # made the argument functional again) the mainline DEFAULT is 0.0,
        # meaning the MTP hook fires on every decode step regardless of
        # confidence, adding constant D2H-transfer overhead that can make
        # write-speed slower than baseline on Vulkan/ROCm. We pass the
        # profile's value (default 0.75) so drafting only triggers on
        # confident steps — do not rely on the upstream default here.
        cmd += ["--spec-draft-n-max", str(draft_val)]
        cmd += ["--spec-draft-ngl", "99"]
        cmd += ["--spec-draft-p-min", str(draft_p_min)]

    if use_ngram:
        # Path C — draftless self-speculative decoding (no draft model).
        # Emit per-method parameter flags. Gated by use_ngram (not enable_ngram)
        # so nothing is emitted when an ngram-mod request was suppressed next to
        # integrated MTP — see the #23154 note above.
        if ngram_method == "ngram-mod":
            # Rolling-hash lookup table built from the live context (~16 MB,
            # constant memory). Params per llama.cpp docs/speculative.md.
            ngram_match = getattr(profile, "ngram_n_match", 24) or 24
            ngram_min = getattr(profile, "ngram_n_min", 48) or 48
            ngram_max = getattr(profile, "ngram_n_max", 64) or 64
            cmd += ["--spec-ngram-mod-n-match", str(ngram_match)]
            cmd += ["--spec-ngram-mod-n-min", str(ngram_min)]
            cmd += ["--spec-ngram-mod-n-max", str(ngram_max)]
        elif ngram_method == "ngram-map-k4v":
            # Key+value n-gram map — the method ggerganov's MTP clean-up
            # (PR #23269) pairs with draft-mtp. The values below are
            # AutoTuner's own calibrated defaults (16 / 24 / 1), emitted
            # explicitly so they are authoritative regardless of upstream
            # drift. For reference, verified against b9829 source:
            #   - mainline runtime struct default (common.h,
            #     common_params_speculative_ngram_map, shared by k4v):
            #     size_n 12, size_m 48, min_hits 1
            #   - the commented --spec-default reference config (arg.cpp):
            #     size_n 8, size_m 24, min_hits 2
            # We deliberately don't track either of those moving targets —
            # the profile value wins. Override per-profile via
            # ngram_k4v_size_n / ngram_k4v_size_m / ngram_k4v_min_hits.
            size_n = getattr(profile, "ngram_k4v_size_n", 16) or 16
            size_m = getattr(profile, "ngram_k4v_size_m", 24) or 24
            min_hits = getattr(profile, "ngram_k4v_min_hits", 1) or 1
            cmd += ["--spec-ngram-map-k4v-size-n", str(size_n)]
            cmd += ["--spec-ngram-map-k4v-size-m", str(size_m)]
            cmd += ["--spec-ngram-map-k4v-min-hits", str(min_hits)]
        # ngram-map-k / ngram-simple / ngram-cache: emit only the --spec-type
        # token (added above) and let llama.cpp apply its own well-tuned
        # defaults — we deliberately don't guess sub-parameter flag names for
        # methods the AutoTuner hasn't explicitly calibrated.

    # Tri-state llama.cpp defaults to ``auto``. Emit both states explicitly so
    # an OCR/reference profile (or an unchecked Expert toggle) can genuinely
    # disable FA instead of silently inheriting auto=on from b10329.
    cmd += ["-fa", "on" if config.flash_attn else "off"]
    if config.numa:
        cmd += ["--numa", config.numa]
    load_mode = effective_load_mode(config)
    if load_mode is not None:
        cmd += ["--load-mode", load_mode]
    if config.no_context_shift:
        cmd.append("--no-context-shift")
    # LOW-VRAM lever (low_vram perf-target): keep the KV cache in system
    # RAM instead of offloading it to VRAM. Attention compute follows
    # onto the CPU, so this trades generation speed for the context
    # headroom drawn from abundant system RAM. Confirmed flag on
    # llama-server (b9334+, present in current mainline).
    if config.no_kv_offload:
        cmd.append("--no-kv-offload")

    # RoPE-Scaling (YaRN) optional aktivieren für erweiterte Context-Längen
    # Bei Qwen3.5/3.6 möglich: native 262144 → bis 1048576 mit yarn scaling
    if config.rope_scaling and config.rope_scale_factor > 1.0:
        cmd += ["--rope-scaling", "yarn"]
        cmd += ["--rope-scale", str(int(config.rope_scale_factor))]
    _yarn_attn = normalize_yarn_attn_factor(getattr(config, "yarn_attn_factor", -1.0))
    if _yarn_attn > 0.0:
        cmd += ["--yarn-attn-factor", _format_clean_float(_yarn_attn)]

    _moe_dev_mib = max(0, int(getattr(config, "moe_cache_mib", 0) or 0))
    _moe_host_mib = max(0, int(getattr(config, "moe_cache_host_mib", 0) or 0))
    _moe_share = max(
        0.0, min(1.0, float(getattr(config, "moe_cache_cpu_share", 0.0) or 0.0))
    )
    _moe_caps = (
        probe_runtime_capabilities(server_binary)
        if (_moe_dev_mib > 0 and server_binary)
        else RuntimeCapabilities()
    )
    _emit_moe_cache_fit = bool(
        getattr(config, "moe_cache_fit", False)
        and _moe_dev_mib > 0
        and _moe_host_mib == 0
        and _moe_caps.probed
        and _moe_caps.supports_moe_cache_fit
    )
    if config.n_cpu_moe is not None and config.n_cpu_moe > 0:
        cmd += ["--n-cpu-moe", str(config.n_cpu_moe)]
    # MoE cache flags: mainline --moe-cache-mib / --moe-cache-cpu-share,
    # b13435+ --moe-cache-fit, and experimental PR #33248 --moe-cache-host-mib.
    # Strictly capability-gated against the selected binary via Lean-verified
    # emit_moe_cache_flag_names so --moe-cache-host-mib is NEVER emitted on
    # unsupported builds or without --moe-cache-mib > 0.
    if _emit_moe_cache_fit:
        cmd.append("--moe-cache-fit")
        if _moe_share > 0.0 and _moe_caps.supports_moe_cache_cpu_share:
            cmd += ["--moe-cache-cpu-share", f"{_moe_share:.2f}"]
    elif _moe_dev_mib > 0:
        if _moe_caps.probed:
            _sup_dev = _moe_caps.supports_moe_cache_mib
            _sup_host = _moe_caps.supports_moe_cache_host_mib
            _sup_share = _moe_caps.supports_moe_cache_cpu_share
        else:
            # Fail closed for experimental --moe-cache-host-mib when binary
            # capabilities could not be probed; mainline flags remain testable
            # and are still filtered by prepare_command_for_binary before spawn.
            _sup_dev = True
            _sup_host = False
            _sup_share = True
        _moe_flag_names = emit_moe_cache_flag_names(
            _moe_dev_mib,
            _moe_host_mib,
            int(round(_moe_share * 10000)),
            _sup_dev,
            _sup_host,
            _sup_share,
        )
        if "--moe-cache-mib" in _moe_flag_names:
            cmd += ["--moe-cache-mib", str(_moe_dev_mib)]
        if "--moe-cache-host-mib" in _moe_flag_names:
            cmd += ["--moe-cache-host-mib", str(_moe_host_mib)]
        if "--moe-cache-cpu-share" in _moe_flag_names:
            cmd += ["--moe-cache-cpu-share", f"{_moe_share:.2f}"]
    # When GPU MoE caching is active on a probed binary supporting --no-repack,
    # disable CPU_REPACK so Vulkan/CPU backends do not eagerly unpack 100+ GiB
    # of MXFP4/Q4 host experts into malloc'd RAM (which disables llama_moe_cache
    # and causes pagefile thrashing).
    if (
        (_emit_moe_cache_fit or _moe_dev_mib > 0)
        and _moe_caps.probed
        and "--no-repack" in _moe_caps.supported_flags
    ):
        _repack_user_set = any(
            str(tok).split("=", 1)[0] in ("--repack", "--no-repack", "-nr")
            for tok in (
                list(getattr(profile, "extra_args", None) or [])
                + list(config.extra_cli_flags or [])
                + list(extra_args or [])
            )
        )
        if not _repack_user_set:
            cmd.append("--no-repack")
    if getattr(config, "device_order", None):
        cmd += ["--device", str(config.device_order)]
    # Omit --tensor-split when --moe-cache-fit is active so llama_moe_cache
    # divides the MoE cache by each GPU's actual remaining free VRAM (after
    # shared weights, KV, and primary-only draft) instead of a fixed layer ratio.
    if config.tensor_split and not _emit_moe_cache_fit:
        cmd += ["--tensor-split", config.tensor_split]
    if config.main_gpu is not None:
        cmd += ["--main-gpu", str(config.main_gpu)]

    # Always pass --parallel explicitly.  llama-server's "auto" mode infers
    # n_parallel from the total KV budget ÷ per-slot KV cost.  On large
    # dual-GPU systems this can produce n_parallel=4 or more, multiplying
    # the actual KV allocation by that factor and filling all available RAM
    # (confirmed on R9700 32 GB + RX 9070 XT 16 GB with Qwen3.6-27B-Q8).
    # Passing the value explicitly prevents the server from picking a
    # different N than what compute_config budgeted for.
    cmd += ["--parallel", str(max(1, config.n_parallel))]
    _kv_uni_pref = str(getattr(config, "kv_unified", "auto") or "auto").strip().lower()
    _kv_uni_eff = bool(getattr(config, "kv_unified_effective", False))
    if _kv_uni_pref == "on" or (
        _kv_uni_pref == "auto" and _kv_uni_eff and config.n_parallel > 1
    ):
        cmd.append("--kv-unified")
    elif _kv_uni_pref == "off":
        cmd.append("--no-kv-unified")

    s = config.sampling
    cmd += [
        "--temp",
        str(s["temperature"]),
        "--top-k",
        str(s["top_k"]),
        "--top-p",
        str(s["top_p"]),
        "--min-p",
        str(s["min_p"]),
        "--repeat-penalty",
        str(s["repeat_penalty"]),
    ]
    # b11078 adds LLAMA_ARG_PRESENCE_PENALTY. Zero is an explicit profile/UI
    # choice too: omitting it would silently inherit a nonzero environment
    # value. Frequency penalty has no UI control and remains available via
    # Extra CLI flags / llama.cpp's environment defaults.
    cmd += ["--presence-penalty", str(s.get("presence_penalty", 0.0))]

    if model.mmproj is not None:
        cmd += ["--mmproj", str(model.mmproj)]
        if config.mmproj_device and (
            not config.no_mmproj_offload or _explicit_mmproj_gpu
        ):
            cmd += ["--mmproj-device", config.mmproj_device]

    # hob-converted Kolibri 1 / Bienenelfe 1 GGUFs on mainline b11709+ (see
    # kolibri_mainline_overrides); probed only for kolibri1 / bienenelfe1.
    if str(model.architecture or "").strip().lower() in {"kolibri1", "bienenelfe1"}:
        cmd += kolibri_mainline_overrides(
            model, _probe_binary_build_number(server_binary) if server_binary else None
        )
    _existing_kv_keys = _existing_override_kv_keys(
        getattr(profile, "extra_args", None),
        config.extra_cli_flags,
        extra_args,
    )
    cmd += model_kv_override_args(model, config, existing_keys=_existing_kv_keys)

    # Thinking/Reasoning-Modus (Gemma 4, DeepSeek, etc.)
    # Thinking wird über Prompt-Tags gesteuert (<|think|>), nicht über CLI-Argumente.
    # use_thinking ist ein internes Flag - extra_args werden immer angehängt:

    # ---- Extra-flag merge (de-duplicated, order-preserving) -----------
    # Two sources feed `cmd` here:
    #   1. profile.extra_args  — declared in the YAML (e.g. "--jinja")
    #   2. cfg.extra_cli_flags — what the GUI's Expert panel emitted
    # Until v3.1 we appended both blindly, which produced duplicate
    # flags whenever compute_config (correctly) seeded extra_cli_flags
    # from profile.extra_args so the Expert checkbox would reflect it.
    # Walk both lists with a "seen" set so a flag appears at most once,
    # and the relative ordering of first occurrences is preserved.
    #
    # The seen set is pre-populated with the entire cmd built so far —
    # this also catches the case where a profile lists "--no-context-shift"
    # in extra_args *and* the tuner separately decided to emit it (line
    # 1408): without prepopulating, the same flag would land twice.
    #
    # Value-flags (those in _ARG_FLAGS_WITH_VALUES) are keyed on the FLAG
    # NAME so a duplicate ``--load-mode none`` in the free-form Extras
    # field is dropped entirely (flag + value) when the dropdown already
    # emitted ``--load-mode mlock`` — no stray value token leaks.
    def _merge_key(flag: str) -> str:
        # Aliases must not bypass generated memory/placement controls. Treat
        # the removed legacy lazy spelling as equivalent only for merging,
        # NOT as proof the selected binary accepts that spelling.
        if flag in {"--tensor-read-lazy", "-lzm", "--lazy-mode"}:
            return "--lazy-mode"
        for group in _MERGE_ALIAS_GROUPS:
            if flag in group:
                return min(group)
        return flag

    def _flag_keys(seq: List[str]) -> List[Any]:
        keys: List[Any] = []
        j = 0
        n = len(seq)
        while j < n:
            tok = seq[j]
            flag = _flag_name(tok)
            inline = "=" in tok
            takes_two = flag in _ARG_FLAGS_WITH_TWO_VALUES
            takes_value = flag in _ARG_FLAGS_WITH_VALUES
            if inline:
                val = tok.split("=", 1)[1]
                keys.append(
                    (_merge_key(flag), val.strip())
                    if flag in _REPEATABLE_VALUE_FLAGS
                    else _merge_key(flag)
                )
                j += 1
            elif takes_two and j + 2 < n:
                keys.append(_merge_key(flag))
                j += 3
            elif takes_value and j + 1 < n:
                val = seq[j + 1]
                keys.append(
                    (_merge_key(flag), val.strip())
                    if flag in _REPEATABLE_VALUE_FLAGS
                    else _merge_key(flag)
                )
                j += 2
            else:
                keys.append(_merge_key(tok))
                j += 1
        return keys

    seen: set = set(_flag_keys(cmd))

    def _append_unique(src: Optional[List[str]]) -> None:
        if not src:
            return
        src, _legacy_notes = _normalize_legacy_load_flags(src)
        j = 0
        n = len(src)
        while j < n:
            tok = src[j]
            flag = _flag_name(tok)
            inline = "=" in tok
            takes_two = flag in _ARG_FLAGS_WITH_TWO_VALUES
            takes_value = flag in _ARG_FLAGS_WITH_VALUES
            if inline:
                key = flag
                chunk = [tok]
                j += 1
            elif takes_two and j + 2 < n:
                key = flag
                chunk = [tok, src[j + 1], src[j + 2]]
                j += 3
            elif takes_value and j + 1 < n:
                key = flag
                chunk = [tok, src[j + 1]]
                j += 2
            else:
                key = tok
                chunk = [tok]
                j += 1
            key = _merge_key(key)
            if flag in _REPEATABLE_VALUE_FLAGS:
                value = (
                    tok.split("=", 1)[1]
                    if inline
                    else (chunk[1] if len(chunk) > 1 else "")
                )
                key = (key, value.strip())
            if key == _merge_key("--load-mode") and key not in seen:
                value = (
                    tok.split("=", 1)[1]
                    if inline
                    else (chunk[1] if len(chunk) > 1 else "")
                )
                if value.strip().lower() in {"mlock", "mmap+mlock"}:
                    # Extras are not visible to the earlier RAM/OS/runtime
                    # veto. Never let them resurrect a rejected locking path.
                    raise ValueError(
                        "Memory locking in Extra CLI flags bypasses safety checks. "
                        "Select mlock/mmap+mlock in the Expert load-mode dropdown "
                        "or use --force-mlock instead."
                    )
            if lazy_required and key == "--lazy-mode":
                value = (
                    tok.split("=", 1)[1]
                    if inline
                    else (chunk[1] if len(chunk) > 1 else "")
                )
                # Migrate saved pre-b10867 AUTO extras to the explicit ON
                # contract already generated above; never append AUTO again.
                if value.strip().lower() not in {"auto", "on"}:
                    raise ValueError(
                        "This model's memory plan requires --lazy-mode on for its "
                        "giant row table. Remove the conflicting lazy-mode override; "
                        "eager loading requires a full memory replan."
                    )
            if key in seen:
                continue
            seen.add(key)
            cmd.extend(chunk)

    _append_unique(getattr(profile, "extra_args", None))
    _append_unique(config.extra_cli_flags)
    _append_unique(extra_args)
    if config.adaptive_memory:
        # Old Expert snapshots must not restore unbudgeted operation staging.
        cmd = [arg for arg in cmd if arg not in {"--op-offload", "--no-op-offload"}]
        cmd.append("--no-op-offload")

    return cmd
