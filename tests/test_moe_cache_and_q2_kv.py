"""Comprehensive tests for v5.6.8 SSD-backed MoE Host Cache (PR #33248) &
Experimental Q2_1/Q2_0M KV Cache (PR #33243 / RFC #33261).

Clearly distinguishes simulated runtime capability tests (mocked ``--help``
payloads matching upstream Draft PR #33248 / PR #33243) from live hardware
verification against local mainline builds.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

import adaptive_memory
import hardware
import performance_target
import tuner
from hardware import GPUInfo, StorageInfo, SystemInfo
from scanner import ModelEntry
from settings_loader import ModelProfile, load_profiles, match_profile

ROOT = Path(__file__).resolve().parent.parent

# Simulated --help excerpts representing four distinct llama.cpp build eras:
_HELP_LEGACY_PRE_B11538 = """
usage: llama-server [options]
  -m, --model FNAME
  -c, --ctx-size N
  -ctk, --cache-type-k TYPE     KV cache data type for K
                                allowed values: f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1
  -ctv, --cache-type-v TYPE     KV cache data type for V
                                allowed values: f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1
"""

_HELP_MAINLINE_B12835 = """
usage: llama-server [options]
  -m, --model FNAME
  -c, --ctx-size N
  -ctk, --cache-type-k TYPE     KV cache data type for K
                                allowed values: f32, f16, bf16, f8_e4m3, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1
  -ctv, --cache-type-v TYPE     KV cache data type for V
                                allowed values: f32, f16, bf16, f8_e4m3, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1
  --moe-cache-mib N             GPU cache size in MiB for the MoE experts kept in the CPU
  --moe-cache-cpu-share F       share of the MoE cache misses that the CPU computes
  --spec-draft-type-k, -ctkd, --cache-type-k-draft TYPE
                                KV cache data type for K for the draft model
                                allowed values: f32, f16, bf16, f8_e4m3, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1
  --spec-draft-type-v, -ctvd, --cache-type-v-draft TYPE
                                KV cache data type for V for the draft model
                                allowed values: f32, f16, bf16, f8_e4m3, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1
"""

_HELP_EXPERIMENTAL_PR_Q2_1_AND_MOE_HOST = """
usage: llama-server [options]
  -m, --model FNAME
  -c, --ctx-size N
  -ctk, --cache-type-k TYPE     KV cache data type for K
                                allowed values: f32, f16, bf16, f8_e4m3, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1, q2_1
  -ctv, --cache-type-v TYPE     KV cache data type for V
                                allowed values: f32, f16, bf16, f8_e4m3, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1, q2_1
  --moe-cache-mib N             GPU cache size in MiB for the MoE experts kept in the CPU
  --moe-cache-host-mib N        host RAM cache size in MiB for MoE experts kept on disk
  --moe-cache-cpu-share F       share of the MoE cache misses that the CPU computes
  --spec-draft-type-k, -ctkd, --cache-type-k-draft TYPE
                                KV cache data type for K for the draft model
                                allowed values: f32, f16, bf16, f8_e4m3, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1, q2_1
  --spec-draft-type-v, -ctvd, --cache-type-v-draft TYPE
                                KV cache data type for V for the draft model
                                allowed values: f32, f16, bf16, f8_e4m3, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1, q2_1
"""

_HELP_EARLY_PR_Q2_0M = """
usage: llama-server [options]
  -m, --model FNAME
  -ctk, --cache-type-k TYPE     KV cache data type for K
                                allowed values: f32, f16, q8_0, q4_0, q2_0m
  -ctv, --cache-type-v TYPE     KV cache data type for V
                                allowed values: f32, f16, q8_0, q4_0, q2_0m
"""


def _make_system(
    *,
    backend: str = "Vulkan",
    vendor: str = "amd",
    vram_gb: float = 16.0,
    ram_gb: float = 64.0,
    unified: bool = False,
    os_name: str = "Windows 11",
    num_gpus: int = 1,
) -> SystemInfo:
    gpus = []
    if backend != "cpu" and num_gpus > 0:
        for i in range(num_gpus):
            gpus.append(
                GPUInfo(
                    index=i,
                    name=f"TestGPU-{i}",
                    vendor=vendor,
                    total_vram_mb=int(vram_gb * 1024),
                    free_vram_mb=int(vram_gb * 1024),
                    hip_index=i,
                    runtime_backend=backend,
                    runtime_device=f"{backend}{i}",
                    unified_memory=unified,
                )
            )
    return SystemInfo(
        os_name=os_name,
        cpu_name="TestCPU",
        cpu_cores_physical=16,
        cpu_cores_logical=32,
        total_ram_gb=ram_gb,
        free_ram_gb=ram_gb,
        gpus=gpus,
    )


def _make_dense_model(
    tmp_path: Path,
    *,
    name: str = "Qwen3-32B-Q4_K_M",
    size_gb: float = 12.0,
    n_layers: int = 40,
    head_dim: int = 128,
    kv_heads: int = 8,
    native_ctx: int = 131072,
    arch: str = "qwen3",
) -> ModelEntry:
    path = tmp_path / f"{name}.gguf"
    path.write_bytes(b"GGUF")
    return ModelEntry(
        name=name,
        group="test",
        path=path,
        size_bytes=int(size_gb * 1024**3),
        metadata={
            "general.architecture": arch,
            f"{arch}.block_count": n_layers,
            f"{arch}.context_length": native_ctx,
            f"{arch}.attention.head_count": kv_heads * 4,
            f"{arch}.attention.head_count_kv": kv_heads,
            f"{arch}.attention.key_length": head_dim,
            f"{arch}.attention.value_length": head_dim,
            f"{arch}.embedding_length": kv_heads * 4 * head_dim,
        },
    )


def _make_moe_model(
    tmp_path: Path,
    *,
    name: str = "Qwen3-235B-A22B-Q4_K_M",
    size_gb: float = 48.0,
    n_layers: int = 48,
    expert_count: int = 128,
    head_dim: int = 128,
    kv_heads: int = 4,
    native_ctx: int = 65536,
    arch: str = "qwen3moe",
) -> ModelEntry:
    path = tmp_path / f"{name}.gguf"
    path.write_bytes(b"GGUF")
    return ModelEntry(
        name=name,
        group="test",
        path=path,
        size_bytes=int(size_gb * 1024**3),
        metadata={
            "general.architecture": arch,
            f"{arch}.block_count": n_layers,
            f"{arch}.context_length": native_ctx,
            f"{arch}.expert_count": expert_count,
            f"{arch}.attention.head_count": kv_heads * 8,
            f"{arch}.attention.head_count_kv": kv_heads,
            f"{arch}.attention.key_length": head_dim,
            f"{arch}.attention.value_length": head_dim,
            f"{arch}.embedding_length": kv_heads * 8 * head_dim,
        },
    )


# ---------------------------------------------------------------------------
# 1. Q2_1 / Q2_0M block factor & KV memory estimation


def test_q2_kv_quant_factor_matches_ggml_block_layout() -> None:
    # QK2_1 = 64 elements, block_q2_1 = 20 bytes (fp16 d + fp16 m + 16 B qs)
    # Relative to F16 (64 * 2 = 128 bytes): 20 / 128 = 5 / 32 = 0.15625 exact.
    assert tuner.kv_quant_factor("q2_1") == 0.15625
    assert tuner.kv_quant_factor("q2_0m") == 0.15625
    assert tuner.kv_quant_factor("Q2_1") == 0.15625
    assert tuner.kv_quant_factor("q2_1") < tuner.kv_quant_factor("q4_0")
    assert tuner.is_q2_kv_type("q2_1")
    assert tuner.is_q2_kv_type("q2_0m")
    assert not tuner.is_q2_kv_type("q4_0")


def test_q2_kv_asymmetric_ladder_and_default_preservation() -> None:
    # Base F16 KV = 1.0 MB/token (K=0.5, V=0.5), target_ctx=10000:
    #   Q8/Q8 = 5500 MB (~5.37 GB)
    #   Q4/Q4 = 3200 MB (~3.125 GB)
    #   Q4/Q2 = (0.5*0.32 + 0.5*0.15625)*10000 = 2381.25 MB (~2.325 GB)
    #   Q2/Q2 = 1562.5 MB (~1.526 GB)
    # 1. Default (allow_q2_fallback=False): preserves Q8 -> Q4, never picks Q2.
    assert tuner._pick_kv_quant("q8_0", 10000, 1.0, 2.5, allow_q2_fallback=False) == (
        "q4_0",
        "q4_0",
    )
    assert tuner._pick_kv_quant("q8_0", 10000, 1.0, 1.8, allow_q2_fallback=False) == (
        "q4_0",
        "q4_0",
    )
    # 2. When Q8 fits, Q2 is NEVER selected even with allow_q2_fallback=True.
    assert tuner._pick_kv_quant("q8_0", 10000, 1.0, 6.0, allow_q2_fallback=True) == (
        "q8_0",
        "q8_0",
    )
    # 3. When Q4 fits, Q2 is NEVER selected even with allow_q2_fallback=True.
    assert tuner._pick_kv_quant("q8_0", 10000, 1.0, 3.5, allow_q2_fallback=True) == (
        "q4_0",
        "q4_0",
    )
    # 4. When Q4 doesn't fit but asymmetric (Q4_0, Q2_1) fits: prefers asymmetric!
    assert tuner._pick_kv_quant("q8_0", 10000, 1.0, 2.6, allow_q2_fallback=True) == (
        "q4_0",
        "q2_1",
    )
    # 5. When asymmetric doesn't fit either: falls back to full (Q2_1, Q2_1).
    assert tuner._pick_kv_quant("q8_0", 10000, 1.0, 1.8, allow_q2_fallback=True) == (
        "q2_1",
        "q2_1",
    )
    # 6. Early PR token alias q2_0m is preserved as the emitted token.
    assert tuner._pick_kv_quant(
        "q8_0", 10000, 1.0, 1.8, allow_q2_fallback=True, q2_label="q2_0m"
    ) == ("q2_0m", "q2_0m")


# ---------------------------------------------------------------------------
# 2. Runtime capability parsing across build eras


def test_parse_runtime_capabilities_distinguishes_all_build_eras() -> None:
    legacy = tuner.parse_runtime_capabilities_from_help(
        _HELP_LEGACY_PRE_B11538, build_number=10743
    )
    assert legacy.probed
    assert not legacy.supports_moe_cache_mib
    assert not legacy.supports_moe_cache_host_mib
    assert not legacy.supports_moe_cache_cpu_share
    assert not legacy.supports_q2_kv
    assert legacy.q2_build_classification == "legacy-no-q2"

    mainline = tuner.parse_runtime_capabilities_from_help(
        _HELP_MAINLINE_B12835, build_number=12835
    )
    assert mainline.probed
    assert mainline.supports_moe_cache_mib
    assert not mainline.supports_moe_cache_host_mib
    assert mainline.supports_moe_cache_cpu_share
    assert not mainline.supports_q2_kv
    assert mainline.q2_build_classification == "mainline-no-q2"
    assert "f8_e4m3" in mainline.supported_kv_types

    exp_q2_1 = tuner.parse_runtime_capabilities_from_help(
        _HELP_EXPERIMENTAL_PR_Q2_1_AND_MOE_HOST, build_number=12900
    )
    assert exp_q2_1.probed
    assert exp_q2_1.supports_moe_cache_mib
    assert exp_q2_1.supports_moe_cache_host_mib
    assert exp_q2_1.supports_moe_cache_cpu_share
    assert exp_q2_1.supports_q2_kv
    assert exp_q2_1.q2_kv_token == "q2_1"
    assert exp_q2_1.draft_q2_kv_token == "q2_1"
    assert exp_q2_1.q2_build_classification == "experimental-pr-q2_1"

    early_q2_0m = tuner.parse_runtime_capabilities_from_help(
        _HELP_EARLY_PR_Q2_0M, build_number=12850
    )
    assert early_q2_0m.supports_q2_kv
    assert early_q2_0m.q2_kv_token == "q2_0m"
    assert early_q2_0m.q2_build_classification == "experimental-pr-q2_0m"


# ---------------------------------------------------------------------------
# 3. Backend gating & 64-element head alignment for Q2 KV


@pytest.mark.parametrize(
    "backend,vendor,expected_eligible",
    [
        ("Vulkan", "amd", True),
        ("cpu", "none", True),
        ("CUDA", "nvidia", False),
        ("HIP", "amd", False),
        ("ROCm", "amd", False),
        ("Metal", "apple", False),
        ("SYCL", "intel", False),
        ("", "amd", False),
    ],
)
def test_q2_kv_backend_gating(
    tmp_path: Path, backend: str, vendor: str, expected_eligible: bool
) -> None:
    caps = tuner.parse_runtime_capabilities_from_help(
        _HELP_EXPERIMENTAL_PR_Q2_1_AND_MOE_HOST, build_number=12900
    )
    system = _make_system(backend=backend, vendor=vendor, vram_gb=16.0, ram_gb=64.0)
    model = _make_dense_model(tmp_path, head_dim=128)
    ngl = 0 if backend == "cpu" else 40
    res = tuner.resolve_q2_kv_capability(
        None,
        system,
        model,
        flash_attn=True,
        ngl=ngl,
        experimental_opt_in=True,
        capabilities=caps,
    )
    assert res["auto_eligible"] is expected_eligible
    assert res["available"] is expected_eligible


def test_q2_kv_rejects_unaligned_head_dims_and_disabled_flash_attn(
    tmp_path: Path,
) -> None:
    caps = tuner.parse_runtime_capabilities_from_help(
        _HELP_EXPERIMENTAL_PR_Q2_1_AND_MOE_HOST, build_number=12900
    )
    system = _make_system(backend="Vulkan", vram_gb=16.0)
    # head_dim=96 is divisible by 32 (Q4/Q8) but NOT by QK2_1=64!
    unaligned = _make_dense_model(tmp_path, name="Head96-8B", head_dim=96)
    res = tuner.resolve_q2_kv_capability(
        None,
        system,
        unaligned,
        flash_attn=True,
        ngl=40,
        experimental_opt_in=True,
        capabilities=caps,
    )
    assert not res["available"]
    assert not res["auto_eligible"]
    assert "64" in res["reason"]

    aligned = _make_dense_model(tmp_path, name="Head128-8B", head_dim=128)
    res_no_fa = tuner.resolve_q2_kv_capability(
        None,
        system,
        aligned,
        flash_attn=False,
        ngl=40,
        experimental_opt_in=True,
        capabilities=caps,
    )
    assert not res_no_fa["available"]
    assert "Flash Attention" in res_no_fa["reason"]


def test_compute_config_uses_q2_only_when_verified_and_opted_in(tmp_path: Path) -> None:
    exp_caps = tuner.parse_runtime_capabilities_from_help(
        _HELP_EXPERIMENTAL_PR_Q2_1_AND_MOE_HOST, build_number=12900
    )
    mainline_caps = tuner.parse_runtime_capabilities_from_help(
        _HELP_MAINLINE_B12835, build_number=12835
    )
    profile = ModelProfile(display_name="test", max_context=131072, flash_attn=True)
    # 11 GB weights on 16 GB Vulkan card -> ~3.9 GB usable VRAM left for KV.
    # 40 layers, 8 kv heads, head_dim 128 -> F16 = 0.15625 MB/tok:
    #   at 98304 tokens: Q8 = 8.25 GB (too big), Q4 = 4.8 GB (too big!),
    #   asymmetric Q4/Q2 = 3.57 GB (fits!), Q2/Q2 = 2.34 GB (fits!).
    model = _make_dense_model(
        tmp_path, size_gb=11.0, n_layers=40, kv_heads=8, head_dim=128
    )
    vk_sys = _make_system(backend="Vulkan", vram_gb=16.0, ram_gb=64.0)

    # Without opt-in: stays Q4_0 even on experimental binary!
    cfg_default = tuner.compute_config(
        model, vk_sys, profile, user_ctx=98304, runtime_capabilities=exp_caps
    )
    assert cfg_default.cache_k == "q4_0" and cfg_default.cache_v == "q4_0"

    # With opt-in on mainline binary (no Q2 in --help): stays Q4_0 and records note.
    cfg_mainline = tuner.compute_config(
        model,
        vk_sys,
        profile,
        user_ctx=98304,
        runtime_capabilities=mainline_caps,
        experimental_q2_kv=True,
    )
    assert cfg_mainline.cache_k == "q4_0" and cfg_mainline.cache_v == "q4_0"
    assert "unavailable" in cfg_mainline.runtime_capabilities_note.lower()

    # With opt-in on experimental PR binary + Vulkan: upgrades context via Q2_1!
    cfg_exp = tuner.compute_config(
        model,
        vk_sys,
        profile,
        user_ctx=98304,
        runtime_capabilities=exp_caps,
        experimental_q2_kv=True,
    )
    assert tuner.is_q2_kv_type(cfg_exp.cache_v)
    assert cfg_exp.ctx > cfg_default.ctx

    # With opt-in on experimental PR binary + CUDA: BLOCKED (stays Q4_0)!
    cuda_sys = _make_system(backend="CUDA", vendor="nvidia", vram_gb=16.0, ram_gb=64.0)
    cfg_cuda = tuner.compute_config(
        model,
        cuda_sys,
        profile,
        user_ctx=98304,
        runtime_capabilities=exp_caps,
        experimental_q2_kv=True,
    )
    assert cfg_cuda.cache_k == "q4_0" and cfg_cuda.cache_v == "q4_0"


def test_manual_q2_pin_is_preserved_with_warning_on_unsupported_backend(
    tmp_path: Path,
) -> None:
    mainline_caps = tuner.parse_runtime_capabilities_from_help(
        _HELP_MAINLINE_B12835, build_number=12835
    )
    profile = ModelProfile(display_name="test", max_context=32768, flash_attn=True)
    model = _make_dense_model(tmp_path, size_gb=8.0)
    system = _make_system(backend="Vulkan", vram_gb=16.0)
    cfg = tuner.compute_config(
        model,
        system,
        profile,
        user_ctx=8192,
        force_cache_k="q4_0",
        force_cache_v="q2_1",
        runtime_capabilities=mainline_caps,
    )
    # Never silently alter manual pins; emit a clear runtime note instead.
    assert cfg.cache_k == "q4_0"
    assert cfg.cache_v == "q2_1"
    assert "Manual Q2 KV" in cfg.runtime_capabilities_note


# ---------------------------------------------------------------------------
# 4. Drafter KV-cache configuration under speculative decoding


def test_drafter_kv_cache_alignment_and_budgeting(tmp_path: Path) -> None:
    exp_caps = tuner.parse_runtime_capabilities_from_help(
        _HELP_EXPERIMENTAL_PR_Q2_1_AND_MOE_HOST, build_number=12900
    )
    profile = ModelProfile(display_name="test", max_context=131072, flash_attn=True)
    target = _make_dense_model(
        tmp_path, name="Target-32B", size_gb=10.5, n_layers=40, kv_heads=8, head_dim=128
    )
    draft_ok = _make_dense_model(
        tmp_path,
        name="Draft-1B-Aligned",
        size_gb=1.0,
        n_layers=16,
        kv_heads=4,
        head_dim=128,
    )
    draft_bad = _make_dense_model(
        tmp_path,
        name="Draft-1B-Head96",
        size_gb=1.0,
        n_layers=16,
        kv_heads=4,
        head_dim=96,
    )
    vk_sys = _make_system(backend="Vulkan", vram_gb=16.0, ram_gb=64.0)

    cfg_ok = tuner.compute_config(
        target,
        vk_sys,
        profile,
        draft_model=draft_ok,
        user_ctx=98304,
        runtime_capabilities=exp_caps,
        experimental_q2_kv=True,
    )
    assert tuner.is_q2_kv_type(cfg_ok.cache_v)
    assert cfg_ok.draft_cache_v == "q2_1"
    assert cfg_ok.draft_kv_vram_gb > 0.0
    assert cfg_ok.draft_vram_gb == pytest.approx(1.0)
    cmd_ok = tuner.build_command(target, cfg_ok, profile, draft_model=draft_ok)
    assert "--spec-draft-type-v" in cmd_ok
    assert cmd_ok[cmd_ok.index("--spec-draft-type-v") + 1] == "q2_1"

    cfg_bad = tuner.compute_config(
        target,
        vk_sys,
        profile,
        draft_model=draft_bad,
        user_ctx=98304,
        runtime_capabilities=exp_caps,
        experimental_q2_kv=True,
    )
    # Non-64-aligned drafter must NOT inherit Q2!
    assert not tuner.is_q2_kv_type(cfg_bad.draft_cache_k)
    assert not tuner.is_q2_kv_type(cfg_bad.draft_cache_v)
    assert cfg_bad.draft_cache_k == "q8_0"
    assert "Drafter KV cache kept at q8_0" in cfg_bad.runtime_capabilities_note


# ---------------------------------------------------------------------------
# 5. SSD-backed MoE host cache, storage hierarchy & CLI flag gating


def test_moe_host_cache_never_emitted_on_unsupported_or_without_device_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _make_moe_model(tmp_path, size_gb=48.0)
    profile = ModelProfile(display_name="moe", max_context=65536)
    system = _make_system(backend="Vulkan", vram_gb=16.0, ram_gb=64.0)
    mainline_caps = tuner.parse_runtime_capabilities_from_help(
        _HELP_MAINLINE_B12835, build_number=12835
    )
    exp_caps = tuner.parse_runtime_capabilities_from_help(
        _HELP_EXPERIMENTAL_PR_Q2_1_AND_MOE_HOST, build_number=12900
    )
    nvme = StorageInfo(
        tier="nvme",
        mount_point="I:\\",
        free_gb=500.0,
        total_gb=4000.0,
        is_system_drive=False,
    )
    low_vram = performance_target.resolve_performance_target(cli_choice="low_vram")

    # On mainline b12835: --moe-cache-host-mib is unavailable and NEVER emitted,
    # while mainline --moe-cache-mib IS emitted when auto-sized.
    cfg_main = tuner.compute_config(
        model,
        system,
        profile,
        perf_target=low_vram,
        runtime_capabilities=mainline_caps,
        storage_info=nvme,
        moe_cache_auto=True,
        moe_cache_host_enabled=True,
        moe_cache_cpu_share=0.25,
    )
    assert cfg_main.moe_cache_mib > 0
    assert cfg_main.moe_cache_host_mib == 0
    assert cfg_main.moe_disk_backed_gb == 0.0
    assert "PR #33248" in cfg_main.runtime_capabilities_note

    monkeypatch.setattr(tuner, "probe_runtime_capabilities", lambda _b: mainline_caps)
    cmd_main = tuner.build_command(
        model, cfg_main, profile, server_binary="fake-b12835"
    )
    assert "--moe-cache-mib" in cmd_main
    assert "--moe-cache-host-mib" not in cmd_main
    assert "--moe-cache-cpu-share" in cmd_main

    # On simulated PR #33248 build + NVMe + Capacity (low_vram) + opt-in:
    # (a) When RAM already holds all CPU experts (48 GB model on 64 GB RAM),
    #     auto SSD host cache stays OFF (never assume SSD beats RAM!).
    cfg_fits_ram = tuner.compute_config(
        model,
        system,
        profile,
        perf_target=low_vram,
        runtime_capabilities=exp_caps,
        storage_info=nvme,
        moe_cache_auto=True,
        moe_cache_host_enabled=True,
    )
    assert cfg_fits_ram.moe_cache_mib > 0
    assert cfg_fits_ram.moe_cache_host_mib == 0

    # (b) When CPU experts genuinely overflow RAM (80 GB MoE on 32 GB RAM),
    #     auto SSD host cache allocates GPU + Host caches AND moves routed
    #     experts to disk without double-counting!
    big_moe = _make_moe_model(tmp_path, name="Big-MoE-80GB-Q4_K_M", size_gb=80.0)
    tight_sys = _make_system(backend="Vulkan", vram_gb=16.0, ram_gb=32.0)
    cfg_pr = tuner.compute_config(
        big_moe,
        tight_sys,
        profile,
        perf_target=low_vram,
        runtime_capabilities=exp_caps,
        storage_info=nvme,
        moe_cache_auto=True,
        moe_cache_host_enabled=True,
    )
    assert cfg_pr.moe_cache_mib > 0
    assert cfg_pr.moe_cache_host_mib > 0
    assert cfg_pr.moe_disk_backed_gb > 0.0
    assert cfg_pr.load_mode == "none"
    assert cfg_pr.n_cpu_moe is None
    # Exact non-double-counting mass check:
    total_pools = (
        cfg_pr.estimated_model_vram_gb
        + cfg_pr.estimated_model_ram_gb
        + cfg_pr.moe_disk_backed_gb
    )
    assert total_pools == pytest.approx(big_moe.placement_size_gb, abs=0.05)

    monkeypatch.setattr(tuner, "probe_runtime_capabilities", lambda _b: exp_caps)
    cmd_pr = tuner.build_command(big_moe, cfg_pr, profile, server_binary="fake-pr33248")
    assert "--moe-cache-mib" in cmd_pr
    assert "--moe-cache-host-mib" in cmd_pr

    # Defense-in-depth: prepare_command_for_binary drops orphan --moe-cache-host-mib
    # if --moe-cache-mib is missing or 0!
    monkeypatch.setattr(
        tuner, "_probe_supported_flags", lambda _b: exp_caps.supported_flags
    )
    cleaned, notes = tuner.prepare_command_for_binary(
        ["fake-pr33248", "-m", "m.gguf", "--moe-cache-host-mib", "4096"]
    )
    assert "--moe-cache-host-mib" not in cleaned
    assert any("--moe-cache-host-mib" in n for n in notes)


def test_ssd_storage_constraints_and_hdd_network_rejection(tmp_path: Path) -> None:
    model = _make_moe_model(tmp_path, size_gb=48.0)
    profile = ModelProfile(display_name="moe", max_context=65536)
    system = _make_system(backend="Vulkan", vram_gb=16.0, ram_gb=64.0)
    exp_caps = tuner.parse_runtime_capabilities_from_help(
        _HELP_EXPERIMENTAL_PR_Q2_1_AND_MOE_HOST, build_number=12900
    )
    low_vram = performance_target.resolve_performance_target(cli_choice="low_vram")
    balanced = performance_target.resolve_performance_target(cli_choice="balanced")

    # HDD storage: auto host cache must NOT activate (not assumed faster than mmap).
    hdd = StorageInfo(tier="hdd", mount_point="D:\\", free_gb=5000.0, total_gb=10000.0)
    cfg_hdd = tuner.compute_config(
        model,
        system,
        profile,
        perf_target=low_vram,
        runtime_capabilities=exp_caps,
        storage_info=hdd,
        moe_cache_auto=True,
        moe_cache_host_enabled=True,
    )
    assert cfg_hdd.moe_cache_host_mib == 0
    assert cfg_hdd.model_storage_tier == "hdd"
    assert "hdd" in cfg_hdd.runtime_capabilities_note.lower()

    # Balanced mode (not Capacity): auto host cache stays off unless manual size given.
    nvme = StorageInfo(tier="nvme", mount_point="I:\\", free_gb=500.0, total_gb=4000.0)
    cfg_bal = tuner.compute_config(
        model,
        system,
        profile,
        perf_target=balanced,
        runtime_capabilities=exp_caps,
        storage_info=nvme,
        moe_cache_auto=True,
        moe_cache_host_enabled=True,
    )
    assert cfg_bal.moe_cache_host_mib == 0

    # Low-free-space system drive warning when manual host cache is requested on C:\.
    low_sys_nvme = StorageInfo(
        tier="nvme",
        mount_point="C:\\",
        free_gb=8.0,
        total_gb=512.0,
        is_system_drive=True,
    )
    cfg_sys = tuner.compute_config(
        model,
        system,
        profile,
        perf_target=low_vram,
        runtime_capabilities=exp_caps,
        storage_info=low_sys_nvme,
        moe_cache_mib=4096,
        moe_cache_host_enabled=True,
        moe_cache_host_mib=8192,
    )
    assert cfg_sys.moe_cache_host_mib > 0
    assert cfg_sys.model_storage_is_system_drive
    assert "System drive" in cfg_sys.runtime_capabilities_note

    # UNC network paths are classified as network (unsuitable for SSD MoE cache).
    unc = hardware.detect_model_storage(r"\\nas\models\big.gguf")
    assert unc.tier == "network"
    assert not unc.suitable_for_moe_host_cache


# ---------------------------------------------------------------------------
# 6. Optimization goals, concurrent servers & adaptive memory


def test_optimization_goals_preserve_existing_target_names() -> None:
    assert performance_target.list_target_names() == [
        "safe",
        "balanced",
        "throughput",
        "low_vram",
    ]
    assert (
        performance_target.PERFORMANCE_TARGETS["throughput"].optimization_goal
        == "performance"
    )
    assert (
        performance_target.PERFORMANCE_TARGETS["balanced"].optimization_goal
        == "balanced"
    )
    assert (
        performance_target.PERFORMANCE_TARGETS["safe"].optimization_goal == "balanced"
    )
    assert (
        performance_target.PERFORMANCE_TARGETS["low_vram"].optimization_goal
        == "capacity"
    )


def test_multiple_concurrent_servers_deduct_only_loading_without_double_counting(
    tmp_path: Path,
) -> None:
    system = _make_system(backend="Vulkan", vram_gb=24.0, ram_gb=64.0, num_gpus=2)
    running = [
        # Already ready -> reflected in OS free counters -> MUST NOT deduct again!
        {"ready": True, "vram_gb": 16.0, "ram_gb": 20.0, "gpu_index": 0},
        # Still loading -> NOT yet reflected in OS counters -> MUST deduct!
        {"ready": False, "vram_gb": 10.0, "ram_gb": 12.0, "gpu_index": 1},
    ]
    adj = tuner.adjust_system_for_running_servers(system, running)
    assert adj.free_ram_gb == pytest.approx(52.0)
    assert adj.gpus[0].free_vram_mb == int(24.0 * 1024)
    assert adj.gpus[1].free_vram_mb == int(14.0 * 1024)

    # Also verify compute_config respects still-loading servers.
    model = _make_dense_model(tmp_path, size_gb=8.0)
    profile = ModelProfile(display_name="test", max_context=65536)
    single_sys = _make_system(backend="Vulkan", vram_gb=16.0, ram_gb=64.0)
    cfg_alone = tuner.compute_config(model, single_sys, profile, user_ctx=32768)
    cfg_busy = tuner.compute_config(
        model,
        single_sys,
        profile,
        user_ctx=32768,
        running_servers=[
            {"ready": False, "vram_gb": 6.0, "ram_gb": 8.0, "gpu_index": 0}
        ],
    )
    assert cfg_busy.estimated_model_vram_gb <= cfg_alone.estimated_model_vram_gb
    assert cfg_busy.ctx <= cfg_alone.ctx


def test_adaptive_memory_fits_accounts_for_moe_cache_and_draft_kv() -> None:
    target = performance_target.resolve_performance_target(cli_choice="balanced")
    sys_ok = _make_system(backend="Vulkan", vram_gb=8.0, ram_gb=16.0)
    base = tuner.TunedConfig(
        ctx=8192,
        ngl=30,
        threads=4,
        batch_threads=4,
        batch=256,
        ubatch=128,
        cache_k="q8_0",
        cache_v="q8_0",
        flash_attn=True,
        estimated_model_vram_gb=4.0,
        estimated_model_ram_gb=8.0,
        kv_vram_gb=1.0,
        n_parallel=1,
    )
    assert adaptive_memory.fits(base, sys_ok, target)
    over_vram = tuner.TunedConfig(**{**base.__dict__, "moe_cache_vram_gb": 3.0})
    assert not adaptive_memory.fits(over_vram, sys_ok, target)
    over_ram = tuner.TunedConfig(**{**base.__dict__, "moe_cache_host_ram_gb": 7.5})
    assert not adaptive_memory.fits(over_ram, sys_ok, target)
    over_draft_kv = tuner.TunedConfig(**{**base.__dict__, "draft_kv_vram_gb": 3.0})
    assert not adaptive_memory.fits(over_draft_kv, sys_ok, target)


# ---------------------------------------------------------------------------
# 7. Manual override persistence, backwards compatibility & GUI unavailable state


def test_expert_snapshot_persistence_and_legacy_backwards_compatibility() -> None:
    qt_launcher = pytest.importorskip("qt_launcher")
    base = tuner.TunedConfig(
        ctx=16384,
        ngl=40,
        threads=8,
        batch_threads=8,
        batch=1024,
        ubatch=512,
        cache_k="q8_0",
        cache_v="q8_0",
        flash_attn=True,
        estimated_kv_gb=2.0,
        kv_vram_gb=2.0,
    )
    # Legacy snapshot (pre-v5.6.8, lacks all new keys) must load cleanly with defaults.
    legacy_snap = {
        "mode": "auto",
        "pins": {"user_ctx": 8192},
        "values": {
            "ctx": 8192,
            "cache_k": "q8_0",
            "cache_v": "q8_0",
            "flash_attn": True,
        },
    }
    pins = qt_launcher._expert_cascading_pins(legacy_snap)
    assert pins["user_ctx"] == 8192
    assert "moe_cache_mib" not in pins
    cfg_legacy = qt_launcher.expert_cfg_from_values(base, legacy_snap["values"])
    assert cfg_legacy.moe_cache_mib == 0
    assert cfg_legacy.moe_cache_host_mib == 0
    assert cfg_legacy.experimental_q2_kv is False

    # v5.6.8 manual snapshot persists Q2 KV + MoE cache and enforces host-requires-device.
    v568_vals = {
        "ctx": 32768,
        "cache_k": "q4_0",
        "cache_v": "q2_1",
        "experimental_q2_kv": True,
        "moe_cache_auto": False,
        "moe_cache_mib": 4096,
        "moe_cache_host_enabled": True,
        "moe_cache_host_mib": 8192,
        "moe_cache_cpu_share": 0.25,
    }
    cfg_v568 = qt_launcher.expert_cfg_from_values(base, v568_vals)
    assert cfg_v568.cache_k == "q4_0" and cfg_v568.cache_v == "q2_1"
    assert cfg_v568.experimental_q2_kv is True
    assert cfg_v568.moe_cache_mib == 4096
    assert cfg_v568.moe_cache_host_mib == 8192
    assert cfg_v568.moe_cache_cpu_share == pytest.approx(0.25)
    assert cfg_v568.moe_cache_vram_gb == pytest.approx(4.0)
    assert cfg_v568.moe_cache_host_ram_gb == pytest.approx(8.0)

    # Host without device cache is clamped to 0 (PR #33248 invariant).
    orphan_vals = dict(v568_vals, moe_cache_mib=0)
    cfg_orphan = qt_launcher.expert_cfg_from_values(base, orphan_vals)
    assert cfg_orphan.moe_cache_host_mib == 0
    assert cfg_orphan.moe_cache_cpu_share == 0.0


def test_gui_expert_panel_shows_unavailable_state_for_unsupported_binary(
    tmp_path: Path,
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt_widgets = pytest.importorskip("PyQt6.QtWidgets")
    qt_launcher = pytest.importorskip("qt_launcher")
    _app = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])

    assert "q2_1" in qt_launcher.ExpertPanel._KV_QUANT_OPTIONS
    assert "q2_0m" in qt_launcher.ExpertPanel._KV_QUANT_OPTIONS

    panel = qt_launcher.ExpertPanel()
    model = _make_moe_model(tmp_path)
    system = _make_system(backend="Vulkan", vram_gb=16.0, ram_gb=64.0)
    profile = match_profile(model.name, load_profiles(ROOT / "settings"))
    cfg = tuner.compute_config(model, system, profile)

    mainline_caps = tuner.parse_runtime_capabilities_from_help(
        _HELP_MAINLINE_B12835, build_number=12835
    )
    nvme = StorageInfo(tier="nvme", mount_point="I:\\", free_gb=500.0, total_gb=4000.0)
    panel.configure_for_model(
        cfg=cfg,
        system=system,
        native_ctx=model.native_context,
        profile_max=profile.max_context,
        recompute_cb=lambda _o: cfg,
        runtime_caps=mainline_caps,
        storage_info=nvme,
    )
    # Mainline b12835: GPU cache enabled, SSD host cache explicitly unavailable!
    assert panel._sp_moe_cache_mib.isEnabled()
    assert panel._sp_moe_cache_cpu_share.isEnabled()
    assert not panel._chk_moe_cache_host.isEnabled()
    assert not panel._sp_moe_cache_host_mib.isEnabled()
    assert "unavailable" in panel._lbl_moe_cache_status.text().lower()

    # Switching to simulated PR #33248 build unlocks SSD host cache!
    pr_caps = tuner.parse_runtime_capabilities_from_help(
        _HELP_EXPERIMENTAL_PR_Q2_1_AND_MOE_HOST, build_number=12900
    )
    panel.update_runtime_capabilities(pr_caps, nvme)
    assert panel._chk_moe_cache_host.isEnabled()
    assert "supported" in panel._lbl_moe_cache_status.text().lower()
    panel.close()


def test_exact_scanned_oversized_moe_rescued_only_when_ssd_host_cache_activates(
    tmp_path: Path,
) -> None:
    """An oversized MoE with exact scanned expert spans (> RAM) must not fail in
    _decide_moe_offload when SSD-backed host cache (PR #33248) is enabled on NVMe,
    and MUST still fail closed with MemoryError if host cache cannot activate (e.g. HDD)."""
    exp_caps = tuner.parse_runtime_capabilities_from_help(
        _HELP_EXPERIMENTAL_PR_Q2_1_AND_MOE_HOST, build_number=12900
    )
    low_vram = performance_target.resolve_performance_target(cli_choice="low_vram")
    profile = ModelProfile(display_name="moe", max_context=65536)
    n_layers = 48
    # 96 GB MoE: ~88 GB experts across 48 layers + ~8 GB shared/embed, on 16 GB VRAM / 32 GB RAM.
    expert_spans = [int((88.0 / n_layers) * (1024**3))] * n_layers
    model = _make_moe_model(
        tmp_path, name="Giant-MoE-96GB-Q4_K_M", size_gb=96.0, n_layers=n_layers
    )
    model.metadata["__moe_expert_bytes_by_layer__"] = expert_spans
    model.metadata["__exact_moe_placement__"] = True
    system = _make_system(backend="Vulkan", vram_gb=16.0, ram_gb=32.0)

    nvme = StorageInfo(tier="nvme", mount_point="I:\\", free_gb=500.0, total_gb=4000.0)
    cfg = tuner.compute_config(
        model,
        system,
        profile,
        perf_target=low_vram,
        runtime_capabilities=exp_caps,
        storage_info=nvme,
        moe_cache_auto=True,
        moe_cache_host_enabled=True,
    )
    assert cfg.moe_cache_mib > 0
    assert cfg.moe_cache_host_mib > 0
    assert cfg.moe_disk_backed_gb > 80.0
    assert cfg.estimated_model_ram_gb < 2.0

    # On HDD (auto host cache cannot activate): MUST still raise MemoryError!
    hdd = StorageInfo(tier="hdd", mount_point="D:\\", free_gb=5000.0, total_gb=10000.0)
    with pytest.raises(MemoryError):
        tuner.compute_config(
            model,
            system,
            profile,
            perf_target=low_vram,
            runtime_capabilities=exp_caps,
            storage_info=hdd,
            moe_cache_auto=True,
            moe_cache_host_enabled=True,
        )


def test_cli_parses_moe_cache_and_experimental_q2_flags() -> None:
    import auto_tuner

    args = auto_tuner._parse_args(
        [
            "--model",
            "dummy",
            "--dry-run",
            "--moe-cache-auto",
            "--moe-cache-mib",
            "4096",
            "--moe-cache-host-enable",
            "--moe-cache-host-mib",
            "8192",
            "--moe-cache-cpu-share",
            "0.25",
            "--experimental-q2-kv",
            "--cache-type-k",
            "q4_0",
            "--cache-type-v",
            "q2_1",
        ]
    )
    assert args.moe_cache_auto is True
    assert args.moe_cache_mib == 4096
    assert args.moe_cache_host_enable is True
    assert args.moe_cache_host_mib == 8192
    assert args.moe_cache_cpu_share == pytest.approx(0.25)
    assert args.experimental_q2_kv is True
    assert args.cache_type_k == "q4_0"
    assert args.cache_type_v == "q2_1"
