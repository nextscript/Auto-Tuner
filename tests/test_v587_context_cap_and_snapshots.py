"""Regression tests for v5.8.7: profile auto-context capping & Expert snapshot replay."""

from __future__ import annotations

from pathlib import Path

import pytest

import hardware
import qt_launcher
import scanner
import tuner
from settings_loader import ModelProfile, load_profiles, match_profile

ROOT = Path(__file__).resolve().parent.parent
SETTINGS_DIR = ROOT / "settings"


def _dual_rdna4_system(backend: str = "Vulkan") -> hardware.SystemInfo:
    return hardware.SystemInfo(
        os_name="Windows 11",
        cpu_name="Intel Core Ultra 9 285K",
        cpu_cores_physical=24,
        cpu_cores_logical=24,
        total_ram_gb=48.0,
        free_ram_gb=36.0,
        gpus=[
            hardware.GPUInfo(
                index=0,
                name="AMD Radeon AI PRO R9700",
                vendor="amd",
                total_vram_mb=32624,
                free_vram_mb=31500,
                runtime_backend=backend,
                runtime_device=f"{backend}0",
            ),
            hardware.GPUInfo(
                index=1,
                name="AMD Radeon RX 9070 XT",
                vendor="amd",
                total_vram_mb=16304,
                free_vram_mb=15500,
                runtime_backend=backend,
                runtime_device=f"{backend}1",
            ),
        ],
    )


def _edama_model(tmp_path: Path) -> scanner.ModelEntry:
    ffn = [
        0, 1856, 0, 1856, 0, 0, 1856, 0, 1856, 0, 1856, 0, 0, 1856,
        0, 1856, 0, 1856, 0, 0, 1856, 0, 1856, 0, 1856, 0, 0, 1856,
        0, 1856, 0, 1856, 0, 0, 1856, 0, 1856, 0, 1856, 0, 1856, 0,
        0, 1856, 0, 1856, 0, 1856, 0, 1856, 0, 1856,
    ]
    kv_heads = [0] * 52
    for idx in (5, 12, 19, 26, 33, 42):
        kv_heads[idx] = 2
    md = {
        "general.architecture": "nemotron_h_moe",
        "general.name": "Edama Petit 0.1 31b A3B",
        "general.organization": "Third Intelligence",
        "nemotron_h_moe.block_count": 52,
        "nemotron_h_moe.context_length": 262144,
        "nemotron_h_moe.embedding_length": 2688,
        "nemotron_h_moe.feed_forward_length": ffn,
        "nemotron_h_moe.attention.head_count": 32,
        "nemotron_h_moe.attention.head_count_kv": kv_heads,
        "nemotron_h_moe.attention.key_length": 128,
        "nemotron_h_moe.attention.value_length": 128,
        "nemotron_h_moe.expert_count": 128,
        "nemotron_h_moe.expert_used_count": 6,
        "nemotron_h_moe.expert_shared_count": 1,
        "nemotron_h_moe.expert_feed_forward_length": 1856,
        "nemotron_h_moe.expert_shared_feed_forward_length": 3712,
        "nemotron_h_moe.ssm.conv_kernel": 4,
        "nemotron_h_moe.ssm.state_size": 128,
        "nemotron_h_moe.ssm.group_count": 8,
        "nemotron_h_moe.ssm.inner_size": 4096,
        "nemotron_h_moe.ssm.time_step_rank": 64,
        "nemotron_h_moe.vocab_size": 65280,
    }
    path = tmp_path / "edama-petit-0.1-31b-a3b-Q8_0.gguf"
    path.write_bytes(b"GGUF")
    return scanner.ModelEntry(
        path=path,
        name="edama-petit-0.1-31b-a3b-Q8_0",
        group="third intelligence",
        size_bytes=33_204_663_744,
        metadata=md,
    )


@pytest.mark.parametrize(
    "source_file,expected_max",
    [
        ("edama-petit.yaml", 65536),
        ("mage-vl.yaml", 32768),
        ("nemotron-3-nano-omni.yaml", 262144),
        ("dots-ocr.yaml", 32768),
        ("glm-ocr.yaml", 16384),
    ],
)
def test_validated_window_profiles_opt_into_cap_auto_context(
    source_file: str, expected_max: int
) -> None:
    profiles = load_profiles(SETTINGS_DIR)
    prof = next(p for p in profiles if p.source_file == source_file)
    assert prof.cap_auto_context is True
    assert prof.max_context == expected_max

    default_prof = next(p for p in profiles if p.source_file == "_default.yaml")
    assert default_prof.cap_auto_context is False


def test_edama_petit_auto_mode_caps_at_64k_while_allowing_manual_override(
    tmp_path: Path,
) -> None:
    profiles = load_profiles(SETTINGS_DIR)
    model = _edama_model(tmp_path)
    prof = match_profile(model.name, profiles, arch="nemotron_h_moe")
    sys_info = _dual_rdna4_system("Vulkan")

    # Auto mode MUST honor edama-petit.yaml's validated 65,536 window
    # instead of silently booting at the GGUF's unvalidated 262,144 ceiling.
    auto_cfg = tuner.compute_config(model, sys_info, prof)
    assert auto_cfg.ctx == 65536
    assert auto_cfg.batch == 1024
    assert auto_cfg.ubatch == 1024

    # Explicit manual user_ctx overrides may still request up to native 262,144.
    manual_131k = tuner.compute_config(model, sys_info, prof, user_ctx=131072)
    assert manual_131k.ctx == 131072

    manual_262k = tuner.compute_config(model, sys_info, prof, user_ctx=262144)
    assert manual_262k.ctx == 262144


def test_uncapped_profile_preserves_full_native_context(tmp_path: Path) -> None:
    path = tmp_path / "generic-131k-Q8_0.gguf"
    path.write_bytes(b"GGUF")
    md = {
        "general.architecture": "llama",
        "llama.block_count": 32,
        "llama.context_length": 131072,
        "llama.embedding_length": 4096,
        "llama.attention.head_count": 32,
        "llama.attention.head_count_kv": 8,
    }
    model = scanner.ModelEntry(
        path=path,
        name="generic-131k-Q8_0",
        group=".",
        size_bytes=8 * (1024**3),
        metadata=md,
    )
    prof = ModelProfile(display_name="Default", max_context=8192, cap_auto_context=False)
    sys_info = _dual_rdna4_system("Vulkan")

    cfg = tuner.compute_config(model, sys_info, prof)
    assert cfg.ctx == 131072


def test_snapshot_edited_noncascading_prevents_stale_moe_batch_bleed(
    tmp_path: Path,
) -> None:
    profiles = load_profiles(SETTINGS_DIR)
    model = _edama_model(tmp_path)
    prof = match_profile(model.name, profiles, arch="nemotron_h_moe")
    sys_info = _dual_rdna4_system("ROCm")

    fresh_full_gpu = tuner.compute_config(model, sys_info, prof, user_ctx=65536)
    assert fresh_full_gpu.batch == 1024
    assert fresh_full_gpu.ubatch == 1024
    orig_threads = fresh_full_gpu.threads
    orig_batch_threads = fresh_full_gpu.batch_threads
    orig_load_mode = fresh_full_gpu.load_mode

    # Snapshot recorded while temporarily pinned to a single 16 GB card
    # (n_cpu_moe=33 -> auto-derived batch=4096, ubatch=4096, batch_threads=24),
    # with only user_ctx pinned and NO manual non-cascading edits.
    stale_auto_snap = {
        "mode": "auto",
        "pins": {"user_ctx": 65536},
        "noncascading_edits": [],
        "values": {
            "ctx": 65536,
            "threads": 8,
            "batch_threads": 24,
            "batch": 4096,
            "ubatch": 4096,
            "load_mode": "auto",
            "temperature": 1.0,
            "top_k": 20,
            "top_p": 0.95,
            "min_p": 0.0,
            "repeat_penalty": 1.0,
            "presence_penalty": 0.0,
        },
    }

    edited = qt_launcher._snapshot_edited_noncascading(stale_auto_snap)
    assert edited == set()
    replayed = qt_launcher.apply_expert_values(
        fresh_full_gpu,
        stale_auto_snap["values"],
        edited_noncascading=edited,
    )
    assert replayed.batch == 1024
    assert replayed.ubatch == 1024
    assert replayed.threads == orig_threads
    assert replayed.batch_threads == orig_batch_threads
    assert replayed.load_mode == orig_load_mode


def test_snapshot_edited_noncascading_honors_explicit_edits_and_legacy_perform(
    tmp_path: Path,
) -> None:
    profiles = load_profiles(SETTINGS_DIR)
    model = _edama_model(tmp_path)
    prof = match_profile(model.name, profiles, arch="nemotron_h_moe")
    sys_info = _dual_rdna4_system("Vulkan")

    # 1. Explicit edit to batch only -> applies batch, leaves ubatch auto-computed.
    cfg1 = tuner.compute_config(model, sys_info, prof)
    snap_explicit = {
        "mode": "auto",
        "pins": {},
        "noncascading_edits": ["batch"],
        "values": {"batch": 2048, "ubatch": 4096, "threads": 6},
    }
    edited1 = qt_launcher._snapshot_edited_noncascading(snap_explicit)
    assert edited1 == {"batch"}
    out1 = qt_launcher.apply_expert_values(
        cfg1, snap_explicit["values"], edited_noncascading=edited1
    )
    assert out1.batch == 2048
    assert out1.ubatch == 1024  # auto value preserved

    # 2. Legacy / measured 'perform' snapshot without 'noncascading_edits' key ->
    #    returns None so all measured values still apply verbatim.
    cfg2 = tuner.compute_config(model, sys_info, prof)
    snap_perform = {
        "mode": "auto",
        "source": "measured-throughput",
        "pins": {},
        "values": {"batch": 2048, "ubatch": 512, "threads": 10, "batch_threads": 20},
    }
    assert qt_launcher._snapshot_edited_noncascading(snap_perform) is None
    out2 = qt_launcher.apply_expert_values(
        cfg2,
        snap_perform["values"],
        edited_noncascading=qt_launcher._snapshot_edited_noncascading(snap_perform),
    )
    assert out2.batch == 2048
    assert out2.ubatch == 512
    assert out2.threads == 10
    assert out2.batch_threads == 20
