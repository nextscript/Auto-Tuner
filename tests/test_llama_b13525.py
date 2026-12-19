"""Regression tests for llama.cpp b13525 compatibility, NemoChonk rs_replay (PR #35206), and blocker guards."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from settings_loader import load_profiles, match_profile
from test_llama_b13435 import _dual_rdna4_system
from test_llama_b13505 import _b13505_caps, _nemochonk_nano_metadata
from test_smoke import _fake_model_md
import tuner


ROOT = Path(__file__).resolve().parent.parent
SETTINGS_DIR = ROOT / "settings"


def _caps_for_build(build: int, commit: str = "a902b6a89") -> tuner.RuntimeCapabilities:
    base = _b13505_caps()
    return tuner.RuntimeCapabilities(
        probed=base.probed,
        binary_path=f"b{build}-llama-server",
        build_number=build,
        commit=commit,
        supported_flags=base.supported_flags,
        supported_kv_types=base.supported_kv_types,
        supported_draft_kv_types=base.supported_draft_kv_types,
        supports_moe_cache_mib=base.supports_moe_cache_mib,
        supports_moe_cache_host_mib=base.supports_moe_cache_host_mib,
        supports_moe_cache_cpu_share=base.supports_moe_cache_cpu_share,
        supports_moe_cache_fit=base.supports_moe_cache_fit,
        supports_kv_unified_preempt=base.supports_kv_unified_preempt,
        supports_override_kv=base.supports_override_kv,
        supports_reasoning_budget=base.supports_reasoning_budget,
        supports_reasoning_budget_message=base.supports_reasoning_budget_message,
        supports_reasoning_budget_min=base.supports_reasoning_budget_min,
        supports_yarn_attn_factor=base.supports_yarn_attn_factor,
        supports_cache_disk=base.supports_cache_disk,
    )


def test_b13525_flag_manifest_parity_with_b13505() -> None:
    doc_new = json.loads(
        (ROOT / "docs" / "llama-b13525-server-flags.json").read_text(encoding="utf-8")
    )
    doc_old = json.loads(
        (ROOT / "docs" / "llama-b13505-server-flags.json").read_text(encoding="utf-8")
    )

    assert doc_new["tag"] == "b13525"
    assert doc_new["commit"] == "a902b6a89"
    assert len(doc_new["flags"]) == 435
    assert doc_new["flags"] == doc_old["flags"]
    assert (
        doc_new["binaries"]["vulkan"]["help_sha256"]
        == doc_new["binaries"]["hip"]["help_sha256"]
        == doc_old["binaries"]["vulkan"]["help_sha256"]
    )


def test_nemochonk_rs_replay_enabled_from_b13518(tmp_path: Path) -> None:
    """PR #35206 (b13518) enables rs_replay for nemochonk, avoiding (1+draft_max) state duplication."""
    md = _nemochonk_nano_metadata()
    full_rs_mib = (
        tuner.recurrent_state_gb_from_metadata(
            md, n_parallel=4, snapshot_count=3, rs_replay=False
        )
        * 1024.0
    )
    replay_rs_mib = (
        tuner.recurrent_state_gb_from_metadata(
            md, n_parallel=4, snapshot_count=3, rs_replay=True
        )
        * 1024.0
    )
    # 4 parallel slots * 54.1875 MiB = 216.75 MiB with rs_replay vs 4x (867.0 MiB) without.
    assert replay_rs_mib == pytest.approx(216.75, abs=0.1)
    assert full_rs_mib == pytest.approx(867.0, abs=0.2)

    profiles = load_profiles(SETTINGS_DIR)
    model = _fake_model_md(
        tmp_path,
        "NemoChonk-Nano-95B-A7B-Preview-UD-IQ3_XXS",
        38.0,
        {**md, "__mtp_scan__": "found"},
    )
    prof = match_profile(model.name, profiles, arch="nemochonk")
    sys_info = _dual_rdna4_system(backend="Vulkan")

    cfg_old = tuner.compute_config(
        model,
        sys_info,
        prof,
        user_ctx=16384,
        force_n_parallel=4,
        runtime_capabilities=_caps_for_build(13517, commit="075e6c75d"),
    )
    cfg_new = tuner.compute_config(
        model,
        sys_info,
        prof,
        user_ctx=16384,
        force_n_parallel=4,
        runtime_capabilities=_caps_for_build(13518, commit="67c5ad3dd"),
    )
    cfg_latest = tuner.compute_config(
        model,
        sys_info,
        prof,
        user_ctx=16384,
        force_n_parallel=4,
        runtime_capabilities=_caps_for_build(13525, commit="a902b6a89"),
    )

    old_rs_mib = (cfg_old.recurrent_state_vram_gb + cfg_old.recurrent_state_ram_gb) * 1024.0
    new_rs_mib = (cfg_new.recurrent_state_vram_gb + cfg_new.recurrent_state_ram_gb) * 1024.0
    latest_rs_mib = (
        cfg_latest.recurrent_state_vram_gb + cfg_latest.recurrent_state_ram_gb
    ) * 1024.0

    # b13518+ budgets 216.75 MiB (rs_replay) vs 867.0 MiB on b13517 (np=4, draft_max=3).
    assert old_rs_mib == pytest.approx(867.0, abs=0.5)
    assert new_rs_mib == pytest.approx(216.75, abs=0.5)
    assert latest_rs_mib == pytest.approx(new_rs_mib, abs=0.1)


def test_verified_upstream_blocker_guards_at_b13525() -> None:
    assert tuner._QWEN4_HIP_DISABLE_GRAPHS_VERIFIED_BUILD >= 13525
    assert tuner._QWEN4EXP_MTP_HEAD_VERIFIED_BUILD >= 13525
    assert tuner._DFLASH_TARGET_HIDDEN_SIZE_VERIFIED_BUILD >= 13525
