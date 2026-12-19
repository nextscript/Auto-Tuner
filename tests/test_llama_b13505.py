"""Regression tests for llama.cpp b13505 compatibility, NemoChonk, Muse Glimmer 1.5, Bienenelfe-Mini, Matilda Quokka 1, and Kimi K3.1."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

import scanner
from settings_loader import load_profiles, match_profile
from test_llama_b13435 import _dual_rdna4_system
from test_smoke import _fake_model_md
import tuner


ROOT = Path(__file__).resolve().parent.parent
SETTINGS_DIR = ROOT / "settings"


def _make_dummy_binary(
    tmp_path: Path,
    name: str,
    build: int,
    extra_markers: bytes = b"",
) -> Path:
    binary = tmp_path / name
    # Include build marker so probe_binary_build_number + _runtime_has_required_markers work offline.
    payload = (
        f"version: 1.2.0-dev (build {build}, commit deadbeef0)\n".encode("ascii")
        + extra_markers
    )
    binary.write_bytes(payload)
    try:
        os.chmod(binary, 0o755)
    except OSError:
        pass
    return binary


def _b13505_caps() -> tuner.RuntimeCapabilities:
    return tuner.parse_runtime_capabilities_from_help(
        "-m, --model FNAME          model path\n"
        "-c, --ctx-size N           context size\n"
        "-ctk, --cache-type-k TYPE  KV cache data type for K (allowed values: f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1, f8_e4m3)\n"
        "-ctv, --cache-type-v TYPE  KV cache data type for V (allowed values: f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1, f8_e4m3)\n"
        "--moe-cache-mib N          GPU cache size in MiB\n"
        "--moe-cache-cpu-share F    CPU share\n"
        "--moe-cache-fit            pick MoE cache arguments\n"
        "--kv-unified-preempt       preempt request when unified KV cache is full\n"
        "--no-kv-unified-preempt    disable unified KV preemption\n"
        "--spec-draft-n-ubatch N    draft ubatch\n"
        "-cdisk, --cache-disk PATH  persistent disk prompt cache\n",
        binary_path="b13505-llama-server",
        build_number=13505,
        commit="918ce9594",
    )


def _nemochonk_nano_metadata() -> dict:
    # Exact 41-layer layout from NemoChonk-Nano-95B-A7B-Preview (8 trunk MQA/DSA + 32 GDP + 1 MTP).
    kv_heads = [
        0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0,
        0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1,
    ]
    return {
        "general.architecture": "nemochonk",
        "nemochonk.block_count": 41,
        "nemochonk.context_length": 1048576,
        "nemochonk.embedding_length": 3072,
        "nemochonk.attention.head_count": 16,
        "nemochonk.attention.head_count_kv": kv_heads,
        "nemochonk.attention.key_length": 256,
        "nemochonk.attention.value_length": 256,
        "nemochonk.attention.indexer.head_count": 4,
        "nemochonk.attention.indexer.key_length": 128,
        "nemochonk.attention.indexer.top_k": 2048,
        "nemochonk.nextn_predict_layers": 1,
        "nemochonk.expert_count": 512,
        "nemochonk.expert_used_count": 10,
        "nemochonk.expert_shared_count": 1,
        "nemochonk.moe_latent_size": 768,
        "nemochonk.hyper_connection.count": 3,
        "nemochonk.ssm.conv_kernel": 4,
        "nemochonk.ssm.group_count": 24,
        "nemochonk.ssm.state_size": 128,
        "nemochonk.ssm.time_step_rank": 24,
        "nemochonk.ssm.inner_size": 1536,
    }


def test_b13505_flag_manifest_and_kv_unified_preempt_capability() -> None:
    doc_new = json.loads(
        (ROOT / "docs" / "llama-b13505-server-flags.json").read_text(encoding="utf-8")
    )
    doc_old = json.loads(
        (ROOT / "docs" / "llama-b13435-server-flags.json").read_text(encoding="utf-8")
    )
    assert doc_new["tag"] == "b13505"
    assert doc_new["commit"] == "918ce9594"
    assert sorted(set(doc_new["flags"]) - set(doc_old["flags"])) == [
        "--kv-unified-preempt",
        "--no-kv-unified-preempt",
    ]
    assert set(doc_old["flags"]) - set(doc_new["flags"]) == set()

    caps = _b13505_caps()
    assert caps.supports_kv_unified_preempt is True
    assert caps.supports_moe_cache_fit is True

    caps_old = tuner.parse_runtime_capabilities_from_help(
        "-m, --model FNAME\n--moe-cache-mib N\n--moe-cache-fit\n",
        build_number=13435,
    )
    assert caps_old.supports_kv_unified_preempt is False


def test_nemochonk_profile_build_gates_and_exact_kv_ssm_math(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profiles = load_profiles(SETTINGS_DIR)
    for model_name in (
        "NemoChonk-Nano-95B-A7B-Preview-UD-IQ3_XXS",
        "NemoChonk-Flash-422B-A24B-Preview-Q4_K_M",
    ):
        prof = match_profile(model_name, profiles, arch="nemochonk")
        assert "NemoChonk" in prof.display_name
        assert prof.min_llama_build == 13444
        assert prof.max_context == 1048576
        assert prof.sampling["chat"]["temperature"] == pytest.approx(1.0)
        assert prof.sampling["chat"]["top_p"] == pytest.approx(1.0)
        assert prof.sampling["chat"]["min_p"] == pytest.approx(0.005)
        assert "--jinja" in prof.extra_args

    assert tuner._ARCH_MIN_BUILD["nemochonk"] == (13444, "PR #35028")
    assert "nemochonk" in tuner._KNOWN_MOE_ARCHS
    assert "nemochonk" in scanner._HYBRID_ARCHS

    md = _nemochonk_nano_metadata()
    # 9 attention layers (8 trunk + 1 MTP), 32 GDP recurrent layers.
    assert scanner.metadata_attention_layer_count(md) == 9
    rs_mib = tuner.recurrent_state_gb_from_metadata(md, n_parallel=1, snapshot_count=0) * 1024.0
    # 32 * ((4-1) * 24 * (128 + 3*(128+64)) + 128*128*24) * 4 / 1024^2 = 54.1875 MiB
    assert rs_mib == pytest.approx(54.1875, abs=0.05)

    kv_k, kv_v = tuner.kv_per_token_parts_mb_from_metadata(md)
    # K includes MQA K (256) + DSA indexer K (128) = 384; V is MQA V (256).
    expected_k = 9 * (256 + 128) * 2 / (1024.0 * 1024.0)
    expected_v = 9 * 256 * 2 / (1024.0 * 1024.0)
    assert kv_k == pytest.approx(expected_k, rel=1e-4)
    assert kv_v == pytest.approx(expected_v, rel=1e-4)

    # Build floor gates: base b13444 (trunk-only), embedded MTP b13448.
    model = _fake_model_md(
        tmp_path,
        "NemoChonk-Nano-95B-A7B-Preview-UD-IQ3_XXS",
        38.0,
        {**md, "__mtp_scan__": "absent"},
    )
    model_mtp = _fake_model_md(
        tmp_path,
        "NemoChonk-Nano-95B-A7B-Preview-MTP",
        40.0,
        {**md, "__mtp_scan__": "found"},
    )

    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _b: 13435)
    assert "b13444+" in tuner._metadata_build_floor_reason(model, "fake")

    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _b: 13445)
    assert tuner._metadata_build_floor_reason(model, "fake") == ""
    assert "b13448+" in tuner._metadata_build_floor_reason(model_mtp, "fake")

    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _b: 13505)
    assert tuner._metadata_build_floor_reason(model_mtp, "fake") == ""

    # External same-arch MTP sidecar emits --spec-type draft-mtp + --spec-draft-n-ubatch 64.
    mtp_md = {
        **md,
        "__mtp_scan__": "found",
        "__tensor_scan_complete__": True,
        "__min_block_index__": 40,
        "__max_block_index__": 40,
    }
    mtp_draft = _fake_model_md(
        tmp_path, "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0", 3.29, mtp_md
    )
    assert mtp_draft.is_standalone_drafter is True
    sys_info = _dual_rdna4_system(backend="ROCm")
    prof = match_profile(model.name, profiles, arch="nemochonk")
    cfg = tuner.compute_config(
        model, sys_info, prof, draft_model=mtp_draft, runtime_capabilities=_b13505_caps()
    )
    cmd = tuner.build_command(model, cfg, prof, draft_model=mtp_draft)
    assert "--spec-type" in cmd
    assert "draft-mtp" in cmd[cmd.index("--spec-type") + 1]
    assert "--spec-draft-n-ubatch" in cmd
    assert cmd[cmd.index("--spec-draft-n-ubatch") + 1] == "64"


def test_muse_glimmer_1_5_profile_and_projector_build_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profiles = load_profiles(SETTINGS_DIR)
    p15 = match_profile("Muse-Glimmer-1.5-30B-UD-Q5_K_XL", profiles, arch="muse-glimmer")
    p10 = match_profile("Muse-Glimmer-30B-UD-Q5_K_XL", profiles, arch="muse-glimmer")

    assert "1.5" in p15.display_name
    assert p15.max_context == 1048576
    assert p15.draft_max == 15
    assert "--jinja" in p15.extra_args
    assert "--reasoning-preserve" in p15.extra_args
    assert p15.sampling["chat"]["temperature"] == pytest.approx(1.0)
    assert p15.sampling["chat"]["top_p"] == pytest.approx(0.95)
    assert p15.sampling["chat"]["top_k"] == 64

    assert "1.5" not in p10.display_name
    assert p10.max_context == 131072

    assert tuner._MMPROJ_PROJECTOR_MIN_BUILD["muse-glimmer-1.5"] == (13489, "PR #35153")

    model = _fake_model_md(
        tmp_path,
        "Muse-Glimmer-1.5-30B-UD-Q5_K_XL",
        20.28,
        {
            "general.architecture": "muse-glimmer",
            "muse-glimmer.block_count": 52,
            "muse-glimmer.context_length": 1048576,
            "muse-glimmer.embedding_length": 6656,
            "muse-glimmer.attention.head_count": 32,
            "muse-glimmer.attention.head_count_kv": 2,
            "muse-glimmer.attention.key_length": 128,
            "muse-glimmer.attention.value_length": 128,
            "muse-glimmer.attention.sliding_window": 2048,
            "muse-glimmer.attention.sliding_window_pattern": [True, True, True, False] * 13,
        },
    )
    mmproj = tmp_path / "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"
    mmproj.write_bytes(b"GGUF" + b"\x00" * 64)
    model.mmproj = mmproj

    monkeypatch.setattr(tuner, "_mmproj_projector_type", lambda _m: "muse-glimmer-1.5")
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _b: 13435)
    assert "b13489+" in tuner._metadata_build_floor_reason(model, "fake")

    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _b: 13505)
    assert tuner._metadata_build_floor_reason(model, "fake") == ""


def test_bienenelfe_mini_profile_runs_on_mainline_without_kolibri11_fork(
    tmp_path: Path,
) -> None:
    profiles = load_profiles(SETTINGS_DIR)
    p_mini = match_profile("Bienenelfe-Mini-Q6_K", profiles, arch="bienenelfe1")
    p_big = match_profile("Bienenelfe-1.1-Q4_K_M", profiles, arch="bienenelfe1")

    assert "Bienenelfe-Mini" in p_mini.display_name
    assert p_mini.min_llama_build == 13172
    assert p_mini.max_context == 262144
    assert p_mini.sampling["chat"]["temperature"] == pytest.approx(1.0)
    assert p_mini.sampling["chat"]["top_p"] == pytest.approx(0.99)
    assert p_mini.sampling["chat"]["top_k"] == 128
    assert "Bienenelfe 1 / 1.1" in p_big.display_name

    mini_model = _fake_model_md(
        tmp_path,
        "Bienenelfe-Mini-Q6_K",
        10.03,
        {
            "general.architecture": "bienenelfe1",
            "bienenelfe1.block_count": 50,
            "bienenelfe1.context_length": 262144,
            "bienenelfe1.embedding_length": 1024,
            "bienenelfe1.attention.head_count": 20,
            "bienenelfe1.attention.head_count_kv": 2,
            "bienenelfe1.attention.key_length": 128,
            "bienenelfe1.attention.value_length": 128,
            "bienenelfe1.expert_count": 384,
            "bienenelfe1.expert_used_count": 6,
            "bienenelfe1.attention.sliding_window": 513,
            "bienenelfe1.attention.sliding_window_pattern": [True, True, True, True, False] * 10,
        },
    )
    assert tuner.is_kolibri11_model(mini_model) is False


def test_matilda_quokka_profile_and_kimi_k31_preserved_thinking(tmp_path: Path) -> None:
    profiles = load_profiles(SETTINGS_DIR)

    p_quokka = match_profile("Matilda-Quokka-1-40B-Q4_K_M", profiles, arch="quokka")
    assert "Matilda Quokka 1" in p_quokka.display_name
    assert "quokka" in p_quokka.required_runtime_markers
    assert p_quokka.max_context == 262144
    assert p_quokka.sampling["chat"]["temperature"] == pytest.approx(1.0)
    assert p_quokka.sampling["chat"]["top_p"] == pytest.approx(0.95)
    assert p_quokka.sampling["chat"]["top_k"] == 20
    assert "--jinja" in p_quokka.extra_args
    assert "--reasoning-preserve" in p_quokka.extra_args
    assert "quokka" in scanner._HYBRID_ARCHS

    stock_bin = _make_dummy_binary(tmp_path, "stock-llama-server", 13505)
    patched_bin = _make_dummy_binary(
        tmp_path, "quokka-llama-server", 13085, extra_markers=b"\x00quokka\x00"
    )
    assert tuner._runtime_has_required_markers(str(stock_bin), p_quokka.required_runtime_markers) is False
    assert tuner._runtime_has_required_markers(str(patched_bin), p_quokka.required_runtime_markers) is True

    for kimi_name in ("Kimi-K3.1-Pro-Q4_K_M", "Matilda-K3.1-Pro-Q4_K_M"):
        p_kimi = match_profile(kimi_name, profiles, arch="kimi-k31")
        assert "Kimi K3.1" in p_kimi.display_name
        assert "--jinja" in p_kimi.extra_args
        assert "--reasoning-preserve" in p_kimi.extra_args


def test_verified_upstream_blocker_guards_at_b13505() -> None:
    assert tuner._QWEN4_HIP_DISABLE_GRAPHS_VERIFIED_BUILD >= 13505
    assert tuner._QWEN4EXP_MTP_HEAD_VERIFIED_BUILD >= 13505
    assert tuner._DFLASH_TARGET_HIDDEN_SIZE_VERIFIED_BUILD >= 13505
