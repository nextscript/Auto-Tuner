"""Regression tests for llama.cpp b13265 compatibility and parallel KV/UI fixes."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from control_api import ControlApiServer, ControlRequest
from hardware import GPUInfo, SystemInfo
from settings_loader import ModelProfile, load_profiles, match_profile
from test_smoke import _fake_model_md
import tuner


ROOT = Path(__file__).resolve().parent.parent
SETTINGS_DIR = ROOT / "settings"


def _system_dual_rdna4() -> SystemInfo:
    return SystemInfo(
        os_name="Windows",
        cpu_name="Core Ultra 9 285K",
        cpu_cores_physical=24,
        cpu_cores_logical=24,
        total_ram_gb=128.0,
        free_ram_gb=96.0,
        gpus=[
            GPUInfo(
                index=0,
                name="Radeon AI PRO R9700",
                vendor="amd",
                total_vram_mb=32768,
                free_vram_mb=31000,
                hip_index=0,
                runtime_backend="Vulkan",
                runtime_device="Vulkan0",
            ),
            GPUInfo(
                index=1,
                name="Radeon RX 9070 XT",
                vendor="amd",
                total_vram_mb=16384,
                free_vram_mb=15500,
                hip_index=1,
                runtime_backend="Vulkan",
                runtime_device="Vulkan1",
            ),
        ],
    )


def test_b13265_flag_registry_build_gates_and_profiles(tmp_path) -> None:
    assert "--service-sock" in tuner._ARG_FLAGS_WITH_VALUES
    assert any(
        "--chat-input-special" in g and "--no-chat-input-special" in g
        for g in tuner._MERGE_ALIAS_GROUPS
    )
    assert any(
        "--kv-unified" in g and "--no-kv-unified" in g
        for g in tuner._MERGE_ALIAS_GROUPS
    )

    assert tuner._ARCH_MIN_BUILD["bienenelfe1"][0] == 13172
    assert tuner._ARCH_MIN_BUILD["cohere_asr_v2"][0] == 13189
    assert tuner._MMPROJ_PROJECTOR_MIN_BUILD["cohere_asr_v2"][0] == 13189
    assert tuner._DECISION_TYPE_MIN_BUILD["nvidia-nemotron-decision"][0] == 13205
    assert tuner._TOKENIZER_PRE_MIN_BUILD["bilge"][0] == 13192

    flags_doc = json.loads(
        (ROOT / "docs" / "llama-b13265-server-flags.json").read_text(encoding="utf-8")
    )
    assert flags_doc["tag"] == "b13265"
    assert "--service-sock" in flags_doc["flags"]
    assert "--chat-input-special" in flags_doc["flags"]

    profiles = load_profiles(SETTINGS_DIR)
    bienen_prof = match_profile("opaque-bienenelfe", profiles, "bienenelfe1")
    cohere_prof = match_profile("cohere-transcribe-03-2026-Q8_0", profiles, "cohere_asr_v2")
    phonon_prof = match_profile("Phonon-Q8_0", profiles, "pockettts")
    assert bienen_prof.source_file == "bienenelfe.yaml"
    assert cohere_prof.source_file == "cohere-transcribe-2.yaml"
    assert phonon_prof.source_file == "phonon.yaml"


def test_spark25_dspark_fc_norm_draft_gate(tmp_path, monkeypatch) -> None:
    d_path = tmp_path / "Spark-2.5-DSpark.gguf"
    d_path.write_bytes(b"GGUF")
    draft = tuner.ModelEntry(
        path=d_path,
        name="Spark-2.5-DSpark",
        group="Spark",
        size_bytes=500 * 1024**2,
        metadata={
            "general.architecture": "dflash",
            "dflash.embedding_length": 2048,
            "__root_tensors__": ["fc_norm.weight"],
        },
    )
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _b: 13171)
    ok_old, msg_old, _ = tuner.check_draft_model_build(draft, "old-server")
    assert not ok_old and "13178" in msg_old and "fc_norm" in msg_old

    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _b: 13265)
    ok_new, _, _ = tuner.check_draft_model_build(draft, "new-server")
    assert ok_new


def test_parallel_context_semantics_across_architectures(tmp_path) -> None:
    profiles = load_profiles(SETTINGS_DIR)
    sys_info = _system_dual_rdna4()
    caps = tuner.RuntimeCapabilities(probed=True, build_number=13265)

    # 1. Qwen4-35B-A3B 1M + --parallel 4: must NOT collapse and must emit --kv-unified.
    q4 = _fake_model_md(
        tmp_path,
        "Qwen4-35B-A3B-IQ3_S",
        16.0,
        {
            "general.architecture": "qwen4exp",
            "qwen4exp.block_count": 40,
            "qwen4exp.context_length": 1048576,
            "qwen4exp.embedding_length": 2048,
            "qwen4exp.attention.head_count": 16,
            "qwen4exp.attention.head_count_kv": 2,
            "qwen4exp.attention.key_length": 256,
            "qwen4exp.attention.value_length": 256,
            "qwen4exp.attention.indexer.top_k": 2048,
            "qwen4exp.attention.indexer.kpool": 32,
            "qwen4exp.full_attention_interval": 4,
            "qwen4exp.expert_count": 128,
            "qwen4exp.expert_used_count": 8,
            "qwen4exp.ssm.conv_kernel": 4,
            "qwen4exp.ssm.inner_size": 4096,
            "qwen4exp.ssm.state_size": 128,
            "qwen4exp.ssm.group_count": 16,
            "tokenizer.ggml.pre": "qwen4",
        },
    )
    q4_prof = match_profile(q4.name, profiles)
    q4_cfg = tuner.compute_config(
        q4,
        sys_info,
        q4_prof,
        user_ctx=1048576,
        force_n_parallel=4,
        force_cache_k="q4_0",
        force_cache_v="q4_0",
        runtime_capabilities=caps,
    )
    assert q4_cfg.ctx >= 1000000
    assert q4_cfg.kv_unified_effective is True
    assert q4_cfg.effective_ctx_per_slot == q4_cfg.ctx
    q4_cmd = tuner.build_command(q4, q4_cfg, q4_prof)
    assert "--kv-unified" in q4_cmd and q4_cmd[q4_cmd.index("--parallel") + 1] == "4"

    # 2. Dense 128k + --parallel 4 non-unified (512k total = 128k/slot -> no false RoPE).
    dense = _fake_model_md(
        tmp_path,
        "Qwen3-14B-Q8_0",
        15.0,
        {
            "general.architecture": "qwen3",
            "qwen3.block_count": 40,
            "qwen3.context_length": 131072,
            "qwen3.embedding_length": 5120,
            "qwen3.attention.head_count": 40,
            "qwen3.attention.head_count_kv": 8,
            "qwen3.attention.key_length": 128,
            "qwen3.attention.value_length": 128,
        },
    )
    dense_prof = ModelProfile(display_name="Dense", max_context=131072, rope_scale_enabled=False)
    dense_cfg = tuner.compute_config(
        dense,
        sys_info,
        dense_prof,
        user_ctx=524288,
        force_n_parallel=4,
        runtime_capabilities=caps,
    )
    assert dense_cfg.kv_unified_effective is False
    assert dense_cfg.rope_scaling is False
    assert dense_cfg.ctx % 1024 == 0
    assert dense_cfg.effective_ctx_per_slot == dense_cfg.ctx // 4

    # 3. hy_v4_flash enables --kv-unified in auto; minimax-m3 warns when forced on.
    hy = _fake_model_md(
        tmp_path,
        "HY-1.8B-Flash-Q8_0",
        2.0,
        {
            "general.architecture": "hy_v4_flash",
            "hy_v4_flash.block_count": 24,
            "hy_v4_flash.context_length": 131072,
            "hy_v4_flash.embedding_length": 2048,
            "hy_v4_flash.attention.head_count": 16,
            "hy_v4_flash.attention.head_count_kv": 4,
            "hy_v4_flash.expert_count": 64,
            "hy_v4_flash.expert_used_count": 8,
        },
    )
    hy_cfg = tuner.compute_config(
        hy, sys_info, ModelProfile(display_name="HY"), force_n_parallel=4, runtime_capabilities=caps
    )
    assert hy_cfg.kv_unified_effective is True

    mm = _fake_model_md(
        tmp_path,
        "MiniMax-M3-Q4_K_M",
        20.0,
        {
            "general.architecture": "minimax-m3",
            "minimax-m3.block_count": 48,
            "minimax-m3.context_length": 131072,
            "minimax-m3.embedding_length": 4096,
            "minimax-m3.attention.head_count": 32,
            "minimax-m3.attention.head_count_kv": 8,
            "minimax-m3.expert_count": 32,
            "minimax-m3.expert_used_count": 2,
        },
    )
    mm_cfg = tuner.compute_config(
        mm,
        sys_info,
        ModelProfile(display_name="MM"),
        force_n_parallel=4,
        kv_unified="on",
        runtime_capabilities=caps,
    )
    assert "MiniMax-M3" in mm_cfg.runtime_capabilities_note

    # 4. bienenelfe1 1.1 & cohere_asr_v2 clamp n_parallel to 1.
    b11 = _fake_model_md(
        tmp_path,
        "Bienenelfe-1.1-Q4_K_M",
        18.0,
        {
            "general.architecture": "bienenelfe1",
            "bienenelfe1.block_count": 48,
            "bienenelfe1.leading_dense_block_count": 2,
            "bienenelfe1.context_length": 131072,
            "bienenelfe1.embedding_length": 4096,
            "bienenelfe1.attention.head_count": 32,
            "bienenelfe1.attention.head_count_kv": 8,
            "bienenelfe1.attention.key_length": 128,
            "bienenelfe1.attention.value_length": 128,
            "bienenelfe1.expert_count": 64,
            "bienenelfe1.expert_used_count": 8,
        },
    )
    b11_cfg = tuner.compute_config(
        b11, sys_info, ModelProfile(display_name="B11"), force_n_parallel=4, runtime_capabilities=caps
    )
    assert b11_cfg.n_parallel == 1 and b11_cfg.n_parallel_clamped is True

    asr = _fake_model_md(
        tmp_path,
        "cohere-transcribe-03-2026-Q8_0",
        2.0,
        {
            "general.architecture": "cohere_asr_v2",
            "cohere_asr_v2.block_count": 24,
            "cohere_asr_v2.context_length": 16384,
            "cohere_asr_v2.embedding_length": 1024,
            "cohere_asr_v2.attention.head_count": 16,
            "cohere_asr_v2.attention.head_count_kv": 8,
        },
    )
    asr_cfg = tuner.compute_config(
        asr, sys_info, ModelProfile(display_name="ASR"), force_n_parallel=4, runtime_capabilities=caps
    )
    assert asr_cfg.n_parallel == 1 and asr_cfg.n_parallel_clamped is True

    # 5. rs_replay saves (1 + snapshot_count) state duplication on b12977+ GDN/KDA.
    rec_no_replay = tuner.recurrent_state_gb_from_metadata(
        q4.metadata, n_parallel=4, snapshot_count=2, rs_replay=False
    )
    rec_replay = tuner.recurrent_state_gb_from_metadata(
        q4.metadata, n_parallel=4, snapshot_count=2, rs_replay=True
    )
    assert rec_no_replay == pytest.approx(rec_replay * 3)


def test_expert_panel_preserves_auto_ubatch_when_unedited_and_wires_kvu(tmp_path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt_widgets = pytest.importorskip("PyQt6.QtWidgets")
    import qt_launcher

    _ = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])
    parent = qt_widgets.QWidget()
    panel = qt_launcher.ExpertPanel(parent)
    sys_info = _system_dual_rdna4()
    base = tuner.TunedConfig(
        ctx=131072,
        ngl=999,
        threads=8,
        batch_threads=8,
        batch=2048,
        ubatch=512,
        cache_k="q4_0",
        cache_v="q4_0",
        flash_attn=True,
        n_parallel=1,
    )
    recomputed = tuner.TunedConfig(
        ctx=1048576,
        ngl=999,
        threads=8,
        batch_threads=8,
        batch=2048,
        ubatch=64,
        cache_k="q4_0",
        cache_v="q4_0",
        flash_attn=True,
        n_parallel=4,
        n_parallel_forced=True,
        kv_unified="on",
        kv_unified_effective=True,
        effective_ctx_per_slot=1048576,
    )
    seen_overrides = []

    def fake_recompute(overrides):
        seen_overrides.append(dict(overrides))
        return tuner.TunedConfig(**vars(recomputed))

    panel.configure_for_model(base, sys_info, 1048576, 1048576, fake_recompute)
    idx_on = panel._cb_kv_unified.findData("on")
    panel._cb_kv_unified.setCurrentIndex(idx_on)
    assert seen_overrides[-1]["kv_unified"] == "on"
    assert panel.current_config() is not None
    # Unedited ubatch=64 must survive _apply_noncascading!
    assert panel.current_config().ubatch == 64
    assert "Unified pool" in panel._lbl_ctx_parallel_info.text()


def test_manual_server_visible_in_control_status_and_protected() -> None:
    api = ControlApiServer(
        port=0,
        token="test-token-with-at-least-sixteen-characters",
        switch_callback=lambda _m, _t, _o: {
            "backend_url": "http://127.0.0.1:65531",
            "alias": "api-alias",
        },
        stop_callback=lambda _t: {"status": "stopped"},
    )
    api.sync_external_server(
        model_id="qwen4-test",
        alias="Qwen4",
        backend_url="http://127.0.0.1:1234",
        runtime_id="vk",
        ready=True,
    )
    st = api.status()
    assert st["status"] == "ready"
    assert st["managed_by"] == "manual"
    assert st["active_model"] == "qwen4-test"

    with pytest.raises(Exception) as exc_info:
        api.stop_active()
    assert getattr(exc_info.value, "code", "") == "manual_server_protected"

    # Forced stop clears manual server.
    api.stop_active(force=True)
    assert api.status()["status"] == "idle"
    assert api.status()["managed_by"] is None
