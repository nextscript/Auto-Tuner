"""Regression tests for llama.cpp b13414 compatibility, new profiles, and Auto-mode context/PLE interactivity."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from hardware import GPUInfo, SystemInfo
from scanner import _GGML_PLE_TYPE_NAMES, _QUANT_PATTERN, _READ_LAZY_ARCHS, _strip_quant
from settings_loader import load_profiles, match_profile
from test_smoke import _fake_model_md
import tuner


ROOT = Path(__file__).resolve().parent.parent
SETTINGS_DIR = ROOT / "settings"


def _system_dual_rdna4(*, free_ram_gb: float = 36.0, hip: bool = False) -> SystemInfo:
    backend = "ROCm" if hip else "Vulkan"
    prefix = "ROCm" if hip else "Vulkan"
    return SystemInfo(
        os_name="Windows",
        cpu_name="Core Ultra 9 285K",
        cpu_cores_physical=24,
        cpu_cores_logical=24,
        total_ram_gb=128.0,
        free_ram_gb=free_ram_gb,
        gpus=[
            GPUInfo(
                index=0,
                name="AMD Radeon AI PRO R9700",
                vendor="amd",
                total_vram_mb=32768,
                free_vram_mb=31200,
                hip_index=0,
                runtime_backend=backend,
                runtime_device=f"{prefix}0",
            ),
            GPUInfo(
                index=1,
                name="AMD Radeon RX 9070 XT",
                vendor="amd",
                total_vram_mb=16384,
                free_vram_mb=15500,
                hip_index=1,
                runtime_backend=backend,
                runtime_device=f"{prefix}1",
            ),
        ],
    )


def _qwen4_35b_model(
    tmp_path: Path,
    name: str = "Qwen4-35B-A3B-UD-Q8_K_XL",
    total_size_gb: float = 58.0,
    ple_size_gb: float = 20.3,
) -> tuner.ModelEntry:
    return _fake_model_md(
        tmp_path,
        name,
        total_size_gb,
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
            "qwen4exp.expert_count": 256,
            "qwen4exp.expert_used_count": 8,
            "qwen4exp.ssm.conv_kernel": 4,
            "qwen4exp.ssm.inner_size": 4096,
            "qwen4exp.ssm.state_size": 128,
            "qwen4exp.ssm.group_count": 16,
            "qwen4exp.nextn_predict_layers": 1,
            "tokenizer.ggml.pre": "qwen4",
            "__read_lazy_tensor_bytes__": int(ple_size_gb * (1024**3)),
            "__ple_tensor_type__": "Q8_0",
        },
    )


def test_b13414_flag_registry_manifest_and_capabilities() -> None:
    for flag in (
        "-cdisk",
        "--cache-disk",
        "--cache-disk-max-size",
        "--cache-disk-min-tokens",
    ):
        assert flag in tuner._ARG_FLAGS_WITH_VALUES

    assert any(
        "-cdisk" in grp and "--cache-disk" in grp for grp in tuner._FLAG_ALIAS_GROUPS
    )

    caps = tuner.parse_runtime_capabilities_from_help(
        "-m, --model FNAME          model path\n"
        "-cdisk, --cache-disk PATH  directory for persistent disk prompt cache\n"
        "--cache-disk-max-size N    max size\n"
        "--cache-disk-min-tokens N  min tokens\n"
    )
    assert caps.supports_cache_disk is True

    caps_old = tuner.parse_runtime_capabilities_from_help(
        "-m, --model FNAME  model path\n"
        "-c, --ctx-size N   context size\n"
    )
    assert caps_old.supports_cache_disk is False

    doc_new = json.loads(
        (ROOT / "docs" / "llama-b13414-server-flags.json").read_text(encoding="utf-8")
    )
    doc_old = json.loads(
        (ROOT / "docs" / "llama-b13265-server-flags.json").read_text(encoding="utf-8")
    )
    assert doc_new["tag"] == "b13414"
    assert doc_new["commit"] == "ce8635e3e"
    assert sorted(set(doc_new["flags"]) - set(doc_old["flags"])) == [
        "--cache-disk",
        "--cache-disk-max-size",
        "--cache-disk-min-tokens",
        "-cdisk",
    ]
    assert set(doc_old["flags"]) - set(doc_new["flags"]) == set()


def test_ptq1_0_mainline_support_and_rocmfpx_disambiguation(
    tmp_path: Path, monkeypatch
) -> None:
    assert _GGML_PLE_TYPE_NAMES[143] == "PTQ1_0"
    m_quant = _QUANT_PATTERN.search("Ternary-Bonsai-2-8B-PTQ1_0.gguf")
    assert m_quant is not None and "PTQ1_0" in m_quant.group(0).upper()
    assert _strip_quant("Ternary-Bonsai-2-8B-PTQ1_0.gguf") == "Ternary-Bonsai-2-8B"

    ptq_model = _fake_model_md(
        tmp_path,
        "Ternary-Bonsai-2-8B-PTQ1_0",
        2.5,
        {
            "general.architecture": "qwen3",
            "general.file_type": 129,
            "qwen3.block_count": 32,
            "qwen3.context_length": 32768,
            "__ggml_types__": [143],
        },
    )
    # Must NOT be misclassified as ROCmFPX (file_type 129 used to collide with range(100, 140)).
    assert tuner._rocmfpx_fork_types(ptq_model.metadata) == ([], None)
    assert tuner._model_uses_ptq1_0(ptq_model.metadata) is True

    # Blocked on stock mainline < b13279 (without PTQ1_0 loader string).
    old_bin = tmp_path / "b13265_llama-server.exe"
    old_bin.write_bytes(b"llama-server prism.hadamard")
    old_bin.chmod(0o755)
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _b: 13265)
    ok_old, msg_old, _ = tuner.check_model_build(ptq_model, str(old_bin))
    assert not ok_old and "13279" in msg_old and "PTQ1_0" in msg_old

    # Allowed on stock mainline >= b13279.
    new_bin = tmp_path / "b13414_llama-server.exe"
    new_bin.write_bytes(b"llama-server prism.hadamard PTQ1_0 - 1.75 bpw")
    new_bin.chmod(0o755)
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _b: 13414)
    ok_new, msg_new, _ = tuner.check_model_build(ptq_model, str(new_bin))
    assert ok_new, msg_new

    # Allowed on PrismML fork even when fork build < 13279 (carries PTQ1_0 loader marker).
    prism_bin = tmp_path / "2b_b12303_llama-server.exe"
    prism_bin.write_bytes(b"llama-server prism.hadamard PTQ1_0 - 1.75 bpw PQ2_0 - 2.13 bpw")
    prism_bin.chmod(0o755)
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _b: 12303)
    ok_prism, msg_prism, _ = tuner.check_model_build(ptq_model, str(prism_bin))
    assert ok_prism, msg_prism

    # PQ2_0 (ggml_type 142) with Hadamard stays PrismML-fork-only even on b13414.
    pq2_model = _fake_model_md(
        tmp_path,
        "Bonsai-8B-PQ2_0",
        3.0,
        {
            "general.architecture": "qwen3",
            "qwen3.block_count": 32,
            "qwen3.context_length": 32768,
            "prism.hadamard.block_size": 128,
            "__ggml_types__": [142],
        },
    )
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _b: 13414)
    ok_pq2, msg_pq2, _ = tuner.check_model_build(pq2_model, str(new_bin))
    assert not ok_pq2 and "PQ2_0" in msg_pq2


def test_qwen4exp_hadamard_and_dflash2_attn_tap_gates(
    tmp_path: Path, monkeypatch
) -> None:
    had_model = _fake_model_md(
        tmp_path,
        "Qwen4-35B-A3B-Hadamard-Q4_K_M",
        22.0,
        {
            "general.architecture": "qwen4exp",
            "qwen4exp.block_count": 40,
            "qwen4exp.context_length": 1048576,
            "prism.hadamard.block_size": 128,
            "tokenizer.ggml.pre": "qwen4",
        },
    )
    old_bin = tmp_path / "b13265_vulkan_server.exe"
    old_bin.write_bytes(b"llama-server prism.hadamard")
    old_bin.chmod(0o755)
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _b: 13265)
    ok_old, msg_old, _ = tuner.check_model_build(had_model, str(old_bin))
    assert not ok_old and "13323" in msg_old and "Hadamard" in msg_old

    new_bin = tmp_path / "b13414_vulkan_server.exe"
    new_bin.write_bytes(b"llama-server prism.hadamard")
    new_bin.chmod(0o755)
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _b: 13414)
    ok_new, msg_new, _ = tuner.check_model_build(had_model, str(new_bin))
    assert ok_new, msg_new

    # DFlash2 attn_input draft gate (b13382+, PR #33695).
    d_path = tmp_path / "dflash2-Qwen4-35B-A3B-Q8_0.gguf"
    d_path.write_bytes(b"GGUF")
    draft_attn = tuner.ModelEntry(
        path=d_path,
        name="dflash2-Qwen4-35B-A3B-Q8_0",
        group="Qwen4",
        size_bytes=800 * 1024**2,
        metadata={
            "general.architecture": "dflash",
            "dflash.embedding_length": 2048,
            "dflash.target_feature_tap": "attn_input",
        },
    )
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _b: 13265)
    ok_d_old, msg_d_old, _ = tuner.check_draft_model_build(draft_attn, "old-server")
    assert not ok_d_old and "13382" in msg_d_old and "attn_input" in msg_d_old

    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _b: 13414)
    ok_d_new, _, _ = tuner.check_draft_model_build(draft_attn, "new-server")
    assert ok_d_new

    # Legacy pre-PR #33695 Qwen4 DFlash2 GGUF lacking target_feature_tap: allowed with warning.
    draft_legacy = tuner.ModelEntry(
        path=d_path,
        name="dflash2-Qwen4-35B-A3B-Q8_0",
        group="Qwen4",
        size_bytes=800 * 1024**2,
        metadata={
            "general.architecture": "dflash",
            "dflash.block_count": 5,
            "dflash.embedding_length": 2048,
            "__root_tensors__": ["fc.weight"],
        },
    )
    ok_leg, msg_leg, _ = tuner.check_draft_model_build(
        draft_legacy, "new-server", target=had_model
    )
    assert ok_leg and "attn_input" in msg_leg and "33695" in msg_leg


def test_b13414_new_build_gates_and_all_20_new_profiles() -> None:
    assert "clef2" in _READ_LAZY_ARCHS
    assert tuner._ARCH_MIN_BUILD["clef2"][0] == 13276
    assert tuner._MMPROJ_PROJECTOR_MIN_BUILD["reverb_gen"][0] == 13289
    assert tuner._MMPROJ_PROJECTOR_MIN_BUILD["reverb_spkenc"][0] == 13289
    assert tuner._MMPROJ_PROJECTOR_MIN_BUILD["fish_rt_a"][0] == 13319

    profiles = load_profiles(SETTINGS_DIR)
    assert len(profiles) >= 164

    cases = [
        ("Clef-2-35B-Q8_0", "clef2", "clef2.yaml"),
        ("reverb-tts-0.3b-F16", "qwen3", "reverb-tts.yaml"),
        ("Fish-Audio-Realtime1-Mini-Q8_0", "qwen35moe", "fish-audio-realtime1.yaml"),
        ("Fish-Audio-S2-Pro-Q8_0", "qwen3", "fish-audio-s2.yaml"),
        ("Drama-3-MoE-Q4_K_M", "qwen35moe", "drama-3.yaml"),
        ("Chatterbox-Turbo-Q8_0", "gpt2", "chatterbox.yaml"),
        ("Zonos3-1.6B-Q8_0", "zonos3", "zonos3.yaml"),
        ("YuE2-7B-Q8_0", "qwen3", "yue2.yaml"),
        ("MiniMax-Music-3-Q8_0", "qwen3", "minimax-music3.yaml"),
        ("Moshi-7B-Q8_0", "moshi", "moshi-hibiki.yaml"),
        ("Kokoro-82M-F16", "kokoro", "kokoro.yaml"),
        ("tiny-voca-Q8_0", "tiny-voca", "tiny-voca.yaml"),
        ("Soprano-80M-F16", "qwen3", "soprano.yaml"),
        ("Qwen3-TTS-1.7B-Q8_0", "qwen3tts", "qwen3-tts.yaml"),
        ("VibeVoice-ASR-Q8_0", "qwen2", "vibevoice-asr.yaml"),
        ("Higgs-Audio-v3-Q8_0", "qwen3", "higgs-audio.yaml"),
        ("Beam-24B-A3B-Q8_0", "beam", "beam.yaml"),
        ("Metis-16-MoE-Q8_0", "metis16", "metis16.yaml"),
        ("MainCoder-1B-Q8_0", "maincoder", "maincoder.yaml"),
        ("Talkie-1930-13B-Q8_0", "talkie", "talkie.yaml"),
    ]
    for model_name, arch, expected_file in cases:
        prof = match_profile(model_name, profiles, arch)
        assert prof.source_file == expected_file, f"{model_name} ({arch}) -> {prof.source_file}"


def test_auto_mode_context_slider_monotonic_and_auto_ple_lazy_load(
    tmp_path: Path,
) -> None:
    profiles = load_profiles(SETTINGS_DIR)
    caps = tuner.RuntimeCapabilities(probed=True, build_number=13414)
    q4_q8 = _qwen4_35b_model(tmp_path, "Qwen4-35B-A3B-UD-Q8_K_XL", 58.0, 20.3)
    prof = match_profile(q4_q8.name, profiles, "qwen4exp")

    # 1. With comfortable RAM (36 GiB free) at default Auto ctx: PLE stays resident in RAM.
    sys_vk = _system_dual_rdna4(free_ram_gb=36.0, hip=False)
    cfg_default = tuner.compute_config(
        q4_q8, sys_vk, prof, user_ctx=None, runtime_capabilities=caps
    )
    assert cfg_default.ple_resident_in_ram is True
    assert cfg_default.ple_auto_lazy_for_ctx is False
    cmd_default = tuner.build_command(q4_q8, cfg_default, prof)
    assert "--lazy-mode" in cmd_default
    assert cmd_default[cmd_default.index("--lazy-mode") + 1] == "off"

    # 2. Sweeping user_ctx up to 1M must be strictly monotonic (never shrinking!)
    #    and must automatically flip PLE/n-gram table to lazy-load when RAM/VRAM gets tight.
    sweep = [131072, 262144, 524288, 786432, 1048576]
    prev_ctx = 0
    saw_auto_lazy = False
    for target in sweep:
        cfg = tuner.compute_config(
            q4_q8, sys_vk, prof, user_ctx=target, runtime_capabilities=caps
        )
        assert cfg.ctx >= prev_ctx, f"Non-monotonic ctx at user_ctx={target}: {cfg.ctx} < {prev_ctx}"
        prev_ctx = cfg.ctx
        if cfg.ple_auto_lazy_for_ctx:
            saw_auto_lazy = True
            assert cfg.ple_resident_in_ram is False
            assert cfg.load_mode == "auto"
            cmd = tuner.build_command(q4_q8, cfg, prof)
            assert cmd[cmd.index("--lazy-mode") + 1] == "on"
            assert "lazy-load" in cfg.runtime_capabilities_note.lower()

    assert prev_ctx >= 900000, f"Expected near-1M fit on high manual ctx, got {prev_ctx}"
    assert saw_auto_lazy is True

    # 3. Same sweep on HIP must also be strictly monotonic without context collapse.
    sys_hip = _system_dual_rdna4(free_ram_gb=36.0, hip=True)
    prev_hip = 0
    for target in sweep:
        cfg_h = tuner.compute_config(
            q4_q8, sys_hip, prof, user_ctx=target, runtime_capabilities=caps
        )
        assert cfg_h.ctx >= prev_hip, f"HIP non-monotonic ctx at {target}: {cfg_h.ctx} < {prev_hip}"
        prev_hip = cfg_h.ctx
    assert prev_hip >= 786432

    # 4. Non-RoPE-extensible 262k model (Qwen3.8-Flash-Next) clamped cleanly to 262k
    #    when user asks for 1M (must NOT over-reserve QSA buffers for 1M).
    q38 = _fake_model_md(
        tmp_path,
        "Qwen3.8-Flash-Next-IQ3_XXS",
        70.6,
        {
            "general.architecture": "qwen4exp",
            "qwen4exp.block_count": 48,
            "qwen4exp.context_length": 262144,
            "qwen4exp.embedding_length": 2048,
            "qwen4exp.attention.head_count": 16,
            "qwen4exp.attention.head_count_kv": 2,
            "qwen4exp.attention.key_length": 256,
            "qwen4exp.attention.value_length": 256,
            "qwen4exp.attention.indexer.top_k": 2048,
            "qwen4exp.attention.indexer.kpool": 32,
            "qwen4exp.full_attention_interval": 4,
            "qwen4exp.expert_count": 512,
            "qwen4exp.expert_used_count": 10,
            "qwen4exp.ssm.conv_kernel": 4,
            "qwen4exp.ssm.inner_size": 4096,
            "qwen4exp.ssm.state_size": 128,
            "qwen4exp.ssm.group_count": 16,
            "__read_lazy_tensor_bytes__": int(26.8 * (1024**3)),
        },
    )
    q38_prof = match_profile(q38.name, profiles, "qwen4exp")
    cfg_q38_262 = tuner.compute_config(
        q38, sys_vk, q38_prof, user_ctx=262144, runtime_capabilities=caps
    )
    cfg_q38_1m = tuner.compute_config(
        q38, sys_vk, q38_prof, user_ctx=1048576, runtime_capabilities=caps
    )
    assert cfg_q38_1m.ctx == cfg_q38_262.ctx
    assert cfg_q38_1m.ctx <= 262144


def test_expert_panel_ple_status_and_slider_drag_protection(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt_widgets = pytest.importorskip("PyQt6.QtWidgets")
    import qt_launcher

    _ = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])
    parent = qt_widgets.QWidget()
    panel = qt_launcher.ExpertPanel(parent)
    sys_info = _system_dual_rdna4(free_ram_gb=36.0, hip=False)

    base = tuner.TunedConfig(
        ctx=131072,
        ngl=999,
        threads=8,
        batch_threads=8,
        batch=2048,
        ubatch=64,
        cache_k="q8_0",
        cache_v="q8_0",
        flash_attn=True,
        load_mode="none",
        mapped_model_ram_gb=20.3,
        ple_resident_in_ram=True,
        ple_auto_lazy_for_ctx=False,
    )
    high_ctx = tuner.TunedConfig(
        ctx=786432,
        ngl=999,
        n_cpu_moe=8,
        threads=8,
        batch_threads=8,
        batch=2048,
        ubatch=64,
        cache_k="q4_0",
        cache_v="q4_0",
        flash_attn=True,
        load_mode="auto",
        mapped_model_ram_gb=20.3,
        ple_resident_in_ram=False,
        ple_auto_lazy_for_ctx=True,
    )

    def fake_recompute(_overrides):
        return tuner.TunedConfig(**vars(high_ctx))

    panel.configure_for_model(base, sys_info, 1048576, 1048576, fake_recompute)
    assert "Resident in RAM" in panel._lbl_ple_mode_status.text()

    # Simulate dragging the context slider past capacity (1,048,576 while recompute fits 786,432).
    panel._row_ctx.slider.setSliderDown(True)
    panel._sp_ctx.setValue(1048576)
    panel._populate_from_cfg(high_ctx)
    # Slider/spinbox must NOT be yanked backwards while dragging.
    assert panel._sp_ctx.value() == 1048576
    assert "786,432" in panel._lbl_ctx_parallel_info.text()
    assert "Auto Lazy-Load" in panel._lbl_ple_mode_status.text()

    # After drag finishes, _populate_from_cfg snaps to fitted value.
    panel._row_ctx.slider.setSliderDown(False)
    panel._populate_from_cfg(high_ctx)
    assert panel._sp_ctx.value() == 786432

    # apply_expert_values must NOT overwrite auto lazy-load's load_mode="auto" with stale "none".
    applied = qt_launcher.apply_expert_values(
        tuner.TunedConfig(**vars(high_ctx)),
        {"load_mode": "none"},
    )
    assert applied.load_mode == "auto"
