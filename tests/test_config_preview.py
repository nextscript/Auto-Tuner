"""Tests for the modernized card-based Auto Settings preview widget."""

from __future__ import annotations

import os

import pytest


def test_config_preview_widget_renders_cards_and_preserves_plain_text() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt_widgets = pytest.importorskip("PyQt6.QtWidgets")
    app = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])

    from qt_launcher import _ConfigPreviewWidget

    widget = _ConfigPreviewWidget()
    widget.setPlaceholderText("Select a model to see its config…")
    assert widget.toPlainText() == ""

    widget.setPlainText("Model: Test\nNo safe automatic configuration.\nInsufficient memory")
    assert "No safe automatic configuration" in widget.toPlainText()

    summary = {
        "model_name": "Qwen4-35B-A3B-Q4_K_M",
        "settings_profile": "Auto",
        "perf_target": "balanced",
        "mode": "coding",
        "profile_name": "Qwen4",
        "profile_file": "qwen4.yaml",
        "requires_binary": "",
        "profile_notes": "Balanced MoE profile for hybrid and full-GPU launches.",
        "feature_chips": [
            {"active": True, "label": "🔁 n-gram", "tooltip": "ngram-mod"},
            {"active": True, "label": "💾 Prompt cache: 2048 MiB", "tooltip": "-cram"},
        ],
        "hero_metrics": [
            {"title": "Context", "value": "131,072", "sub": "tokens"},
            {"title": "Placement", "value": "GPU Full", "sub": "40 layers"},
            {"title": "KV cache", "value": "q8_0", "sub": "VRAM"},
            {"title": "Compute", "value": "2048 / 512", "sub": "12 thr · FA On · 1×"},
        ],
        "runtime_rows": [
            ("Placement", "GPU full offload (40 layers)", ""),
            ("Flash attention", "● On", "success"),
        ],
        "sampling_pills": [("temp", "0.6"), ("top_k", "20"), ("top_p", "0.95")],
        "memory_rows": [
            ("model", "Model GPU", "~19.4 GB", "free VRAM: 31.2 GB"),
            ("kv", "KV cache", "~2.1 GB", ""),
        ],
        "memory_totals": [("Total GPU", "~22.3 GB", "of 31.2 GB free")],
        "memory_footnote": "",
        "memory_summary_badge": "GPU ~22.3 / 31.2 GB",
        "memory_summary_tone": "success",
        "callouts": [("info", "ℹ  Direct I/O available")],
    }
    plain = "Model   : Qwen4-35B-A3B-Q4_K_M\nContext : 131,072 tokens"
    widget.set_config_summary(summary, plain)
    assert widget.toPlainText() == plain

    labels = [lbl.text() for lbl in widget.findChildren(qt_widgets.QLabel)]
    assert any("Qwen4-35B-A3B-Q4_K_M" in t for t in labels)
    assert any("131,072" in t for t in labels)
    assert any("GPU ~22.3 / 31.2 GB" in t for t in labels)
    assert any("temp=0.6" in t for t in labels)

    # Notes toggle expands/collapses and resets on model switch.
    assert widget._notes_expanded is False
    widget._toggle_notes()
    assert widget._notes_expanded is True
    widget._toggle_notes()
    assert widget._notes_expanded is False

    # Copy summary writes plain text to clipboard and arms the reset timer.
    widget._copy_summary()
    cb = qt_widgets.QApplication.clipboard()
    if cb is not None:
        assert cb.text() == plain
    widget._reset_copy_btn()

    # Theme refresh keeps all cards intact without raising or leaking
    # orphan top-level windows when setStyleSheet repolishes the app.
    before_top = len(qt_widgets.QApplication.topLevelWidgets())
    widget.refresh_theme()
    app.setStyleSheet(app.styleSheet())
    widget.refresh_theme()
    after_top = len(qt_widgets.QApplication.topLevelWidgets())
    assert after_top == before_top
    assert widget.toPlainText() == plain
    widget.close()
    assert app is qt_widgets.QApplication.instance()


@pytest.mark.parametrize(
    ("scenario", "unified", "cfg_kwargs", "expected_snippet"),
    [
        (
            "full_gpu",
            False,
            {"full_offload": True, "ngl": 40, "estimated_model_vram_gb": 18.0, "kv_vram_gb": 3.0},
            "GPU full offload",
        ),
        (
            "moe_hybrid",
            False,
            {
                "full_offload": False,
                "is_moe": True,
                "n_cpu_moe": 14,
                "ngl": 40,
                "expert_used_count": 12,
                "indexer_top_k": 8192,
                "yarn_attn_factor": 1.15,
                "estimated_model_vram_gb": 20.0,
                "estimated_model_ram_gb": 12.0,
                "kv_vram_gb": 2.5,
            },
            "MoE hybrid",
        ),
        (
            "moe_ssd",
            False,
            {
                "full_offload": False,
                "is_moe": True,
                "n_cpu_moe": 32,
                "ngl": 40,
                "moe_cache_mib": 8192,
                "moe_cache_host_mib": 16384,
                "moe_disk_backed_gb": 42.5,
            },
            "MoE SSD-backed cache",
        ),
        (
            "cpu_only",
            False,
            {"full_offload": False, "ngl": 0, "estimated_model_ram_gb": 12.0, "kv_ram_gb": 2.0},
            "CPU only",
        ),
        (
            "unified_overflow",
            True,
            {
                "full_offload": True,
                "ngl": 40,
                "estimated_model_vram_gb": 36.0,
                "kv_vram_gb": 4.0,
                "warning": "VRAM headroom tight",
            },
            "GPU full offload",
        ),
    ],
)
def test_main_window_render_cfg_to_preview_covers_real_tuned_configs(
    tmp_path, scenario: str, unified: bool, cfg_kwargs: dict, expected_snippet: str
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt_widgets = pytest.importorskip("PyQt6.QtWidgets")
    from pathlib import Path
    from types import SimpleNamespace

    from hardware import GPUInfo, SystemInfo
    from localization import LanguageManager
    from qt_launcher import MainWindow, _ConfigPreviewWidget, _MemoryBreakdownWidget
    from scanner import ModelEntry
    from settings_loader import load_profiles, match_profile
    from tuner import TunedConfig

    _app = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])
    root = Path(__file__).resolve().parent.parent
    profiles = load_profiles(root / "settings")
    profile = match_profile("Qwen4-35B-A3B-UD-Q6_K_XL", profiles, "qwen4exp")

    model_path = tmp_path / f"{scenario}.gguf"
    model_path.write_bytes(b"GGUF")
    mmproj = tmp_path / "mmproj-F32.gguf"
    mmproj.write_bytes(b"GGUF")
    entry = ModelEntry(
        path=model_path,
        name=f"Qwen4-35B-{scenario}",
        group="Alibaba/Qwen4",
        size_bytes=20 * 1024**3,
        metadata={
            "general.architecture": "qwen4exp",
            "qwen4exp.block_count": 40,
            "qwen4exp.expert_count": 256,
            "qwen4exp.expert_used_count": 8,
            "qwen4exp.attention.indexer.top_k": 2048,
        },
        mmproj=mmproj,
    )
    sysinfo = SystemInfo(
        os_name="Windows",
        cpu_name="Test CPU",
        cpu_cores_physical=16,
        cpu_cores_logical=16,
        total_ram_gb=64.0,
        free_ram_gb=48.0,
        gpus=[
            GPUInfo(
                index=0,
                name="Test GPU",
                vendor="amd",
                total_vram_mb=32768,
                free_vram_mb=31000,
                runtime_backend="vulkan",
                runtime_device="Vulkan0",
                unified_memory=unified,
            )
        ],
    )
    cfg = TunedConfig(
        ctx=65536,
        threads=12,
        batch_threads=12,
        batch=2048,
        ubatch=512,
        cache_k="q8_0",
        cache_v="q8_0",
        flash_attn=True,
        sampling={"temperature": 0.6, "top_k": 20, "top_p": 0.95},
        prompt_cache_ram_mib=2048,
        **cfg_kwargs,
    )

    preview = _ConfigPreviewWidget()
    mem_bar = _MemoryBreakdownWidget()
    chk_on = qt_widgets.QCheckBox()
    chk_on.setChecked(True)
    combo = qt_widgets.QComboBox()
    combo.addItem("Auto")
    mode_combo = qt_widgets.QComboBox()
    mode_combo.addItem("coding", "coding")

    stub = SimpleNamespace(
        _system=sysinfo,
        _config_preview=preview,
        _memory_bar=mem_bar,
        _current_draft=None,
        _chk_ngram=chk_on,
        _chk_prompt_cache=chk_on,
        _chk_thinking=chk_on,
        _chk_vision=chk_on,
        _setting_profile_combo=combo,
        _mode_combo=mode_combo,
        _language_manager=LanguageManager(
            builtin_dir=root / "assets" / "languages",
            user_dir=tmp_path / "no_user_langs",
        ),
        _vision_enabled=lambda: True,
        _draft_enabled=lambda: False,
        _current_performance_target_name=lambda: "balanced",
        _current_mode=lambda: "coding",
        _current_fork_label=lambda: "b13044_vulkan_llama.cpp",
        _active_reasoning_label=lambda: "auto",
        _selected_draft_label=lambda: "",
    )
    try:
        MainWindow._render_cfg_to_preview(stub, entry, profile, cfg)
        plain = preview.toPlainText()
        assert entry.name in plain
        assert expected_snippet in plain
        if scenario == "moe_hybrid":
            assert "12" in plain
            assert "8,192" in plain or "8192" in plain
        assert mem_bar.isHidden() is False
    finally:
        mem_bar.close()
        preview.close()
