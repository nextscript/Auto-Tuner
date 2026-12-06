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

    # Theme refresh keeps all cards intact without raising.
    widget.refresh_theme()
    assert widget.toPlainText() == plain
    widget.close()
    assert app is qt_widgets.QApplication.instance()
