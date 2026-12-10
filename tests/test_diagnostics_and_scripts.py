"""Unit tests for diagnostics, build_exe, startup_manager, theme_dialog, scripts,
and previously unreferenced YAML profiles."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import build_exe
import diagnostics
import hardware
import settings_loader
import startup_manager
from scanner import ModelEntry

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# diagnostics.py


def _entry(tmp_path: Path, name: str, metadata: dict[str, Any]) -> ModelEntry:
    path = tmp_path / f"{name}.gguf"
    path.write_bytes(b"GGUF")
    return ModelEntry(
        path=path,
        name=name,
        group="test",
        size_bytes=4 * 1024**3,
        metadata=metadata,
    )


def test_audit_model_metadata_warning_catalogue(tmp_path: Path) -> None:
    empty = _entry(tmp_path, "Empty-7B", {})
    assert [w.id for w in diagnostics.audit_model_metadata(empty)] == [
        "GGUF-NO-METADATA"
    ]

    missing = _entry(
        tmp_path,
        "Mystery-30B-A3B",
        {"general.architecture": "llama", "llama.attention.head_count": 32},
    )
    ids = {w.id for w in diagnostics.audit_model_metadata(missing)}
    assert {"KV-HEAD-COUNT-MISSING", "KV-LAYERS-MISSING", "MOE-FILENAME-FALLBACK"} <= ids

    complete = _entry(
        tmp_path,
        "Clean-8B",
        {
            "general.architecture": "llama",
            "llama.block_count": 32,
            "llama.embedding_length": 4096,
            "llama.attention.head_count": 32,
            "llama.attention.head_count_kv": 8,
        },
    )
    assert diagnostics.audit_model_metadata(complete) == []

    # Recurrent architectures intentionally omit head_count_kv.
    recurrent = _entry(
        tmp_path,
        "Mamba-3B",
        {"general.architecture": "mamba", "mamba.block_count": 48},
    )
    assert "KV-HEAD-COUNT-MISSING" not in {
        w.id for w in diagnostics.audit_model_metadata(recurrent)
    }


def test_diagnostics_report_uses_q8_0_capacity_label(tmp_path: Path) -> None:
    m = _entry(
        tmp_path,
        "Clean-8B",
        {
            "general.architecture": "llama",
            "llama.block_count": 32,
            "llama.embedding_length": 4096,
            "llama.attention.head_count": 32,
            "llama.attention.head_count_kv": 8,
        },
    )
    report = diagnostics.format_diagnostic_report(m)
    assert "Capacity at q8_0 (default preferred KV quant)" in report
    assert "q5_0 (the AutoTuner's preferred quant)" not in report


def test_diagnostics_find_model_tail_redact_and_write_report(tmp_path: Path) -> None:
    a = _entry(tmp_path, "Alpha-7B-Q8_0", {"general.architecture": "llama"})
    b = _entry(tmp_path, "Beta-14B-Q4_K_M", {"general.architecture": "llama"})
    assert diagnostics.find_model_by_substring([a, b], "beta") == [b]
    assert diagnostics.find_model_by_substring([a, b], "missing") == []

    # _tail_text caps at max_bytes and handles missing / None cleanly.
    big = tmp_path / "app.log"
    big.write_bytes(b"A" * 1024 + b"TAIL-MARKER")
    assert diagnostics._tail_text(big, max_bytes=32).endswith("TAIL-MARKER")
    assert len(diagnostics._tail_text(big, max_bytes=32)) == 32
    assert diagnostics._tail_text(None) == ""
    assert diagnostics._tail_text(tmp_path / "nope.log") == ""

    model_root = tmp_path / "models_dir"
    model_root.mkdir()
    sample = (
        f"model={model_root}\\sub\\a.gguf\n"
        f"posix={str(model_root).replace(os.sep, '/')}/sub/b.gguf\n"
        "Authorization: Bearer tok_secret_12345\n"
        "--api-key sk-secret --hf-token=hf_abc123 -hft hf_xyz --connect-code cc_999\n"
        "password=hunter2\n"
    )
    redacted = diagnostics._redact_support_text(sample, [model_root])
    assert str(model_root) not in redacted
    assert "<MODEL_ROOT_1>" in redacted
    for secret in ("tok_secret_12345", "sk-secret", "hf_abc123", "hf_xyz", "cc_999", "hunter2"):
        assert secret not in redacted

    out_dir = tmp_path / "reports"
    written = diagnostics.write_support_report(
        [a],
        output_dir=out_dir,
        model_roots=[model_root],
        app_log_path=big,
    )
    assert written.is_file()
    assert not written.with_suffix(written.suffix + ".tmp").exists()
    assert "AutoTuner support report" in written.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# build_exe.py


def test_build_exe_names_and_missing_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(build_exe.os, "name", "nt")
    assert build_exe._exe_name() == "AutoTuner"
    monkeypatch.setattr(build_exe.os, "name", "posix")
    monkeypatch.setattr(build_exe.platform, "system", lambda: "Darwin")
    assert build_exe._exe_name() == "AutoTuner-macOS"
    monkeypatch.setattr(build_exe.platform, "system", lambda: "Linux")
    assert build_exe._exe_name() == "AutoTuner-Linux"

    monkeypatch.setattr(build_exe, "_ensure_pyinstaller", lambda: None)
    monkeypatch.setattr(build_exe, "SETTINGS_DIR", tmp_path / "no-settings")
    assert build_exe.main() == 1

    settings_dir = tmp_path / "settings"
    settings_dir.mkdir()
    monkeypatch.setattr(build_exe, "SETTINGS_DIR", settings_dir)
    monkeypatch.setattr(build_exe, "ASSETS_DIR", tmp_path / "no-assets")
    assert build_exe.main() == 1


def test_build_exe_hidden_imports_cover_every_runtime_module() -> None:
    src = (ROOT / "build_exe.py").read_text(encoding="utf-8")
    runtime_mods = {
        p.stem
        for p in ROOT.glob("*.py")
        if p.stem not in {"build_exe", "qt_launcher"}
    }
    missing = sorted(mod for mod in runtime_mods if f'"{mod}"' not in src)
    assert missing == [], f"runtime modules missing from build_exe.py: {missing}"


# ---------------------------------------------------------------------------
# startup_manager.py


def test_startup_manager_launch_args_quoting_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    src_args = startup_manager.launch_arguments()
    assert len(src_args) == 2 and src_args[1].endswith("qt_launcher.py")
    assert startup_manager.registration_arguments()[-1] == startup_manager.AUTOSTART_ARGUMENT

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    frozen_args = startup_manager.launch_arguments()
    assert len(frozen_args) == 1

    quoted = startup_manager._desktop_exec_quote(r'a\b"c`d$e%f')
    assert quoted == r'"a\\b\"c\`d\$e%%f"'

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    assert startup_manager._linux_autostart_path() == (
        tmp_path / "xdg" / "autostart" / "AutoTuner.desktop"
    )

    monkeypatch.setattr(startup_manager.sys, "platform", "freebsd14")
    assert startup_manager.platform_name() == "freebsd14"
    assert startup_manager.is_autostart_enabled() is False
    with pytest.raises(startup_manager.AutostartError, match="not supported"):
        startup_manager.set_autostart_enabled(True)


# ---------------------------------------------------------------------------
# theme_dialog.py


def test_theme_dialog_contrast_sanitization_validation_and_preview(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    qt_gui = pytest.importorskip("PyQt6.QtGui")
    qt_widgets = pytest.importorskip("PyQt6.QtWidgets")
    import theme_dialog
    from theme_manager import ThemeManager

    _app = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])
    assert theme_dialog._swatch_text_color(qt_gui.QColor("#000000")) == "#ffffff"
    assert theme_dialog._swatch_text_color(qt_gui.QColor("#ffffff")) == "#000000"
    assert theme_dialog._relative_luminance(qt_gui.QColor("#ffffff")) == pytest.approx(1.0)
    assert theme_dialog._relative_luminance(qt_gui.QColor("#000000")) == pytest.approx(0.0)

    tm = ThemeManager(builtin_dir=ROOT / "assets" / "themes", user_dir=ROOT / ".no_user")
    dark = tm.get("dark")
    previews: list[Any] = []
    dlg = theme_dialog.ThemeEditorDialog(dark, preview=previews.append)
    try:
        dlg.id_edit.setText("  My Custom! Theme@2  ")
        dlg.name_edit.setText("My Theme")
        t = dlg.theme()
        assert t.id == "my-custom--theme-2"
        assert t.name == "My Theme"
        dlg._emit_preview()
        assert len(previews) >= 1 and previews[-1].id == "my-custom--theme-2"

        # Invalid/empty sanitized ID is rejected without accepting the dialog.
        warned: list[str] = []
        monkeypatch.setattr(
            qt_widgets.QMessageBox,
            "warning",
            lambda _p, _t, msg: warned.append(msg),
        )
        accepted: list[bool] = []
        monkeypatch.setattr(dlg, "accept", lambda: accepted.append(True))
        dlg.id_edit.setText("!!!")
        dlg._validate_and_accept()
        assert warned and not accepted

        dlg.name_edit.setText("Valid Theme")
        dlg.id_edit.setText("valid-theme")
        dlg._validate_and_accept()
        assert accepted == [True]
    finally:
        dlg.close()


# ---------------------------------------------------------------------------
# scripts/fix_gemma_assistant_arch.py


def test_fix_gemma_assistant_arch_guards_and_in_place_rename(tmp_path: Path) -> None:
    import fix_gemma_assistant_arch as mod

    non_gguf = tmp_path / "plain.gguf"
    non_gguf.write_bytes(b"NOPEgemma4_assistant")
    assert mod.upgrade_file(non_gguf, SimpleNamespace()) is False

    too_many = tmp_path / "noisy.gguf"
    too_many.write_bytes(b"GGUF" + mod.OLD_ARCH * (mod.MAX_HITS + 1))
    assert mod.upgrade_file(too_many, SimpleNamespace()) is False
    assert not too_many.with_suffix(".gguf.bak").exists()

    # Valid arch rewrite, existing .bak preserved, aborts cleanly when block_count missing.
    target = tmp_path / "draft.gguf"
    target.write_bytes(b"GGUF\x00gemma4_assistant\x00gemma4_assistant.block_count")
    bak = target.with_suffix(".gguf.bak")
    bak.write_bytes(b"ORIGINAL-BACKUP")

    class _FakeField:
        def __init__(self, val: Any) -> None:
            self._val = val

        def contents(self) -> Any:
            return self._val

    class _FakeReader:
        tensors: list[Any] = []

        def __init__(self, _p: Path) -> None:
            self._map = {"general.architecture": _FakeField("gemma4-assistant")}

        def get_field(self, key: str) -> Any:
            return self._map.get(key)

    fake_gguf = SimpleNamespace(GGUFReader=_FakeReader)
    assert mod.upgrade_file(target, fake_gguf) is False
    assert mod.NEW_ARCH in target.read_bytes()
    assert mod.OLD_ARCH not in target.read_bytes()
    assert bak.read_bytes() == b"ORIGINAL-BACKUP"


# ---------------------------------------------------------------------------
# scripts/publish_benchmarks.py


def test_publish_benchmarks_refuses_empty_and_exports_with_allow_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import publish_benchmarks

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    dest = tmp_path / "out" / "index.html"
    monkeypatch.delenv("AUTOTUNER_DATA_DIR", raising=False)

    with pytest.raises(SystemExit) as exc:
        publish_benchmarks.main(["--data-dir", str(data_dir), "--destination", str(dest)])
    assert exc.value.code != 0
    assert not dest.exists()

    rc = publish_benchmarks.main(
        ["--data-dir", str(data_dir), "--destination", str(dest), "--allow-empty"]
    )
    assert rc == 0
    assert dest.is_file()
    html = dest.read_text(encoding="utf-8")
    assert html.startswith("<!doctype html>")
    assert "Content-Security-Policy" in html


# ---------------------------------------------------------------------------
# scripts/verify_auto_matrix.py


def test_verify_auto_matrix_refuses_memory_error_and_running_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import verify_auto_matrix
    from hardware import SystemInfo
    from performance_target import PERFORMANCE_TARGETS

    m = _entry(tmp_path, "Huge-400B", {"general.architecture": "llama"})
    sysinfo = SystemInfo(
        os_name="Windows",
        cpu_name="Test",
        cpu_cores_physical=8,
        cpu_cores_logical=16,
        total_ram_gb=32.0,
        free_ram_gb=24.0,
        gpus=[],
    )
    profile = settings_loader.load_profiles(ROOT / "settings")[0]
    monkeypatch.setattr(
        verify_auto_matrix,
        "compute_config",
        lambda *_a, **_kw: (_ for _ in ()).throw(MemoryError("too large")),
    )
    row = verify_auto_matrix.verify(
        m, sysinfo, profile, PERFORMANCE_TARGETS["balanced"], Path("llama-server"), tmp_path
    )
    assert row["status"] == "refused"
    assert "too large" in row["error"]

    monkeypatch.setattr(
        verify_auto_matrix.psutil,
        "process_iter",
        lambda _attrs: [SimpleNamespace(info={"name": "llama-server.exe"})],
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["verify_auto_matrix.py", "--binary", "llama-server", "--output", str(tmp_path)],
    )
    with pytest.raises(SystemExit, match="already running"):
        verify_auto_matrix.main()


# ---------------------------------------------------------------------------
# hardware.py storage cache & 6 previously unreferenced YAML profiles


def test_storage_detection_cache_roundtrip_and_clear(tmp_path: Path) -> None:
    import dataclasses

    f = tmp_path / "model.gguf"
    f.write_bytes(b"GGUF")
    hardware.clear_storage_detection_cache()
    first = hardware.detect_model_storage(f)
    second = hardware.detect_model_storage(f)
    # free_gb is refreshed live per call and may shift by 0.01 GB under concurrent disk I/O.
    assert dataclasses.replace(first, free_gb=0.0) == dataclasses.replace(second, free_gb=0.0)
    assert abs(first.free_gb - second.free_gb) < 1.0
    assert first.tier in {"nvme", "sata_ssd", "ssd", "hdd", "network", "removable", "ramdisk", "unknown"}
    hardware.clear_storage_detection_cache()


@pytest.mark.parametrize(
    ("model_name", "arch", "expected_file"),
    [
        ("c4ai-command-r-v01-Q4_K_M", "command-r", "cohere_command_r.yaml"),
        ("EXAONE-4.5-32B-Q6_K", "exaone4", "exaone-4_5.yaml"),
        ("Leanstral-2603-Q4_K_M", "mistral3", "leanstral.yaml"),
        ("Phi-4-reasoning-plus-Q8_0", "phi3", "microsoft_phi-4-3_5.yaml"),
        ("MiniMax-Text-01-Q4_K_M", "minimax-m2", "minimax-01.yaml"),
        ("Trinity-Mini-26B-Q4_K_M", "afmoe", "trinity-afmoe.yaml"),
    ],
)
def test_previously_unreferenced_yaml_profiles_match(
    model_name: str, arch: str, expected_file: str
) -> None:
    profiles = settings_loader.load_profiles(ROOT / "settings")
    matched = settings_loader.match_profile(model_name, profiles, arch)
    assert matched.source_file == expected_file
