"""Regression tests for llama.cpp b13581 compatibility, Quark & Relic-Y2K profiles, blocker guards, and GUI Refresh llama-server reload."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

import app_settings
import scanner
from settings_loader import load_profiles, match_profile
from test_llama_b13435 import _dual_rdna4_system
from test_smoke import _fake_model_md
import tuner


ROOT = Path(__file__).resolve().parent.parent
SETTINGS_DIR = ROOT / "settings"


def _make_dummy_llama_binary(
    build_root: Path,
    *,
    build: int,
    commit: str = "50283ac0e",
    subpath: str = "build/bin",
) -> Path:
    """Create a cross-platform dummy runnable llama-server binary for discovery & probe tests."""
    exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    binary = build_root / subpath / exe_name
    binary.parent.mkdir(parents=True, exist_ok=True)
    payload = f"version: 1.2.0-dev (build {build}, commit {commit})\n".encode("ascii")
    binary.write_bytes(payload)
    try:
        os.chmod(binary, 0o755)
    except OSError:
        pass
    return binary


def _quark_1m_metadata() -> dict:
    # Exact 16-layer layout from empero-ai/Quark-150M-1M-RL (12 local SWA-256 + shortconv, 4 global GQA).
    is_swa = [(il + 1) % 4 != 0 for il in range(16)]
    kv_heads = [4 if not swa else 12 for swa in is_swa]
    return {
        "general.architecture": "quark",
        "quark.block_count": 16,
        "quark.context_length": 1048576,
        "quark.embedding_length": 768,
        "quark.attention.head_count": 12,
        "quark.attention.head_count_kv": kv_heads,
        "quark.attention.key_length": 64,
        "quark.attention.value_length": 64,
        "quark.attention.sliding_window": 256,
        "quark.attention.sliding_window_pattern": is_swa,
        "quark.shortconv.l_cache": 4,
    }


def test_b13581_flag_manifest_and_kv_offload_dir_capability(tmp_path: Path) -> None:
    doc_new = json.loads(
        (ROOT / "docs" / "llama-b13581-server-flags.json").read_text(encoding="utf-8")
    )
    doc_old = json.loads(
        (ROOT / "docs" / "llama-b13525-server-flags.json").read_text(encoding="utf-8")
    )

    assert doc_new["tag"] == "b13581"
    assert doc_new["commit"] == "50283ac0e"
    assert len(doc_new["flags"]) == 436
    assert sorted(set(doc_new["flags"]) - set(doc_old["flags"])) == ["--kv-offload-dir"]
    assert set(doc_old["flags"]) - set(doc_new["flags"]) == set()
    assert (
        doc_new["binaries"]["vulkan"]["help_sha256"]
        == doc_new["binaries"]["hip"]["help_sha256"]
    )
    assert "--kv-offload-dir" in tuner._ARG_FLAGS_WITH_VALUES

    caps_new = tuner.parse_runtime_capabilities_from_help(
        "-m, --model FNAME          model path\n"
        "--kv-offload-dir DIR       keep K/V of sparse attention layers in a mapped file\n",
        binary_path="b13581-llama-server",
        build_number=13581,
        commit="50283ac0e",
    )
    assert caps_new.probed is True
    assert caps_new.supports_kv_offload_dir is True

    caps_old = tuner.parse_runtime_capabilities_from_help(
        "-m, --model FNAME          model path\n",
        binary_path="b13525-llama-server",
        build_number=13525,
        commit="a902b6a89",
    )
    assert caps_old.supports_kv_offload_dir is False

    # Verify _ARG_FLAGS_WITH_VALUES deduplication does not strand the old DIR value.
    profiles = load_profiles(SETTINGS_DIR)
    model = _fake_model_md(tmp_path, "TestModel-Q8_0", 4.0, {"general.architecture": "llama"})
    prof = match_profile(model.name, profiles, arch="llama")
    sys_info = _dual_rdna4_system(backend="Vulkan")
    cfg = tuner.compute_config(model, sys_info, prof, user_ctx=8192)
    cmd = tuner.build_command(
        model,
        cfg,
        prof,
        server_binary="llama-server",
        extra_args=[
            "--kv-offload-dir",
            "/tmp/kv-old",
            "--kv-offload-dir",
            "/tmp/kv-new",
        ],
    )
    assert cmd.count("--kv-offload-dir") == 1
    assert cmd[cmd.index("--kv-offload-dir") + 1] == "/tmp/kv-old"
    assert "/tmp/kv-new" not in cmd


def test_quark_profile_build_gate_and_exact_hybrid_kv_shortconv_math(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profiles = load_profiles(SETTINGS_DIR)
    md = _quark_1m_metadata()
    model = _fake_model_md(tmp_path, "Quark-150M-1M-RL-Q8_0", 0.25, md)
    prof = match_profile(model.name, profiles, arch="quark")

    assert prof.source_file == "quark.yaml"
    assert prof.min_llama_build == 13559
    assert "--jinja" in prof.extra_args
    assert "--reasoning" not in prof.extra_args

    # Exact architecture metadata: hybrid SWA-256 + shortconv (12 local) + 4 global GQA layers.
    assert scanner.metadata_is_hybrid_architecture(md) is True
    assert scanner.metadata_attention_layer_count(md) == 4

    # 4 global layers * 4 kv_heads * (64 + 64) * 2 B = 4096 B/token = 1/256 MiB/token (F16).
    kv_mb_per_tok = tuner.kv_per_token_mb_from_metadata(md)
    assert kv_mb_per_tok == pytest.approx(4096.0 / (1024.0 * 1024.0), rel=1e-6)

    # 12 local shortconv layers * 768 embd * (4 - 1) cache * 4 B (F32) = 110,592 B per slot.
    rec_bytes = tuner.recurrent_state_gb_from_metadata(md, n_parallel=1) * (1024.0**3)
    assert rec_bytes == pytest.approx(12 * 768 * 3 * 4, abs=1.0)

    # Build gate blocks b13558 and allows b13559+.
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _b: 13558)
    ok_old, msg_old, _ = tuner.check_model_build(model, "old-llama-server")
    assert not ok_old and "13559" in msg_old and "PR #34041" in msg_old

    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _b: 13559)
    ok_new, _msg_new, _ = tuner.check_model_build(model, "new-llama-server")
    assert ok_new


def test_relic_y2k_profile_matches_shared_aion_arch_without_breaking_aion_fallback() -> None:
    profiles = load_profiles(SETTINGS_DIR)

    relic = match_profile("Relic-Y2K-20B-Chat-Q4_K_M", profiles, arch="aion")
    assert relic.source_file == "relic-y2k.yaml"
    assert relic.min_llama_build == 13433
    assert relic.max_context == 131072
    assert "--jinja" in relic.extra_args

    aion_named = match_profile("Aion-1.0-Instruct-2.3B-Q8_0", profiles, arch="aion")
    assert aion_named.source_file == "aion.yaml"

    aion_generic = match_profile("community-merge-Q4_K_M", profiles, arch="aion")
    assert aion_generic.source_file == "aion.yaml"


def test_verified_upstream_blocker_guards_at_b13581() -> None:
    assert tuner._QWEN4_HIP_DISABLE_GRAPHS_VERIFIED_BUILD >= 13581
    assert tuner._QWEN4EXP_MTP_HEAD_VERIFIED_BUILD >= 13581
    assert tuner._DFLASH_TARGET_HIDDEN_SIZE_VERIFIED_BUILD >= 13581


def test_gui_refresh_button_discovers_new_llama_server_builds_and_clears_probe_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt_launcher = pytest.importorskip("qt_launcher")
    qt_widgets = pytest.importorskip("PyQt6.QtWidgets")
    app = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])
    assert app is qt_widgets.QApplication.instance()

    monkeypatch.delenv("LLAMA_CPP_DIR", raising=False)
    monkeypatch.setattr(
        app_settings, "_settings_file", lambda: tmp_path / "settings.json"
    )
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    builds_root = tmp_path / "ai-local"
    b13565_dir = builds_root / "b13565_vulkan_llama.cpp"
    _make_dummy_llama_binary(b13565_dir, build=13565, commit="223a76a1f")

    app_settings.set_llama_build_paths([(builds_root, True)])
    app_settings.set_fork_path(b13565_dir)

    window = qt_launcher.MainWindow(
        models_dir, SETTINGS_DIR, start_background=False
    )
    try:
        # Initial load sees only b13565.
        window._reload_llama_builds()
        initial_labels = [
            window._fork_combo.itemText(i) for i in range(window._fork_combo.count())
        ]
        assert initial_labels == ["b13565_vulkan_llama.cpp"]

        # Track whether clear_runtime_capability_caches() and _start_scan() are invoked.
        cache_clears: list[int] = []
        orig_clear = qt_launcher.clear_runtime_capability_caches

        def _spy_clear() -> None:
            cache_clears.append(1)
            orig_clear()

        monkeypatch.setattr(qt_launcher, "clear_runtime_capability_caches", _spy_clear)
        scans: list[int] = []
        monkeypatch.setattr(window, "_start_scan", lambda: scans.append(1))

        # Attach a fake running server to verify Refresh resets its /slots cadence.
        class _AliveProc:
            proc = None

            def is_running(self) -> bool:
                return True

            def stop(self) -> None:
                return

            def returncode(self):
                return None

        fake_record = {
            "id": 1,
            "proc": _AliveProc(),
            "port": 8080,
            "model": "TestModel",
            "ready": True,
            "slots_api_enabled": False,
            "slots_next_probe": 999999.0,
            "base_url": "http://127.0.0.1:8080",
            "client_base_url": "http://127.0.0.1:8080",
            "command": ["llama-server"],
        }
        window._servers = [fake_record]

        # Build two new b13581 llama-server directories while the GUI is already open.
        b13581_vk = builds_root / "b13581_vulkan_llama.cpp"
        b13581_hip = builds_root / "b13581_hip_llama.cpp"
        _make_dummy_llama_binary(
            b13581_vk, build=13581, commit="50283ac0e", subpath="build/bin/Release"
        )
        _make_dummy_llama_binary(
            b13581_hip, build=13581, commit="50283ac0e", subpath="build/bin"
        )

        # Press the Refresh button!
        window._btn_refresh.click()

        refreshed_labels = [
            window._fork_combo.itemText(i) for i in range(window._fork_combo.count())
        ]
        assert "b13581_vulkan_llama.cpp" in refreshed_labels
        assert "b13581_hip_llama.cpp" in refreshed_labels
        assert "b13565_vulkan_llama.cpp" in refreshed_labels
        assert len(cache_clears) == 1
        assert len(scans) == 1
        assert fake_record["slots_next_probe"] == 0.0
        # Existing selected build is preserved when it still exists on disk.
        assert window._fork_combo.currentText() == "b13565_vulkan_llama.cpp"

        # Now remove the older b13565 build and click Refresh again -> auto-upgrades
        # to the newest matching Vulkan build (b13581_vulkan_llama.cpp).
        shutil.rmtree(b13565_dir)
        window._btn_refresh.click()

        after_remove_labels = [
            window._fork_combo.itemText(i) for i in range(window._fork_combo.count())
        ]
        assert "b13565_vulkan_llama.cpp" not in after_remove_labels
        assert window._fork_combo.currentText() == "b13581_vulkan_llama.cpp"
        assert len(cache_clears) == 2
        assert len(scans) == 2
    finally:
        window._servers = []
        window.close()
        window.deleteLater()
        app.processEvents()
