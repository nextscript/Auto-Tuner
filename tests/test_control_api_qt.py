from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

import app_settings
from control_api import ControlApiError, ControlApiServer, ControlRequest
from hardware import GPUInfo, SystemInfo
from scanner import ModelEntry
from settings_loader import load_profiles


ROOT = Path(__file__).resolve().parent.parent
SETTINGS_DIR = ROOT / "settings"


def _entry(path: Path, name: str, metadata=None) -> ModelEntry:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"GGUF")
    return ModelEntry(
        path=path,
        name=name,
        group=str(path.parent),
        size_bytes=1024**3,
        metadata=dict(metadata or {}),
    )


def _system() -> SystemInfo:
    return SystemInfo(
        os_name="test",
        cpu_name="test",
        cpu_cores_physical=8,
        cpu_cores_logical=16,
        total_ram_gb=64,
        free_ram_gb=48,
        gpus=[
            GPUInfo(
                index=0,
                name="Test GPU",
                vendor="amd",
                total_vram_mb=16 * 1024,
                free_vram_mb=15 * 1024,
            )
        ],
    )


def test_qt_catalogue_uses_path_stable_ids_capabilities_and_routeability(
    tmp_path, monkeypatch
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt_launcher = pytest.importorskip("qt_launcher")
    monkeypatch.setattr(
        app_settings, "_settings_file", lambda: tmp_path / "settings.json"
    )
    first = _entry(tmp_path / "a" / "Same Model.gguf", "Same Model")
    first.mmproj = tmp_path / "a" / "mmproj.gguf"
    second = _entry(tmp_path / "b" / "Same Model.gguf", "Same Model")
    diffusion = _entry(
        tmp_path / "d" / "Dream-7B.gguf",
        "Dream-7B",
        {"general.architecture": "dream"},
    )
    drafter = _entry(
        tmp_path / "m" / "draft.gguf",
        "Gemma draft",
        {"general.architecture": "gemma4-assistant"},
    )
    profiles = load_profiles(SETTINGS_DIR)

    models = qt_launcher._control_api_catalogue(
        [first, second, diffusion, drafter], profiles
    )
    by_path = {Path(model.path): model for model in models}
    assert by_path[first.path].id != by_path[second.path].id
    assert by_path[first.path].id == qt_launcher._control_model_id(first)
    assert by_path[first.path].input_types == ("text", "image")
    assert by_path[first.path].runnable is True
    assert by_path[diffusion.path].runnable is False
    assert "single-shot" in by_path[diffusion.path].unavailable_reason
    assert by_path[drafter.path].runnable is False
    assert "draft" in by_path[drafter.path].unavailable_reason.casefold()

    app_settings.set_mmproj_selection(first.name, app_settings.MMPROJ_NONE_SENTINEL)
    disabled = qt_launcher._control_api_catalogue([first], profiles)[0]
    assert disabled.input_types == ("text",)


def test_qt_control_requests_wait_for_health_and_stop_only_managed_server(
    tmp_path, monkeypatch
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt_launcher = pytest.importorskip("qt_launcher")
    qt_widgets = pytest.importorskip("PyQt6.QtWidgets")
    app = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])
    assert app is qt_widgets.QApplication.instance()
    monkeypatch.setattr(
        app_settings, "_settings_file", lambda: tmp_path / "settings.json"
    )
    model = _entry(tmp_path / "models" / "Qwen.gguf", "Qwen")
    window = qt_launcher.MainWindow(
        tmp_path / "models", SETTINGS_DIR, start_background=False
    )
    window._system = _system()
    window._all_entries = [model]
    window._profiles = load_profiles(SETTINGS_DIR)
    window._refresh_control_api_catalogue()
    model_id = next(iter(window._control_model_paths))

    monkeypatch.setattr(
        window, "_show_config", lambda entry: setattr(window, "_current_entry", entry)
    )
    monkeypatch.setattr(window, "_select_model_path", lambda _path, _view: None)

    launched: list[dict] = []

    class FakeProcess:
        proc = None

        def is_running(self) -> bool:
            return True

        def stop(self) -> None:
            return

        def returncode(self):
            return None

    def launch(*, interactive: bool = True):
        assert interactive is False
        record = {
            "id": 100 + len(launched),
            "proc": FakeProcess(),
            "port": 1234 + len(launched),
            "base_url": f"http://127.0.0.1:{1234 + len(launched)}",
            "client_base_url": f"http://127.0.0.1:{1234 + len(launched)}",
            "ready": False,
            "model": "Qwen",
            "alias": "Qwen alias",
            "command": ["llama-server", "--api-key", "backend-secret"],
        }
        launched.append(record)
        window._servers.append(record)
        return record

    monkeypatch.setattr(window, "_launch_server", launch)
    request = ControlRequest("switch", model_id, timeout_s=1)
    window._handle_control_request(request)
    assert launched and not request._event.is_set()
    launched[0]["ready"] = True
    window._complete_control_record(launched[0])
    result = request.wait()
    detail = result.pop("detail")
    assert result == {
        "backend_url": "http://127.0.0.1:1234",
        "backend_api_key": "backend-secret",
        "alias": "Qwen alias",
    }
    # The status snapshot never leaks the upstream credential and describes
    # the launch for external benchmark/control clients.
    assert detail["command_line"] == ["llama-server", "--api-key", "<redacted>"]
    assert detail["model"]["id"] == model_id
    assert detail["model"]["name"] == "Qwen"
    assert detail["launch"]["port"] == 1234
    assert detail["devices"][0]["name"] == "Test GPU"
    assert "backend-secret" not in repr(detail)

    again = ControlRequest("switch", model_id, timeout_s=1)
    window._handle_control_request(again)
    assert again.wait()["backend_url"] == "http://127.0.0.1:1234"
    assert len(launched) == 1

    unrelated = {
        "id": 999,
        "proc": FakeProcess(),
        "port": 9999,
        "base_url": "http://127.0.0.1:9999",
        "ready": True,
        "model": "Manual server",
    }
    window._servers.append(unrelated)
    window._refresh_server_combo()
    stop = ControlRequest("stop", timeout_s=1)
    window._handle_control_request(stop)
    assert stop.wait() == {"status": "stopped"}
    assert unrelated in window._servers
    assert launched[0] not in window._servers
    window._servers.remove(unrelated)
    window.close()


def test_qt_control_transition_waits_for_real_process_exit(
    tmp_path, monkeypatch
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt_launcher = pytest.importorskip("qt_launcher")
    qt_widgets = pytest.importorskip("PyQt6.QtWidgets")
    qt_core = pytest.importorskip("PyQt6.QtCore")
    app = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])
    monkeypatch.setattr(
        app_settings, "_settings_file", lambda: tmp_path / "settings.json"
    )
    window = qt_launcher.MainWindow(tmp_path, SETTINGS_DIR, start_background=False)
    process = qt_launcher._TerminalProcess(["unused"])
    process._stopped_event.clear()
    request = ControlRequest("switch", "model", timeout_s=1)
    completed: list[bool] = []
    window._wait_for_control_process(
        request,
        process,
        time.monotonic() + 1,
        lambda: completed.append(True),
    )
    app.processEvents()
    assert completed == []
    qt_core.QTimer.singleShot(20, process._stopped_event.set)
    deadline = time.monotonic() + 1
    while not completed and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert completed == [True]
    window.close()


def test_qt_control_health_timeout_stops_alive_unready_backend(
    tmp_path, monkeypatch
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt_launcher = pytest.importorskip("qt_launcher")
    qt_widgets = pytest.importorskip("PyQt6.QtWidgets")
    app = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])
    monkeypatch.setattr(
        app_settings, "_settings_file", lambda: tmp_path / "settings.json"
    )
    window = qt_launcher.MainWindow(tmp_path, SETTINGS_DIR, start_background=False)

    class AliveProcess:
        proc = None

        def __init__(self) -> None:
            self.stopped = False

        def is_running(self) -> bool:
            return not self.stopped

        def stop(self) -> None:
            self.stopped = True

        def returncode(self):
            return None

    process = AliveProcess()
    request = ControlRequest("switch", "model", timeout_s=10)
    record = {
        "id": 1,
        "proc": process,
        "port": 65530,
        "base_url": "http://127.0.0.1:65530",
        "client_base_url": "http://127.0.0.1:65530",
        "ready": False,
        "model": "never-ready",
        "control_model_id": "model",
        "control_requests": [request],
        "control_deadline": time.monotonic() - 1,
    }
    window._servers = [record]
    window._control_api_record = record
    window._refresh_server_combo()
    window._poll_server()
    app.processEvents()
    with pytest.raises(ControlApiError, match="did not become ready") as error:
        request.wait()
    assert getattr(error.value, "status", None) == 504
    assert process.stopped is True
    assert record not in window._servers
    assert window._control_api_record is None
    window.close()


def test_launch_command_credentials_are_redacted_but_recoverable_for_proxy(
    tmp_path,
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt_launcher = pytest.importorskip("qt_launcher")
    key_file = tmp_path / "keys.txt"
    key_file.write_text("# comment\nfile-secret\n", encoding="utf-8")
    direct = ["llama-server", "--api-key", "direct-secret", "--port", "1234"]
    from_file = ["llama-server", "--api-key-file", str(key_file)]
    assert qt_launcher._extract_server_api_key(direct) == "direct-secret"
    assert qt_launcher._extract_server_api_key(from_file) == "file-secret"
    rendered = qt_launcher._redacted_command(direct)
    assert "direct-secret" not in rendered
    assert "--api-key <redacted>" in rendered
    assert str(key_file) not in qt_launcher._redacted_command(from_file)


def test_qt_runtime_catalogue_selection_and_discovery_file(
    tmp_path, monkeypatch
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt_launcher = pytest.importorskip("qt_launcher")
    qt_widgets = pytest.importorskip("PyQt6.QtWidgets")
    app = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])
    assert app is qt_widgets.QApplication.instance()
    monkeypatch.setattr(
        app_settings, "_settings_file", lambda: tmp_path / "settings.json"
    )
    monkeypatch.setattr(app_settings, "app_data_dir", lambda: tmp_path / "data")
    import auto_tuner

    vulkan_root = tmp_path / "builds" / "b10786_vulkan_llama.cpp"
    hip_root = tmp_path / "builds" / "b10786_hip_llama.cpp"
    empty_root = tmp_path / "builds" / "incomplete_llama.cpp"
    for root in (vulkan_root, hip_root, empty_root):
        root.mkdir(parents=True)
    binaries = {
        vulkan_root: str(vulkan_root / "llama-server.exe"),
        hip_root: str(hip_root / "llama-server.exe"),
    }
    monkeypatch.setattr(
        auto_tuner, "_server_binary_in_fork", lambda root: binaries.get(Path(root))
    )

    model = _entry(tmp_path / "models" / "Qwen-7B-Q4_K_M.gguf", "Qwen-7B-Q4_K_M")
    window = qt_launcher.MainWindow(
        tmp_path / "models", SETTINGS_DIR, start_background=False
    )
    window._system = _system()
    window._all_entries = [model]
    window._profiles = load_profiles(SETTINGS_DIR)
    window._fork_combo.blockSignals(True)
    window._fork_combo.clear()
    window._fork_combo.addItem("b10786_vulkan_llama.cpp", userData=vulkan_root)
    window._fork_combo.addItem("b10786_hip_llama.cpp", userData=hip_root)
    window._fork_combo.addItem("incomplete_llama.cpp", userData=empty_root)
    window._fork_combo.setCurrentIndex(0)
    window._fork_combo.blockSignals(False)
    window._fork_path = vulkan_root
    window._refresh_control_api_catalogue()

    runtimes, default_id, paths = window._control_runtime_catalogue()
    assert default_id == "b10786-vulkan-llama-cpp"
    assert [item.id for item in runtimes] == [
        "b10786-vulkan-llama-cpp",
        "b10786-hip-llama-cpp",
        "incomplete-llama-cpp",
    ]
    assert [item.backend for item in runtimes] == ["vulkan", "hip", "unknown"]
    assert runtimes[0].is_default and runtimes[0].available
    assert not runtimes[2].available and "No runnable" in runtimes[2].unavailable_reason
    assert paths["b10786-hip-llama-cpp"] == hip_root
    assert window._control_runtime_paths == paths
    model_id = next(iter(window._control_model_paths))
    catalogue = qt_launcher._control_api_catalogue(
        [model], window._profiles, default_id
    )[0]
    assert catalogue.quant == "Q4_K_M" and catalogue.params_b == 7.0
    assert catalogue.default_runtime_id == default_id
    assert catalogue.size_bytes == model.size_bytes

    launched: list[dict] = []

    class FakeProcess:
        proc = None
        log_path = None

        def is_running(self) -> bool:
            return True

        def stop(self) -> None:
            return

        def returncode(self):
            return None

        def has_stopped(self) -> bool:
            return True

    def launch(*, interactive: bool = True):
        record = {
            "id": 500 + len(launched),
            "proc": FakeProcess(),
            "port": 1300 + len(launched),
            "base_url": f"http://127.0.0.1:{1300 + len(launched)}",
            "client_base_url": f"http://127.0.0.1:{1300 + len(launched)}",
            "ready": True,
            "model": model.name,
            "alias": "qwen",
            "command": [
                "llama-server",
                "-m",
                str(model.path),
                "-c",
                "4096",
                "-ngl",
                "99",
            ],
            "fork_label": window._fork_combo.currentText(),
            "runtime_binary": binaries[Path(window._fork_combo.currentData())],
        }
        launched.append(record)
        window._servers.append(record)
        return record

    monkeypatch.setattr(window, "_launch_server", launch)
    monkeypatch.setattr(
        window, "_show_config", lambda entry: setattr(window, "_current_entry", entry)
    )
    monkeypatch.setattr(window, "_select_model_path", lambda _path, _view: None)

    unknown = ControlRequest("switch", model_id, timeout_s=1, runtime_id="cuda-missing")
    window._handle_control_request(unknown)
    with pytest.raises(ControlApiError) as excinfo:
        unknown.wait()
    assert excinfo.value.code == "runtime_unavailable" and excinfo.value.status == 409
    assert launched == []

    request = ControlRequest(
        "switch", model_id, timeout_s=1, runtime_id="b10786-hip-llama-cpp"
    )
    window._handle_control_request(request)
    result = request.wait()
    assert window._fork_combo.currentText() == "b10786_hip_llama.cpp"
    assert launched[0]["control_runtime_id"] == "b10786-hip-llama-cpp"
    detail = result["detail"]
    assert detail["runtime"]["id"] == "b10786-hip-llama-cpp"
    assert detail["runtime"]["backend"] == "hip"
    assert detail["runtime"]["server_binary"].endswith("llama-server.exe")
    assert detail["model"]["path"] == str(model.path)
    assert detail["model"]["quant"] == "Q4_K_M"
    assert detail["launch"]["ctx_size"] == 4096 and detail["launch"]["gpu_layers"] == 99
    assert detail["command_line"][0] == "llama-server"

    # The same model on the already-selected runtime is idempotent, while the
    # default (toolbar) runtime now resolves to the HIP build as well.
    again = ControlRequest(
        "switch", model_id, timeout_s=1, runtime_id="b10786-hip-llama-cpp"
    )
    window._handle_control_request(again)
    again.wait()
    assert len(launched) == 1
    bare = ControlRequest("switch", model_id, timeout_s=1)
    window._handle_control_request(bare)
    bare.wait()
    assert len(launched) == 1

    # Switching back to the Vulkan build restarts the model there.
    back = ControlRequest(
        "switch", model_id, timeout_s=1, runtime_id="b10786-vulkan-llama-cpp"
    )
    window._handle_control_request(back)
    back.wait()
    assert len(launched) == 2
    assert launched[1]["control_runtime_id"] == "b10786-vulkan-llama-cpp"
    assert window._fork_combo.currentText() == "b10786_vulkan_llama.cpp"

    # Discovery document: disabled state carries no token.
    window._write_control_discovery(None)
    discovery = tmp_path / "control_api.json"
    assert discovery.is_file()
    import json

    payload = json.loads(discovery.read_text(encoding="utf-8"))
    assert payload["enabled"] is False and "token" not in payload
    assert (
        payload["schema"] == 1
        and payload["port"] == app_settings.get_control_api_port()
    )
    window._servers.clear()
    window.close()


def test_long_message_dialog_scrolls_and_keeps_ok_reachable(
    tmp_path, monkeypatch
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt_launcher = pytest.importorskip("qt_launcher")
    qt_widgets = pytest.importorskip("PyQt6.QtWidgets")
    app = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])
    assert app is qt_widgets.QApplication.instance()
    message = "\n".join(
        f"line {index}: PP 123.4, decode 56.7 tok/s" for index in range(400)
    )
    dialog = qt_launcher._LongMessageDialog("Performance test complete", message)
    dialog.show()
    app.processEvents()
    screen = dialog.screen() or app.primaryScreen()
    available = screen.availableGeometry()
    assert dialog.height() <= int(available.height() * 0.75) + 1
    assert dialog.width() <= int(available.width() * 0.9) + 1
    assert dialog.text.toPlainText() == message
    assert dialog.text.isReadOnly()
    ok = dialog._buttons.button(qt_widgets.QDialogButtonBox.StandardButton.Ok)
    assert ok is not None and ok.isVisible()
    ok.click()
    assert dialog.result() == qt_widgets.QDialog.DialogCode.Accepted
    dialog.close()


def test_qt_control_c1_c2_h4_and_manual_server_sync(tmp_path, monkeypatch) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt_launcher = pytest.importorskip("qt_launcher")
    qt_widgets = pytest.importorskip("PyQt6.QtWidgets")
    _ = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])
    monkeypatch.setattr(
        app_settings, "_settings_file", lambda: tmp_path / "settings.json"
    )
    monkeypatch.setattr(app_settings, "app_data_dir", lambda: tmp_path / "data")
    import auto_tuner

    vk_root = tmp_path / "builds" / "b13265_vulkan_llama.cpp"
    hip_root = tmp_path / "builds" / "b13265_hip_llama.cpp"
    vk_root.mkdir(parents=True)
    hip_root.mkdir(parents=True)
    binaries = {
        vk_root: str(vk_root / "llama-server.exe"),
        hip_root: str(hip_root / "llama-server.exe"),
    }
    monkeypatch.setattr(
        auto_tuner, "_server_binary_in_fork", lambda root: binaries.get(Path(root))
    )

    model = _entry(tmp_path / "models" / "Qwen-7B-Q4_K_M.gguf", "Qwen-7B-Q4_K_M")
    window = qt_launcher.MainWindow(
        tmp_path / "models", SETTINGS_DIR, start_background=False
    )
    window._system = _system()
    window._all_entries = [model]
    window._profiles = load_profiles(SETTINGS_DIR)
    window._fork_combo.blockSignals(True)
    window._fork_combo.clear()
    window._fork_combo.addItem("b13265_vulkan_llama.cpp", userData=vk_root)
    window._fork_combo.addItem("b13265_hip_llama.cpp", userData=hip_root)
    window._fork_combo.setCurrentIndex(0)
    window._fork_combo.blockSignals(False)
    window._fork_path = vk_root
    window._refresh_control_api_catalogue()

    # C1: get_settings & reset_settings honor runtime_id.
    mid = next(iter(window._control_model_paths))
    req_get = ControlRequest(
        "get_settings", mid, timeout_s=1, payload={"runtime_id": "b13265-hip-llama-cpp"}
    )
    window._handle_control_request(req_get)
    got = req_get.wait()
    assert got["runtime_id"] == "b13265-hip-llama-cpp"

    # C2: profile_slot custom2 preserves its own independent snapshot on PATCH.
    req_patch = ControlRequest(
        "update_settings",
        mid,
        timeout_s=1,
        payload={"profile_slot": "custom2", "values": {"ctx": 4096}},
    )
    window._handle_control_request(req_patch)
    patched = req_patch.wait()
    assert patched["profile_slot"] == "custom2"
    assert patched["values"]["ctx"] == 4096
    req_get_c2 = ControlRequest(
        "get_settings",
        mid,
        timeout_s=1,
        payload={"profile_slot": "custom2"},
    )
    window._handle_control_request(req_get_c2)
    got_c2 = req_get_c2.wait()
    assert got_c2["profile_slot"] == "custom2"
    assert got_c2["values"]["ctx"] == 4096

    req_reset = ControlRequest(
        "reset_settings",
        mid,
        timeout_s=1,
        payload={"runtime_id": "b13265-vulkan-llama-cpp"},
    )
    window._handle_control_request(req_reset)
    rst = req_reset.wait()
    assert rst["runtime_id"] == "b13265-vulkan-llama-cpp"

    # Manual GUI server syncs to control_api with managed_by="manual" and switch reuses it.
    window._control_api = ControlApiServer(
        port=0,
        token="test-token-with-at-least-sixteen-characters",
        switch_callback=lambda _m, _t, _o: {},
    )
    manual_rec = {
        "id": 99,
        "port": 1299,
        "base_url": "http://127.0.0.1:1299",
        "client_base_url": "http://127.0.0.1:1299",
        "ready": True,
        "model": model.name,
        "alias": model.name,
        "command": ["llama-server", "--port", "1299"],
        "entry": model,
        "ocr_owned": False,
        "control_runtime_id": "b13265-vulkan-llama-cpp",
        "proc": None,
    }
    window._servers.append(manual_rec)
    window._sync_control_api_active_server()
    assert window._control_api.status()["managed_by"] == "manual"
    assert window._control_api.status()["active_model"] == mid

    req_sw = ControlRequest("switch", mid, timeout_s=1)
    window._handle_control_request(req_sw)
    sw_res = req_sw.wait()
    assert sw_res["backend_url"] == "http://127.0.0.1:1299"

    # H4: stopping refreshes sysinfo synchronously when background probes are active.
    refreshed = []
    window._start_background = True
    monkeypatch.setattr(qt_launcher, "detect_system", lambda _b: refreshed.append(_b) or _system())
    req_stop = ControlRequest("stop", "", timeout_s=1)
    window._handle_control_request(req_stop)
    assert req_stop.wait() == {"status": "stopped"}
    assert len(refreshed) == 1
    window._servers.clear()
    window.close()


def test_qt_control_sysinfo_generation_and_kv_unified_pin_hygiene(
    tmp_path, monkeypatch
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt_launcher = pytest.importorskip("qt_launcher")
    qt_widgets = pytest.importorskip("PyQt6.QtWidgets")
    _ = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])
    monkeypatch.setattr(
        app_settings, "_settings_file", lambda: tmp_path / "settings.json"
    )
    monkeypatch.setattr(app_settings, "app_data_dir", lambda: tmp_path / "data")
    import auto_tuner

    vk_root = tmp_path / "builds" / "b13265_vulkan_llama.cpp"
    hip_root = tmp_path / "builds" / "b13265_hip_llama.cpp"
    vk_root.mkdir(parents=True)
    hip_root.mkdir(parents=True)
    vk_bin = str(vk_root / "llama-server.exe")
    hip_bin = str(hip_root / "llama-server.exe")
    binaries = {vk_root: vk_bin, hip_root: hip_bin}
    monkeypatch.setattr(
        auto_tuner, "_server_binary_in_fork", lambda root: binaries.get(Path(root))
    )

    def _vk_sys() -> SystemInfo:
        sys_vk = _system()
        sys_vk.gpus = [
            GPUInfo(
                index=0,
                name="Test GPU",
                vendor="amd",
                runtime_backend="Vulkan",
                total_vram_mb=48 * 1024,
                free_vram_mb=46 * 1024,
            )
        ]
        return sys_vk

    def _hip_sys() -> SystemInfo:
        sys_hip = _system()
        sys_hip.gpus = [
            GPUInfo(
                index=0,
                name="Test GPU",
                vendor="amd",
                runtime_backend="ROCm",
                total_vram_mb=48 * 1024,
                free_vram_mb=47 * 1024,
            )
        ]
        return sys_hip

    monkeypatch.setattr(
        qt_launcher,
        "detect_system",
        lambda b=None: _hip_sys() if b and "hip" in str(b).lower() else _vk_sys(),
    )

    model = _entry(
        tmp_path / "models" / "Qwen4-35B-A3B.gguf",
        "Qwen4-35B-A3B",
        {
            "general.architecture": "qwen35moe",
            "qwen35moe.context_length": 1_048_576,
            "qwen35moe.block_count": 40,
            "qwen35moe.attention.head_count_kv": 2,
            "qwen35moe.attention.key_length": 256,
            "qwen35moe.attention.value_length": 256,
            "qwen35moe.expert_count": 128,
            "qwen35moe.expert_used_count": 8,
        },
    )
    window = qt_launcher.MainWindow(
        tmp_path / "models", SETTINGS_DIR, start_background=False
    )
    window._start_background = True
    window._all_entries = [model]
    window._profiles = load_profiles(SETTINGS_DIR)
    window._fork_combo.blockSignals(True)
    window._fork_combo.clear()
    window._fork_combo.addItem("b13265_vulkan_llama.cpp", userData=vk_root)
    window._fork_combo.addItem("b13265_hip_llama.cpp", userData=hip_root)
    window._fork_combo.setCurrentIndex(0)
    window._fork_combo.blockSignals(False)
    window._fork_path = vk_root
    window._update_sysinfo_labels(_vk_sys(), probed_binary=vk_bin)
    window._refresh_control_api_catalogue()

    # 1. Stale Vulkan async sysinfo arriving after switching to HIP is dropped.
    stale_gen = window._sysinfo_generation
    assert window._select_control_runtime(hip_root) is True
    assert window._current_performance_backend() == "hip"
    assert window._sysinfo_generation > stale_gen
    window._on_sysinfo_ready((stale_gen, vk_bin, _vk_sys()))
    assert window._current_performance_backend() == "hip"
    assert window._system.runtime_backends == ("ROCm",)

    # 2. Same-index _select_control_runtime still refreshes when _sysinfo_binary is stale.
    window._sysinfo_binary = window._norm_sysinfo_binary(vk_bin)
    window._system = _vk_sys()
    assert window._select_control_runtime(hip_root) is True
    assert window._current_performance_backend() == "hip"
    assert window._sysinfo_binary == window._norm_sysinfo_binary(hip_bin)

    # 3. Updating non-kv_unified string fields must never corrupt pins["kv_unified"].
    mid = next(iter(window._control_model_paths))
    req_patch = ControlRequest(
        "update_settings",
        mid,
        timeout_s=1,
        payload={
            "runtime_id": "b13265-hip-llama-cpp",
            "ctx": 1_048_576,
            "parallel_count": 4,
            "cache_k": "q8_0",
            "reasoning": "high",
            "reasoning_format": "auto",
            "load_mode": "none",
            "numa": "distribute",
            "chat_agent": "off",
            "spec_draft_sampling": "auto",
        },
    )
    window._handle_control_request(req_patch)
    patched = req_patch.wait()
    assert patched["pins"]["force_n_parallel"] == 4
    assert patched["pins"].get("kv_unified") in (None, "auto")
    assert patched["values"]["parallel_enabled"] is True
    assert patched["values"]["parallel_count"] == 4

    # 4. Reading back on HIP keeps parallel_count=4 independently of Vulkan,
    #    and explicit kv_unified="on" sets pins["kv_unified"].
    req_hip_get = ControlRequest(
        "get_settings", mid, timeout_s=1, payload={"runtime_id": "b13265-hip-llama-cpp"}
    )
    window._handle_control_request(req_hip_get)
    hip_got = req_hip_get.wait()
    assert hip_got["values"]["parallel_enabled"] is True
    assert hip_got["values"]["parallel_count"] == 4

    req_kvu = ControlRequest(
        "update_settings",
        mid,
        timeout_s=1,
        payload={"runtime_id": "b13265-hip-llama-cpp", "kv_unified": "on"},
    )
    window._handle_control_request(req_kvu)
    assert req_kvu.wait()["pins"]["kv_unified"] == "on"

    # Defensive _expert_cascading_pins fallback restores force_n_parallel.
    derived = qt_launcher._expert_cascading_pins(
        {"pins": {}, "values": {"parallel_enabled": True, "parallel_count": 4}}
    )
    assert derived["force_n_parallel"] == 4
    window.close()
