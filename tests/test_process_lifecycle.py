"""Lifecycle unit tests for server_process, launcher, and qt_log_viewer."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any, List
from unittest.mock import MagicMock

import pytest

import launcher
from server_process import ServerProcess


# ---------------------------------------------------------------------------
# server_process.ServerProcess


def test_server_process_double_start_env_wait_and_restart() -> None:
    cmd = [
        sys.executable,
        "-c",
        "import os; print('ENV=' + os.environ.get('AUTOTUNER_TEST_VAR', ''), flush=True)",
    ]
    sp = ServerProcess(cmd, env_overrides={"AUTOTUNER_TEST_VAR": "ok-42"})
    sp.start()
    first_proc = sp.proc
    assert first_proc is not None

    # Double start while running is a no-op.
    sp.start()
    assert sp.proc is first_proc

    assert sp.wait(timeout=10) == 0
    if sp._reader_thread is not None:
        sp._reader_thread.join(timeout=5)
    assert "ENV=ok-42\n" in sp.get_logs()
    assert sp.get_logs() == []

    sp.stop()
    assert sp.proc is None
    assert sp.wait() == 0

    # Regression: stop() sets _stop_event; restarting must clear it instead of
    # tripping `assert not self._stop_event.is_set()` in _reader().
    sp.start()
    assert sp.proc is not None and sp.proc is not first_proc
    assert sp.wait(timeout=10) == 0
    if sp._reader_thread is not None:
        sp._reader_thread.join(timeout=5)
    assert "ENV=ok-42\n" in sp.get_logs()
    sp.stop()


def test_server_process_stop_force_kills_when_grace_expires(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_proc = MagicMock()
    fake_proc.pid = 4242
    fake_proc.poll.return_value = None
    fake_proc.stdout = iter(())

    sp = ServerProcess(["fake-llama"])
    sp.proc = fake_proc
    ticks = iter([0.0, 20.0, 20.0])
    monkeypatch.setattr("server_process.time.monotonic", lambda: next(ticks, 20.0))
    monkeypatch.setattr("server_process.time.sleep", lambda _s: None)
    if os.name != "nt":
        killed: List[tuple[int, int]] = []
        monkeypatch.setattr(
            "server_process.os.kill", lambda pid, sig: killed.append((pid, sig))
        )
        sp.stop()
        assert (-4242, signal.SIGTERM) in killed
        assert (-4242, 9) in killed
    else:
        sp.stop()
        fake_proc.send_signal.assert_called_once_with(signal.CTRL_BREAK_EVENT)
        fake_proc.kill.assert_called_once()
    assert sp.proc is None


def test_server_process_stop_when_idle_is_noop() -> None:
    sp = ServerProcess(["noop"])
    sp.stop()
    assert sp.proc is None


# ---------------------------------------------------------------------------
# launcher.py


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", '""'),
        ("plain-flag", "plain-flag"),
        ("path with spaces", '"path with spaces"'),
        ("tab\there", '"tab\there"'),
        ('say "hi"', '"say \\"hi\\""'),
        ("it's", '"it\'s"'),
    ],
)
def test_launcher_quote_edge_cases(raw: str, expected: str) -> None:
    assert launcher._quote(raw) == expected


def test_launcher_returns_127_on_missing_binary(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def _boom(*_a: Any, **_kw: Any) -> Any:
        raise FileNotFoundError("no such file")

    monkeypatch.setattr(launcher, "_spawn", _boom)
    assert launcher.launch(["missing-llama-server"]) == 127
    assert "not found in PATH" in capsys.readouterr().err


def test_launcher_returns_126_on_os_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def _boom(*_a: Any, **_kw: Any) -> Any:
        raise PermissionError("not executable")

    monkeypatch.setattr(launcher, "_spawn", _boom)
    assert launcher.launch(["bad-llama-server"]) == 126
    assert "could not be started" in capsys.readouterr().err


def test_launcher_passes_through_normal_exit_and_restores_signals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeProc:
        pid = 1234
        returncode: int | None = None

        def __init__(self) -> None:
            self.waits = 0

        def wait(self, timeout: float | None = None) -> int:
            self.waits += 1
            if self.waits == 1:
                raise subprocess.TimeoutExpired("cmd", timeout or 0.25)
            self.returncode = 7
            return 7

        def poll(self) -> int | None:
            return self.returncode

    proc = _FakeProc()
    restored: List[dict] = []
    monkeypatch.setattr(launcher, "_spawn", lambda _cmd, env=None: proc)
    monkeypatch.setattr(
        launcher, "_install_terminal_signal_handlers", lambda: {signal.SIGTERM: "orig"}
    )
    monkeypatch.setattr(
        launcher, "_restore_signal_handlers", lambda prev: restored.append(prev)
    )
    assert launcher.launch(["llama-server", "-m", "a b.gguf"], {"VK_ICD": "1"}) == 7
    assert restored == [{signal.SIGTERM: "orig"}]


def test_launcher_single_ctrl_c_graceful_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: List[str] = []

    class _FakeProc:
        pid = 5678
        returncode: int | None = None

        def wait(self, timeout: float | None = None) -> int:
            raise KeyboardInterrupt

        def poll(self) -> int | None:
            return self.returncode

    proc = _FakeProc()

    def _term(p: Any) -> None:
        events.append("terminate")
        p.returncode = 0

    monkeypatch.setattr(launcher, "_spawn", lambda _cmd, env=None: proc)
    monkeypatch.setattr(launcher, "_install_terminal_signal_handlers", lambda: {})
    monkeypatch.setattr(launcher, "_restore_signal_handlers", lambda _prev: None)
    monkeypatch.setattr(launcher, "_terminate", _term)
    monkeypatch.setattr(launcher, "_poll_wait", lambda _p, _d: True)
    assert launcher.launch(["llama-server"]) == 0
    assert events == ["terminate"]


def test_launcher_double_ctrl_c_force_kills_and_returns_130(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: List[str] = []

    class _FakeProc:
        pid = 9001
        returncode: int | None = None

        def __init__(self) -> None:
            self.first = True

        def wait(self, timeout: float | None = None) -> int:
            if self.first:
                self.first = False
                raise KeyboardInterrupt
            self.returncode = -9
            return -9

        def poll(self) -> int | None:
            return self.returncode

    proc = _FakeProc()

    def _kill(p: Any) -> None:
        events.append("kill")
        p.returncode = -9

    def _poll_kbint(_p: Any, _d: float) -> bool:
        raise KeyboardInterrupt

    monkeypatch.setattr(launcher, "_spawn", lambda _cmd, env=None: proc)
    monkeypatch.setattr(launcher, "_install_terminal_signal_handlers", lambda: {})
    monkeypatch.setattr(launcher, "_restore_signal_handlers", lambda _prev: None)
    monkeypatch.setattr(launcher, "_terminate", lambda _p: events.append("terminate"))
    monkeypatch.setattr(launcher, "_poll_wait", _poll_kbint)
    monkeypatch.setattr(launcher, "_force_kill", _kill)
    assert launcher.launch(["llama-server"]) == 130
    assert events == ["terminate", "kill"]


def test_launcher_grace_timeout_force_kills_and_returns_130(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: List[str] = []

    class _FakeProc:
        pid = 9002
        returncode: int | None = None

        def __init__(self) -> None:
            self.calls = 0

        def wait(self, timeout: float | None = None) -> int:
            self.calls += 1
            if self.calls == 1:
                raise KeyboardInterrupt
            raise subprocess.TimeoutExpired("cmd", timeout or 3)

        def poll(self) -> int | None:
            return self.returncode

    proc = _FakeProc()

    def _kill(p: Any) -> None:
        events.append("kill")
        p.returncode = -9

    monkeypatch.setattr(launcher, "_spawn", lambda _cmd, env=None: proc)
    monkeypatch.setattr(launcher, "_install_terminal_signal_handlers", lambda: {})
    monkeypatch.setattr(launcher, "_restore_signal_handlers", lambda _prev: None)
    monkeypatch.setattr(launcher, "_terminate", lambda _p: events.append("terminate"))
    monkeypatch.setattr(launcher, "_poll_wait", lambda _p, _d: False)
    monkeypatch.setattr(launcher, "_force_kill", _kill)
    assert launcher.launch(["llama-server"]) == 130
    assert events == ["terminate", "kill"]


def test_launcher_finally_cleans_up_orphan_on_unexpected_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: List[str] = []

    class _FakeProc:
        pid = 9003
        returncode: int | None = None

        def wait(self, timeout: float | None = None) -> int:
            if not events:
                raise RuntimeError("boom")
            return 0

        def poll(self) -> int | None:
            return self.returncode

    proc = _FakeProc()

    def _kill(p: Any) -> None:
        events.append("kill")
        p.returncode = -9

    monkeypatch.setattr(launcher, "_spawn", lambda _cmd, env=None: proc)
    monkeypatch.setattr(launcher, "_install_terminal_signal_handlers", lambda: {})
    monkeypatch.setattr(
        launcher, "_restore_signal_handlers", lambda _p: events.append("restore")
    )
    monkeypatch.setattr(launcher, "_terminate", lambda _p: events.append("terminate"))
    monkeypatch.setattr(launcher, "_poll_wait", lambda _p, _d: False)
    monkeypatch.setattr(launcher, "_force_kill", _kill)
    with pytest.raises(RuntimeError, match="boom"):
        launcher.launch(["llama-server"])
    assert events == ["terminate", "kill", "restore"]


def test_launcher_spawn_merges_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}

    def _fake_popen(cmd: List[str], **kwargs: Any) -> str:
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return "proc"

    monkeypatch.setattr(subprocess, "Popen", _fake_popen)
    out = launcher._spawn(["llama-server"], env={"AUTOTUNER_LAUNCH_KEY": "yes"})
    assert out == "proc"
    assert captured["cmd"] == ["llama-server"]
    assert captured["kwargs"]["env"]["AUTOTUNER_LAUNCH_KEY"] == "yes"


# ---------------------------------------------------------------------------
# qt_log_viewer.LogViewerWindow


def test_qt_log_viewer_plain_text_block_cap_and_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    qt_widgets = pytest.importorskip("PyQt6.QtWidgets")
    from qt_log_viewer import LogViewerWindow

    _app = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])
    fake_sp = MagicMock(spec=ServerProcess)
    batches = [
        ["<think>reasoning literal</think>\n", "<b>not bold</b>\n"],
        ["line 3\n"],
        [],
    ]
    fake_sp.get_logs.side_effect = lambda: batches.pop(0) if batches else []

    win = LogViewerWindow(fake_sp)
    try:
        doc = win.log_edit.document()
        assert doc is not None and doc.maximumBlockCount() == 20000
        assert win.log_edit.isReadOnly()
        assert win._timer.isActive()

        win._poll_logs()
        text = win.log_edit.toPlainText()
        # Plain-text insertion preserves angle-bracket tags literally instead of HTML parsing.
        assert "<think>reasoning literal</think>" in text
        assert "<b>not bold</b>" in text

        # Empty tick is a no-op.
        win._poll_logs()
        assert "line 3" in win.log_edit.toPlainText()
        before = win.log_edit.toPlainText()
        win._poll_logs()
        assert win.log_edit.toPlainText() == before

        win._stop_server()
        assert not win._timer.isActive()
        fake_sp.stop.assert_called_once()
        assert "[AutoTuner] Server stopped." in win.log_edit.toPlainText()
    finally:
        win.tray_icon.hide()
        win._timer.stop()
        monkeypatch.setattr(qt_widgets.QApplication, "quit", lambda: None)
        win.close()
