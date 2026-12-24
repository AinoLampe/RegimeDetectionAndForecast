"""ST-82: `regimekit ui`, the app folder and the app shell."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest
from typer.testing import CliRunner

from regimekit.cli import app
from regimekit.ui import launch, shell
from regimekit.ui.workspace import Workspace

pytestmark = pytest.mark.finance

APP = str(Path(launch.__file__).with_name("app.py"))


def test_st_82_workspace_folders_are_created(tmp_path: Path) -> None:
    """ST-82: workspace folders are created."""
    workspace = Workspace.open(tmp_path / "ws")
    assert all(p.is_dir() for p in (workspace.models, workspace.data, workspace.predictions))


def test_st_82_command_binds_to_localhost_without_telemetry() -> None:
    """ST-82: command binds to localhost without telemetry."""
    command = launch.command(8600)
    assert "--server.address=localhost" in command
    assert "--server.port=8600" in command
    assert "--browser.gatherUsageStats=false" in command


def test_st_82_command_passes_the_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """ST-82: command passes the workspace."""
    seen: dict[str, Any] = {}

    class Done:
        """Done."""

        def __init__(self, command: list[str], env: dict[str, str]) -> None:
            """Init."""
            seen.update(command=command, env=env)

        def wait(self, timeout: float | None = None) -> int:
            """Wait."""
            del timeout
            return 0

    monkeypatch.setattr(subprocess, "Popen", Done)
    result = CliRunner().invoke(app, ["ui", "--workspace", str(tmp_path), "--port", "8777"])
    assert result.exit_code == 0, result.output
    assert seen["env"][launch.WORKSPACE_ENV] == str(tmp_path.resolve())
    assert "--server.port=8777" in seen["command"]


def test_st_82_ctrl_c_ends_the_app(monkeypatch: pytest.MonkeyPatch) -> None:
    """ST-82: ctrl c ends the app."""
    calls: list[str] = []

    class Interrupted:
        """Interrupted."""

        def __init__(self, command: list[str], env: dict[str, str]) -> None:
            """Init."""
            del command, env

        def wait(self, timeout: float | None = None) -> int:
            """Wait."""
            calls.append(f"wait {timeout}")
            if len(calls) == 1:
                raise KeyboardInterrupt
            if len(calls) == 2:
                raise subprocess.TimeoutExpired("app", 10)
            return 0

        def kill(self) -> None:
            """Kill."""
            calls.append("kill")

    monkeypatch.setattr(subprocess, "Popen", Interrupted)
    assert launch.run_app(None, 8501) == 0
    assert "kill" in calls


def test_st_82_without_the_extra_the_command_explains_how_to_install(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ST-82: without the extra the command explains how to install."""
    monkeypatch.setattr(launch, "missing_packages", lambda: ["streamlit"])
    result = CliRunner().invoke(app, ["ui"])
    assert result.exit_code == 2
    assert "regimekit[ui" in result.output


def test_st_82_cli_and_package_do_not_import_streamlit() -> None:
    """ST-82: cli and package do not import streamlit."""
    code = "import sys, regimekit, regimekit.cli; assert 'streamlit' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_st_82_app_starts_switches_modes_and_quits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """ST-82: app starts switches modes and quits."""
    monkeypatch.setenv(launch.WORKSPACE_ENV, str(tmp_path))
    monkeypatch.setenv("FRED_API_KEY", "secret-value-123")
    ended: list[bool] = []
    import os
    import threading

    monkeypatch.setattr(os, "_exit", lambda code: ended.append(True))
    monkeypatch.setattr(shell, "QUIT_DELAY_S", 0.05)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert [h.value for h in at.header] == ["Training"]
    texts = " ".join(c.value for c in at.sidebar.caption)
    assert "FRED_API_KEY: set" in texts
    assert "secret-value-123" not in str(at)
    at.sidebar.radio[0].set_value("Prediction").run()
    assert [h.value for h in at.header] == ["Prediction"]
    next(b for b in at.sidebar.button if b.label == "Quit").click().run()
    assert "stopped" in at.success[0].value
    for thread in threading.enumerate():
        if isinstance(thread, threading.Timer):
            thread.join(2)
    assert ended
