"""The command `regimekit ui` (ST-82): start the Streamlit app on localhost."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import typer

INSTALL_HINT = "the app needs the extra `ui`: pip install 'regimekit[ui,providers]'"
WORKSPACE_ENV = "REGIMEKIT_WORKSPACE"
DEFAULT_PORT = 8501


def missing_packages() -> list[str]:
    """Packages of the extra `ui` that are not installed."""
    return [name for name in ("streamlit", "matplotlib") if importlib.util.find_spec(name) is None]


def command(port: int) -> list[str]:
    """The `streamlit run` command line: localhost only, no telemetry, no e-mail prompt."""
    app = Path(__file__).with_name("app.py")
    return [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app),
        "--server.address=localhost",
        f"--server.port={port}",
        "--server.showEmailPrompt=false",
        "--server.fileWatcherType=none",
        "--browser.gatherUsageStats=false",
        "--client.toolbarMode=minimal",
    ]


def run_app(workspace: Path | None, port: int) -> int:
    """Run the app until it quits; returns its exit code."""
    env = dict(os.environ)
    if workspace is not None:
        env[WORKSPACE_ENV] = str(Path(workspace).expanduser().resolve())
    process = subprocess.Popen(command(port), env=env)
    try:
        return process.wait()
    except KeyboardInterrupt:  # Ctrl+C reaches the app as well
        try:
            process.wait(timeout=10)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            process.kill()
            process.wait()
        return 0


def add_ui(app: typer.Typer) -> None:
    """Register `ui`."""

    @app.command("ui")
    def ui_cmd(
        workspace: Path | None = typer.Option(  # noqa: B008
            None, "--workspace", help="App folder with models/, data/, predictions/ (default ~/regimekit)."
        ),
        port: int = typer.Option(DEFAULT_PORT, "--port", min=1, max=65535, help="Port on localhost."),
    ) -> None:
        """Start the local web app for training and prediction."""
        if missing_packages():
            typer.echo(f"error: {INSTALL_HINT}", err=True)
            raise typer.Exit(2)
        raise typer.Exit(run_app(workspace, port))
