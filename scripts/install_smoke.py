"""Install smoke test (E17-T05 AC2): the built wheel installs in a fresh environment with `hsmmkit` from PyPI.

Builds the wheel (or takes one: `install_smoke.py path/to/regimekit-X.whl`), creates a clean virtual
environment with `uv`, installs the wheel (its `hsmmkit` dependency is resolved from PyPI, no git or TestPyPI
source), and checks from that environment (never from the source tree) that

* `regimekit` and `hsmmkit` import and report their versions (`hsmmkit>=0.5,<0.6`),
* `hsmmkit plugins list` shows every `regimekit` component as `loaded`,
* the finance presets write, validate and fit offline with the plain `hsmmkit` CLI,
* the `regimekit` CLI runs, and without the extra `ui` `regimekit ui` says how to install it,
* with `[ui]` installed, `regimekit ui` serves the app on localhost.

Needs network access (PyPI). Run by `nox -s install_smoke` and the nightly workflow.
"""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_COMPONENTS = 13  # clock, transform, source, 3 emissions, init, 4 metrics, 2 presets


def _run(cmd: list[str], *, cwd: Path | None = None) -> str:
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise SystemExit(f"FAILED: {' '.join(cmd)}\n{res.stdout[-1500:]}\n{res.stderr[-1500:]}")
    return res.stdout


def _serve(regimekit: str, work: Path) -> None:
    """Start `regimekit ui`, wait until the server answers and stop it."""
    with socket.socket() as probe:
        probe.bind(("localhost", 0))
        port = probe.getsockname()[1]
    command = [regimekit, "ui", "--workspace", str(work / "workspace"), "--port", str(port)]
    env = {**os.environ, "STREAMLIT_SERVER_HEADLESS": "true"}
    process = subprocess.Popen(command, cwd=work, env=env, start_new_session=True)
    try:
        deadline = time.monotonic() + 120
        while True:
            assert process.poll() is None, f"`regimekit ui` exited with {process.returncode}"
            try:
                with urllib.request.urlopen(f"http://localhost:{port}/_stcore/health", timeout=5) as reply:
                    assert reply.status == 200
                    break
            except OSError:
                assert time.monotonic() < deadline, "the app did not answer"
                time.sleep(1)
    finally:
        os.killpg(process.pid, signal.SIGINT)  # as Ctrl+C in the terminal
        process.wait(timeout=60)


def main(wheel: Path | None = None) -> None:
    """Run the smoke test; exits non-zero with the failing command's output on error."""
    with tempfile.TemporaryDirectory(prefix="regimekit_smoke_") as tmp:
        work = Path(tmp)
        if wheel is None:
            _run(["uv", "build", "--wheel", "--out-dir", str(work / "dist")], cwd=ROOT)
            wheel = next((work / "dist").glob("regimekit-*.whl"))
        venv = work / "venv"
        _run(["uv", "venv", "--python", "3.13", str(venv)])
        python = str(venv / "bin" / "python")
        _run(["uv", "pip", "install", "--python", python, str(wheel)])
        versions = _run(
            [python, "-c", "import hsmmkit, regimekit; print(regimekit.__version__, hsmmkit.__version__)"],
            cwd=work,
        ).split()
        regimekit_version, hsmmkit_version = versions
        assert hsmmkit_version.startswith("0.5."), f"hsmmkit {hsmmkit_version} is outside >=0.5,<0.6"
        print(f"regimekit {regimekit_version} with hsmmkit {hsmmkit_version} from PyPI")
        hsmmkit = str(venv / "bin" / "hsmmkit")
        listing = _run([hsmmkit, "plugins", "list"], cwd=work)
        rows = [line for line in listing.splitlines() if "regimekit" in line]
        assert len(rows) == EXPECTED_COMPONENTS, f"{len(rows)} regimekit components:\n{listing}"
        assert all(line.split()[-1] == "loaded" for line in rows), listing
        regimekit = str(venv / "bin" / "regimekit")
        _run([regimekit, "--help"], cwd=work)
        without = subprocess.run([regimekit, "ui"], cwd=work, capture_output=True, text=True, check=False)
        assert without.returncode == 2, without.stdout + without.stderr
        assert "regimekit[ui" in without.stderr, without.stderr
        _run([hsmmkit, "presets", "write", "finance/two_regime_sanity", str(work / "sanity")], cwd=work)
        config = next((work / "sanity").glob("*.yaml"))
        _run([hsmmkit, "validate-config", str(config)], cwd=work / "sanity")
        _run([hsmmkit, "--offline", "fit", str(config)], cwd=work / "sanity")
        _run(["uv", "pip", "install", "--python", python, f"{wheel}[ui]"])
        _serve(regimekit, work)
        print("install smoke test passed")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None)
