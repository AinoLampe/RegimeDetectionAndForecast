"""Background jobs: one worker process per fit, backtest or prediction, with log and cancel (ST-84).

A job is a folder `data/jobs/<id>/` holding `job.json` (what to do), `config.yaml`, `log.txt`, the results
and `status.json` (written by the worker when it ends). The worker is a fresh interpreter
(`python -m regimekit.ui.worker`), which behaves the same on Windows and Linux. It reads its standard
input and stops when the app, which holds the other end, is gone.
"""

from __future__ import annotations

import atexit
import contextlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from regimekit.ui.form import API_KEYS, DEFAULT_CACHE, to_yaml
from regimekit.ui.workspace import Workspace

State = Literal["running", "done", "failed", "cancelled"]
Kind = Literal["fit", "backtest", "predict"]
KEEP_JOBS = 8
LOG_TAIL = 200


class BusyError(RuntimeError):
    """Another job is still running."""


def scrub(text: str, env: Mapping[str, str] | None = None) -> str:
    """`text` without the values of the API key variables."""
    env = os.environ if env is None else env
    for name in API_KEYS:
        value = env.get(name)
        if value and len(value) >= 4:
            text = text.replace(value, f"<{name}>")
    return text


@dataclass
class Job:
    """One worker process and its folder."""

    kind: Kind
    path: Path
    process: subprocess.Popen[bytes]
    started: float
    finished: float | None = None
    cancelled: bool = False
    _final: State | None = None

    @property
    def state(self) -> State:
        """`running`, `done`, `failed` or `cancelled`."""
        if self.cancelled:
            return "cancelled"
        if self.process.poll() is None:
            return "running"
        if self.finished is None:
            self.finished = time.monotonic()
        if self._final is None:
            self._final = "done" if self.status().get("state") == "done" else "failed"
        return self._final

    @property
    def elapsed(self) -> float:
        """Seconds since the start (up to the end of a finished job)."""
        end = self.finished
        if end is None:
            end = time.monotonic()
        return end - self.started

    def status(self) -> dict[str, Any]:
        """What the worker reported (empty while it runs or when it crashed)."""
        try:
            loaded: dict[str, Any] = json.loads((self.path / "status.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return loaded

    def log(self, lines: int = LOG_TAIL) -> str:
        """The last `lines` of the log."""
        try:
            text = (self.path / "log.txt").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        return scrub("\n".join(text.splitlines()[-lines:]))

    def error(self) -> dict[str, Any]:
        """`{type, message, path, field}` of a failed job."""
        error = self.status().get("error")
        if error:
            return dict(error)
        code = self.process.poll()
        return {
            "type": "ProcessError",
            "message": f"the job process ended unexpectedly (exit code {code}); see the log",
            "path": None,
            "field": "",
        }

    def results(self, name: str = "results.json") -> dict[str, Any]:
        """A JSON result file of a finished job."""
        loaded: dict[str, Any] = json.loads((self.path / name).read_text(encoding="utf-8"))
        return loaded


def _snapshot_inputs(job: Path, body: dict[str, Any], config: Any) -> None:  # noqa: ANN401
    """Give the job its own copy of the local files it reads, so that a later upload cannot change them."""
    if config is not None and "config_dir" in body:
        primary = config.data.primary
        names = list(primary.symbols) if primary.provider == "csv" else []
        names += [c.series for c in config.data.covariates if c.provider == "csv"]
        inputs = job / "inputs"
        inputs.mkdir()
        for name in names:
            source = Path(body["config_dir"]) / f"{name}.csv"
            if source.is_file():
                shutil.copyfile(source, inputs / f"{name}.csv")
        body["config_dir"] = str(inputs)
    if body.get("new_files"):
        folder = job / "new"
        folder.mkdir()
        copies = {}
        for name, source in body["new_files"].items():
            copies[name] = str(shutil.copyfile(source, folder / f"{name}.csv"))
        body["new_files"] = copies


class JobRunner:
    """Starts one heavy job at a time in a workspace."""

    def __init__(self, workspace: Workspace) -> None:
        """Manage the jobs of `workspace`; running jobs are stopped when the interpreter exits."""
        self.workspace = workspace
        self.current: Job | None = None
        self._lock = threading.Lock()
        atexit.register(self.shutdown)

    @property
    def busy(self) -> bool:
        """Whether a job is running."""
        return self.current is not None and self.current.state == "running"

    def start(
        self,
        kind: Kind,
        payload: Mapping[str, Any],
        *,
        config: Any = None,  # noqa: ANN401  (a FinanceConfig)
        env: Mapping[str, str] | None = None,
    ) -> Job:
        """Write the job folder and start the worker.

        Raises:
            BusyError: a job is already running.
        """
        with self._lock:
            if self.busy:
                raise BusyError("another job is still running; wait for it or cancel it")
            self.cleanup(KEEP_JOBS - 1)
            job_id = f"{datetime.now():%Y%m%d-%H%M%S}-{kind}-{uuid.uuid4().hex[:6]}"
            path = self.workspace.jobs / job_id
            path.mkdir(parents=True)
            body = {"kind": kind, "workspace": str(self.workspace.root), **payload}
            _snapshot_inputs(path, body, config)
            (path / "job.json").write_text(json.dumps(body), encoding="utf-8")
            if config is not None:
                (path / "config.yaml").write_text(to_yaml(config), encoding="utf-8")
            child_env = dict(os.environ if env is None else env)
            child_env.update(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg", NO_COLOR="1")
            with (path / "log.txt").open("wb") as log:
                process = subprocess.Popen(
                    [sys.executable, "-m", "regimekit.ui.worker", str(path)],
                    stdin=subprocess.PIPE,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=child_env,
                )
            self.current = Job(kind, path, process, time.monotonic())
            return self.current

    def cancel(self) -> None:
        """Stop the running job; a cancelled fit leaves nothing in `models/`."""
        job = self.current
        if job is None or job.process.poll() is not None:
            return
        job.cancelled = True
        job.process.terminate()
        try:
            job.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            job.process.kill()
            job.process.wait(timeout=10)
        job.finished = time.monotonic()

    def shutdown(self) -> None:
        """Cancel the running job and close the pipe to it."""
        self.cancel()
        if self.current is not None and self.current.process.stdin is not None:
            with contextlib.suppress(OSError):
                self.current.process.stdin.close()

    def cleanup(self, keep: int) -> None:
        """Remove all but the newest `keep` job folders (never the running one)."""
        if not self.workspace.jobs.is_dir():
            return
        folders = sorted((p for p in self.workspace.jobs.iterdir() if p.is_dir()), key=lambda p: p.name)
        running = self.current.path if self.busy and self.current is not None else None
        for folder in folders[: max(len(folders) - keep, 0)]:
            if folder != running:
                shutil.rmtree(folder, ignore_errors=True)


def for_job(config: Any, workspace: Workspace) -> Any:  # noqa: ANN401  (FinanceConfig -> FinanceConfig)
    """A copy of `config` for a job of the app: the app's cache folder, fresh reads of local files."""
    copy = config.model_copy(deep=True)
    cache = copy.data.cache
    if cache.dir.as_posix() == DEFAULT_CACHE:
        cache.dir = workspace.cache
    providers = [copy.data.primary.provider, *(c.provider for c in copy.data.covariates)]
    if "csv" in providers:  # the cache is keyed by symbol, so a new upload must not be served from it
        cache.max_age_days = 0
    return copy
