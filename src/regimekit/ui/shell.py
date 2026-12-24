"""State shared by the pages: the workspace, the job runner and ending the app."""

from __future__ import annotations

import os
import threading

import streamlit as st

from regimekit.ui.jobs import Job, JobRunner
from regimekit.ui.launch import WORKSPACE_ENV
from regimekit.ui.workspace import Workspace

QUIT_DELAY_S = 1.0


@st.cache_resource(show_spinner=False)
def _runner(root: str) -> JobRunner:
    """One runner per workspace for the whole server process: one heavy job at a time."""
    return JobRunner(Workspace.open(root))


def runner() -> JobRunner:
    """The job runner of the app's workspace."""
    return _runner(str(Workspace.open(os.environ.get(WORKSPACE_ENV) or None).root))


def terminate() -> None:
    """End the server process (shortly, so that the page can still say goodbye)."""
    timer = threading.Timer(QUIT_DELAY_S, os._exit, args=(0,))
    timer.daemon = True
    timer.start()


def quit_app() -> None:
    """Stop the running job and the app."""
    runner().shutdown()
    st.session_state["quit"] = True
    terminate()


@st.fragment(run_every=1.0)
def progress(job: Job) -> None:
    """Log, elapsed time and Cancel of a running job; reruns the page when it ends."""
    if job.state != "running":
        st.rerun()
    st.info(f"Running: {job.elapsed:.0f} s elapsed")
    if st.button("Cancel", key=f"cancel_{job.path.name}"):
        runner().cancel()
        st.rerun()
    st.code(job.log(30) or "starting ...", language=None)


def show_job(job: Job) -> bool:
    """Show a running, failed or cancelled job; `True` when it is done and its results can be shown."""
    state = job.state
    if state == "running":
        progress(job)
        return False
    if state == "cancelled":
        st.warning("Cancelled. Nothing was saved.")
        return False
    if state == "failed":
        error = job.error()
        where = f" (setting `{error['path']}`)" if error.get("path") else ""
        st.error(f"{error['type']}{where}: {error['message']}")
        with st.expander("Log"):
            st.code(job.log(), language=None)
        return False
    return True
