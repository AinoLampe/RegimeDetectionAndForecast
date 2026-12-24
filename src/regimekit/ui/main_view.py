"""The app shell (ST-82): mode switch, API key status and Quit."""

from __future__ import annotations

import os

import streamlit as st

from regimekit.ui import prediction_page, shell, training_page
from regimekit.ui.form import API_KEYS

MODES = ("Training", "Prediction")


def main() -> None:
    """Draw the app."""
    st.set_page_config(page_title="regimekit", layout="wide")
    if st.session_state.get("quit"):
        st.success("regimekit has stopped. You can close this window.")
        return
    jobs = shell.runner()
    with st.sidebar:
        st.title("regimekit")
        mode = st.radio("Mode", MODES, key="mode")
        st.caption(f"App folder: {jobs.workspace.root}")
        st.markdown("**API keys** (from the environment)")
        for name in API_KEYS:
            st.caption(f"{name}: {'set' if os.environ.get(name) else 'not set'}")
        st.button("Quit", on_click=shell.quit_app)
        shell.running_job()
        st.caption("Forecasts are model output, not investment advice.")
    if mode == "Training":
        training_page.render()
    else:
        prediction_page.render()
