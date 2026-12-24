# ADR-0029: A local Streamlit app as the optional extra `ui`

## Context

The application was usable only through YAML files, the CLI and Python. Users who train models and read
predictions want forms, progress and charts on their own PC (Jira ST-81). The repository had no UI and no web
dependency.

## Decision

- The app is the sub-package `regimekit.ui` in this repository, installed with `regimekit[ui]` and started with
  `regimekit ui`.
- **Streamlit** (with `matplotlib` for the charts) is the toolkit: a local web app in the browser, bound to
  `localhost`, telemetry off, no build step, testable headlessly (`streamlit.testing`). Base installs and the CLI
  do not import it.
- The app computes nothing: it builds a `FinanceConfig` and calls `FinanceProject`. It offers curated forms
  (emissions gbm, student_t, ou, merton; durations negbin, geometric, lognormal, gamma); everything else is
  reached by importing YAML, whose unshown settings are kept.
- Fits, backtests and predictions run in a separate worker process, one at a time, so that they can be
  cancelled and cannot block the page. The worker ends when the app does.
- API keys come only from environment variables; the app never asks for, stores or logs them.
- Saved models are ordinary `.rkmodel` bundles under an app folder (default `~/regimekit`). A model trained on
  CSV data gets a copy of its files under `data/models/<name>/`, because a bundle does not record where relative paths
  pointed.

## Alternatives

A native desktop toolkit (Qt, Tk) means far more layout code and packaging for the same forms; a web framework
with a separate front end (FastAPI plus JavaScript) adds a second language and a build step.

## Consequences

Two new optional runtime dependencies. No multi-user, remote or authenticated use. Spawned processes and file
replacement differ between Windows and Linux, so the UI tests also run on Windows in CI.

## Status

accepted
