# Install

regimekit needs Python 3.13 or newer and is installed with [uv](https://docs.astral.sh/uv/) (pip is not
supported for development). JAX runs on the CPU by default.

## From PyPI

```bash
uv add regimekit            # or: uv pip install regimekit; installs hsmmkit>=0.5,<0.6 from PyPI as well
uv add "regimekit[providers]"   # with the network data providers
regimekit --help && hsmmkit plugins list
```

!!! note
    Publishing `regimekit` to PyPI is a separate, owner-triggered step (see `docs/releases/0.5.0.md`). Until the
    release is published, install the wheel attached to the GitHub Release of the tag `v0.5.0`
    (`uv pip install regimekit-0.5.0-py3-none-any.whl`) or build from source; `hsmmkit` comes from PyPI either way.

`hsmmkit` is a normal dependency (a minor-range pin: `regimekit` 0.5 works with `hsmmkit` 0.5.x). Upgrading from
0.1.x / 0.2.x: see the [migration guide](../migration-0.2-to-0.5.md).

## From source

```bash
git clone <repository-url> regimekit && cd regimekit
uv sync --all-groups        # runtime + dev tools (pytest, ruff, mypy, mkdocs, ...)
uv run regimekit --help
```

For use without the dev tools: `uv sync` installs only the runtime dependencies.

## Optional extras

| Extra | Adds | Install |
|---|---|---|
| `providers` | `yfinance`, `curl_cffi`, `pandas-datareader`, `fredapi` (the network data providers) | `uv sync --extra providers` |
| `ui` | `streamlit`, `matplotlib` (the [local app](ui.md), `regimekit ui`) | `uv sync --extra ui` |
| `gpu` | `jax[cuda12]` | `uv sync --extra gpu` (CUDA 12, Linux) |

Bayesian estimation (NUTS, Gibbs) is an `hsmmkit` extra: `uv add "hsmmkit[bayes]"` (the old `regimekit[mcmc]`
extra is gone).

The `csv` provider needs no extra: it reads local files, which is how the tutorial and CI run offline.
FRED series need a `FRED_API_KEY` environment variable; keys are read from the environment only and never
written to configs, caches or logs (see the [providers guide](providers.md)).

## GPU

`estimation.device: auto` uses a GPU when JAX finds one and the CPU otherwise; `--device gpu` without a GPU
backend fails with a `NumericalError` (exit code 4). CUDA wheels exist for Linux only: on Windows use WSL2.
GPU tests are marked `gpu` and are not part of the default test run.

## Verify the installation

```bash
uv run regimekit selftest
```

fits simulated data twice on your backend in about a minute and exits non-zero unless the fits are finite
and bitwise reproducible (see [Validation](validation.md)).
