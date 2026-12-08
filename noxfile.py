"""Nox sessions for regimekit's quality gates.

Sessions run inside the project's own uv-managed environment (`uv run ...`) rather than
nox-managed virtualenvs, so `uv sync --all-groups` is the single source of truth for
dependencies.
"""

import os

import nox

# `HSMMKIT_TYPECHECK` is read by the library, `REGIMEKIT_TYPECHECK` is kept for the application.
_ENV = {"REGIMEKIT_TYPECHECK": "1", "HSMMKIT_TYPECHECK": "1", "JAX_PLATFORMS": "cpu"}

nox.options.default_venv_backend = "none"
nox.options.reuse_existing_virtualenvs = True


@nox.session
def lint(session: nox.Session) -> None:
    """Ruff lint + format check."""
    session.run("uv", "run", "ruff", "check", ".", external=True)
    session.run("uv", "run", "ruff", "format", "--check", ".", external=True)


@nox.session
def types(session: nox.Session) -> None:
    """Mypy strict on src/."""
    session.run("uv", "run", "mypy", external=True)


@nox.session
def tests(session: nox.Session) -> None:
    """Fast test suite with coverage (excludes slow/live/benchmark/gpu)."""
    env = dict(os.environ, **_ENV)
    session.run(
        "uv",
        "run",
        "pytest",
        "-n",
        "auto",
        "--cov",
        "--cov-report=json",
        "--cov-report=term-missing",
        env=env,
        external=True,
    )
    session.run("uv", "run", "python", "scripts/check_package_coverage.py", env=env, external=True)


@nox.session
def slow(session: nox.Session) -> None:
    """Slow finance tests (`-m slow`: multi-series sigma recovery; the weekly CI job)."""
    env = dict(os.environ, **_ENV)
    session.run(
        "uv",
        "run",
        "pytest",
        "-m",
        "slow",
        "--ignore=tests/integration/test_e8_t03_notebook.py",
        "--ignore=tests/integration/test_e17_t05_tutorial.py",
        env=env,
        external=True,
    )


@nox.session
def examples(session: nox.Session) -> None:
    """Execute the tutorial notebook and the finance tutorial script offline on synthetic data (minutes)."""
    env = dict(os.environ, **_ENV)
    session.run(
        "uv",
        "run",
        "pytest",
        "-m",
        "slow",
        "tests/integration/test_e8_t03_notebook.py",
        "tests/integration/test_e17_t05_tutorial.py",
        env=env,
        external=True,
    )


@nox.session
def install_smoke(session: nox.Session) -> None:
    """Build the wheel, install it with `hsmmkit` from PyPI into a fresh venv and check it (needs network)."""
    session.run("uv", "run", "python", "scripts/install_smoke.py", external=True)


@nox.session
def docs(session: nox.Session) -> None:
    """Regenerate the config reference from the schema, then a strict mkdocs build."""
    session.run("uv", "run", "python", "scripts/gen_config_reference.py", external=True)
    session.run("uv", "run", "mkdocs", "build", "--strict", external=True)
