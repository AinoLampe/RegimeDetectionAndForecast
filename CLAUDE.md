# CLAUDE.md — RegimeDetectionAndForecast (Python package `regimekit`)

This repository is called **RegimeDetectionAndForecast**. The Python package, distribution and CLI inside it are
called **`regimekit`**: the finance application for market-regime detection and probabilistic return forecasting.
Since E10-T09 it is a pure application on top of the domain-neutral library **`hsmmkit`** (its own repository,
published on PyPI; `hsmmkit>=0.5,<0.6`). The library holds the model, engines, estimators, inference, evaluation,
persistence, config core and CLI factory; this repository holds only what is finance-specific.

- **Part I** (E0–E9) built the whole framework here (`v0.1.0`, `v0.2.0`). **Part II** split the core out
  (E10-T01…T08, done) and extends it in `hsmmkit` (E10-T10 … E17-T04, done there).
- **Remaining work in this repository:** the owner's release steps for `0.5.0` (E10-T09, E11-T07, E11-T09,
  E16-T06 done; E17-T05 prepared, see `spec/STATUS.md` and `docs/releases/0.5.0.md`) and tickets from the Jira
  project `ST` (the first: ST-81, the local app `regimekit.ui`, ADR-0029). `hsmmkit` tickets belong to `hsmmkit`:
  if asked to implement one, stop and say so.

The ticket overviews stay binding for conventions that still apply (testing, tolerances, DoD); the historical
Part I tickets are history.

@spec/tickets/00-OVERVIEW-build-order-and-conventions.md
@spec/tickets/10-OVERVIEW-part2-build-order-and-conventions.md

## 1. Sources of truth and precedence

| Path | Role |
|---|---|
| `spec/tickets/<ID>-*.md` | The unit of work. Self-contained (Context, Creates, Acceptance criteria, Tests). |
| `spec/tickets/00-OVERVIEW…`, `10-OVERVIEW…` | Conventions (§4 / §5), tolerances, build order, index. Never edit. |
| `spec/concept/extensions.md` | Part II concept v1.2, the concept for E10–E17. Never edit. |
| `spec/concept/regimekit_concept.md` | Part I concept. Read only when a ticket is ambiguous. Never edit. |
| `spec/STATUS.md` | Progress ledger you maintain (§8). |
| `hsmmkit` docs (<https://pypi.org/project/hsmmkit/>, its `docs/`) | The real public API of the library. The installed `hsmmkit` wins over ticket text. |

Precedence, highest first: (1) this file, (2) the Part II overview (§5, §10), (3) `extensions.md` for Part II
semantics, (4) the ticket for what the concepts leave open. Where a ticket text contradicts the real `hsmmkit` API
or an `hsmmkit` decision, follow this precedence; if it is unclear which reading is right, stop (§7).
Ticket corrections go in a separate commit `docs(spec): align <ID> with concept §x.y`, logged in STATUS → "Spec
fixes".

Naming in tickets: "repository"/"repo" + `RegimeDetectionAndForecast` is this repository; everything else called
`regimekit` is the package, distribution or CLI.

## 2. Commands

```bash
uv sync --all-groups                                     # never pip
uv run nox -s lint types tests                           # full gate; must be green before merging a ticket
uv run pytest tests/<layer>/test_e11_t07_*.py -x -q      # fast loop on the current ticket
uv run ruff format . && uv run ruff check --fix .
uv run mypy
uv run python scripts/check_package_coverage.py          # per-package ≥ 85 % (after a --cov run)
uv run nox -s docs                                       # regenerate the config reference + mkdocs build --strict
uv run nox -s examples                                   # tutorial notebook, offline (slow)
uv run nox -s slow                                       # -m slow, weekly
uv run pytest tests/golden/test_e10_t01_v0_2_0.py -q     # v0.2.0 golden values, bitwise
```

- The nox sessions set `REGIMEKIT_TYPECHECK=1`, `HSMMKIT_TYPECHECK=1` (the library's switch) and
  `JAX_PLATFORMS=cpu`. The default pytest run excludes `slow`, `live`, `benchmark` and `gpu`. Every test of this
  repository carries the marker `finance` (core tests live in `hsmmkit`).
- Add dependencies only with `uv add` / `uv add --group dev`. Never edit `uv.lock` by hand. `hsmmkit` is pinned
  with a minor range (`>=0.5,<0.6`).

## 3. Decisions

### 3.1 Layout and names

- Package layout (flat since E10-T09; there is **no** `regimekit.finance` shim): `regimekit.{providers, cache,
  clocks, transforms, quality, emission (gbm, msgarch), strategies, metrics, init, persistence, report, views,
  config, project, cli, errors, presets, ui}`; the components are registered through `hsmmkit.<kind>` entry points
  declared in `pyproject.toml` (provenance `regimekit`); `regimekit.Project` is `FinanceProject`.
- `hsmmkit` names apply to `hsmmkit` only. Here: `RegimekitError` (an alias of `hsmmkit.HsmmkitError`),
  `ProviderError(hsmmkit.DataError)` with exit code 5, `REGIMEKIT_TYPECHECK`, `.rkmodel` bundles (`FinanceProject.save`
  rewrites the library's `.hsmm`), the `regimekit` CLI built with `hsmmkit.cli.app.build_app`.
- Never reintroduce core code here. If something generic is missing, record a precise request for `hsmmkit` in
  STATUS (BLOCKED) instead of copying code.
- Config: `FinanceConfig` (schema version 2, `SCHEMA_ID = "regimekit"`, automatic v1 → v2 migration) subclasses
  `hsmmkit.config.schema.ProjectConfig`. Each field addition updates the JSON-Schema test and the resolved-dump
  test in the same ticket.
- ADR numbers: next free number is **0030** (0029: local UI) (check both repositories). 0014–0016 describe the split and the
  extension points; 0017–0021 and 0024–0027 live in `hsmmkit`.
- Index and range conventions: code index `t` (0-based) = math step `t+1`; segments `(start, end, regime)` have
  `end` inclusive, windows/folds/slices `end` exclusive; `phase_of` is 1-based.
- RNG: `key_for(seed, *ids)` takes ints only (`hsmmkit.utils.rng`).
- `changelog.d/<ID>.<feature|bugfix|doc|removal|misc>.md` for every user-visible change.

### 3.2 Baseline: the v0.2.0 golden values

- `tests/golden/v0_2_0/` is the reference for every ticket here. **Never regenerate them to make a test pass.**
  Regenerating is allowed only after a toolchain change (JAX/NumPy/backend, or an `hsmmkit` release that changes
  rounding) with the owner's approval, recorded in the golden `manifest.json` and in STATUS.
- Golden values are CPU dependent; they are computed with the instruction set capped (`scripts/golden_env.py`).
  The `Golden` workflow (`workflow_dispatch`, `regenerate: false`) runs the test on a runner.
- `FinanceProject.decode` computes `filtered` with `softmax(log_alpha) @ C` (the 0.1.x/0.2.x formula): `hsmmkit` ≥ 0.4
  evaluates it row by row, which changes the last bit (owner decision, E10-T09).

## 4. Invariants

1. `regimekit` imports `hsmmkit` through its public API only; `hsmmkit` never imports `regimekit`.
2. Components are registered, never monkey-patched (extension rule D24). Registration is through the
   `hsmmkit.<kind>` entry points of `pyproject.toml` (E16-T06); `import regimekit` registers nothing.
3. No NaN/Inf leaves a public function (→ `NumericalError`); errors carry `path=`.
4. No new runtime dependency without an ADR. Dev-group additions need a one-line reason in the commit body.
5. No literal `252` outside `clocks.py`.

## 5. Testing rules

- Test functions are prefixed with the ticket id in snake case: `test_e11_t07_…`; files as listed under the
  ticket's "Creates". Directories: `tests/{finance,unit,integration,property,golden,contract,spikes,live,helpers,fixtures,reference}`.
- Tolerances come from the overviews (Part I §4.7, Part II §5.7). **Never loosen a tolerance, add retries, shrink
  sample sizes, regenerate golden values or skip/xfail/delete a test to get green.**
- No network in default tests; providers take injectable downloaders/clocks. Tests never touch `~/.cache` — use
  `tmp_path`. Fixtures are synthetic or trimmed to a few rows; raw provider data is never committed (NFR-08).
- Every `regimekit` component (clock, source, family, metric) is parametrized into the `hsmmkit.testing` contract
  suites. The installed `hsmmkit` wheel does not ship its own `tests/` directory: do not use paths relative to it.

## 6. Definition of Done

Part I overview §4.8 and Part II overview §5.8 apply. In addition: every acceptance criterion maps to a named test
or is marked in STATUS with what was verified locally; the v0.2.0 golden test is green; a `changelog.d/` fragment
exists; `spec/STATUS.md` is updated; code that a ticket replaces or moves is removed in that ticket.

## 7. Stop and mark BLOCKED (with a precise question and the evidence)

- Ticket and concept disagree and it is unclear which reading is right.
- An acceptance criterion looks unattainable.
- A new runtime dependency seems necessary.
- The spec is silent on something that affects public API, config schema or numerical results.
- The same failure survives three distinct fix attempts.
- A v0.2.0 golden value changes and the cause is not a documented toolchain change (the owner decides).
- The ticket belongs to the `hsmmkit` repository, or needs a change there (never modify or push to `hsmmkit`).
- A step would push to another repository, create a tag or release, or rewrite history.

## 8. Git workflow and STATUS

- Branch per ticket from `main`: `feat/<ID>-<slug>`. Local sessions close with a squash merge on `main` unless the
  owner asked for a pull request. **Cloud sessions:** push the ticket branch and open a pull request against `main`;
  merge only when all checks are green. Never push to `main`.
- PR description: `Requirements / Acceptance (AC → test) / Golden / Deviations`.
- **Never tag, publish or create releases**, never delete branches, never push to another repository, unless the
  owner asks in the current session. Never commit caches, `runs/`, `.env`, API keys or raw provider data.
- `FRED_API_KEY`, `STOOQ_API_KEY`, `TIINGO_API_KEY` come from the environment only: never hardcode, log or write
  them. Other env vars: `REGIMEKIT_TYPECHECK`, `HSMMKIT_TYPECHECK`, `CI`, `JAX_PLATFORMS`.
- `spec/STATUS.md` sections: Tickets, Handoff, Blocked / needs owner, Spec fixes, Findings for the owner,
  Follow-ups, Needs CI / network / GPU, Measurements. Keep it current at every ticket.

## 9. Decide yourself

Private helper structure, internal names consistent with the overviews and this file, test organisation, order of
work inside a ticket, small refactors in modules the ticket touches, and choices a ticket leaves open. Record
non-obvious choices in STATUS.

## 10. JAX gotchas

- `jnp.where` does not stop NaN gradients from the untaken branch: sanitize the input too ("double where").
- x64 must be on before any array exists: `import regimekit` (or `hsmmkit`) first (`tests/conftest.py` does).
- `jax.devices("gpu")` raises when no GPU backend exists; catch it.
- Bitwise golden tests: a refactor that reorders floating-point operations breaks them; keep the operation order of
  the code you move, and reuse `hsmmkit` helpers instead of re-deriving formulas.
- Run pytest with at most `-n 2` (XLA runs out of memory with more workers on a 16 GB VM; "Failed to materialize
  symbols" / xdist "node down" crashes are not code defects: rerun the file with `-n 0`).
