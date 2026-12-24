"""Files of the app folder: CSV uploads, saved model bundles and saved predictions (ST-83, ST-86, ST-87)."""

from __future__ import annotations

import json
import shutil
import tempfile
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from hsmmkit.config.yaml_io import load_config
from hsmmkit.persistence.results import read_prepared
from hsmmkit.utils.errors import HsmmkitError
from ruamel.yaml import YAML

from regimekit.config import FinanceConfig
from regimekit.project import BUNDLE_SUFFIX, FinanceProject
from regimekit.providers.csv import CsvProvider
from regimekit.ui.form import to_yaml
from regimekit.ui.workspace import Workspace, check_name

UI_INFO = "ui.json"
BACKTEST_DIR = "backtest"
_BACKTEST_FILES = ("report.md", "backtest.json")


class ModelExistsError(ValueError):
    """A model of this name is already saved and overwriting was not confirmed."""


@dataclass(frozen=True)
class CsvInfo:
    """What an accepted CSV file holds."""

    name: str
    rows: int
    first: str
    last: str


def store_csv(
    workspace: Workspace,
    name: str,
    content: bytes,
    *,
    series: bool,
    adjusted: bool,
    folder: Path | None = None,
) -> CsvInfo:
    """Check an uploaded file and keep it as `<folder>/<name>.csv` in the layout of the `csv` provider.

    `folder` is `data/uploads` when not given.

    Price files need `time,close` (`time,adj_close` too when adjusted), series files `time,value`.

    Raises:
        ValueError: the name is not usable as a file name, or the file has the wrong columns or dates.
    """
    name = name.strip()
    if not name or any(c in name for c in '/\\:*?"<>|') or name.startswith("."):
        raise ValueError(f"{name!r} cannot be used as a file name")
    with tempfile.TemporaryDirectory(dir=workspace.data) as tmp:
        candidate = Path(tmp) / f"{name}.csv"
        candidate.write_bytes(content)
        provider = CsvProvider(tmp)
        try:
            if series:
                loaded: Any = provider.fetch_series(name, "1900-01-01", None)
            else:
                loaded = provider.fetch_prices([name], "1900-01-01", None, "1d", adjusted)
        except (HsmmkitError, ValueError, TypeError, KeyError) as exc:
            raise ValueError(str(exc)) from exc
        times = loaded.times
        if times is None or len(times) < 2:
            raise ValueError("the file needs at least two rows with a date in the column 'time'")
        folder = workspace.uploads if folder is None else folder
        folder.mkdir(parents=True, exist_ok=True)
        candidate.replace(folder / f"{name}.csv")  # atomic: a reader never sees half a file
    return CsvInfo(name, len(times), str(times[0])[:10], str(times[-1])[:10])


def csv_names(config: FinanceConfig) -> list[str]:
    """The files (without `.csv`) the `csv` provider reads for `config`."""
    primary = config.data.primary
    names = list(primary.symbols) if primary.provider == "csv" else []
    names += [c.series for c in config.data.covariates if c.provider == "csv"]
    return names


def missing_csv(config: FinanceConfig, folder: Path) -> list[str]:
    """CSV files `config` needs that are not in `folder`."""
    return [n for n in csv_names(config) if not (folder / f"{n}.csv").is_file()]


# --- saved models ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class SavedModel:
    """One bundle under `models/`; `error` is set when it cannot be described."""

    name: str
    path: Path
    symbols: tuple[str, ...] = ()
    n_states: int | None = None
    families: str = ""
    provider: str = ""
    trained_on: str = ""
    saved_at: str = ""
    error: str = ""


def model_path(workspace: Workspace, name: str) -> Path:
    """`models/<name>.rkmodel` for a valid name.

    Raises:
        ValueError: an invalid name.
    """
    return workspace.models / f"{check_name(name)}{BUNDLE_SUFFIX}"


def list_models(workspace: Workspace) -> list[SavedModel]:
    """Every bundle under `models/`, by name."""
    found = []
    names = workspace.models.glob(f"*{BUNDLE_SUFFIX}")
    for path in sorted(names, key=lambda p: p.name.removesuffix(BUNDLE_SUFFIX).lower()):
        if path.name.startswith("."):
            continue
        name = path.name.removesuffix(BUNDLE_SUFFIX)
        try:
            yaml = YAML(typ="safe")
            cfg = yaml.load(path / "config.resolved.yaml")
            manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
            info = path / UI_INFO
            if info.is_file():
                trained = json.loads(info.read_text(encoding="utf-8"))["trained_on"]
            else:  # a bundle written by the command line
                window = json.loads((path / "prep_stats.json").read_text(encoding="utf-8"))["train_window"]
                trained = f"training window {window[0][:10]} to {window[1][:10]}"
            model, source = cfg["model"], cfg["data"]["source"]
            found.append(
                SavedModel(
                    name=name,
                    path=path,
                    symbols=tuple(source.get("symbols", ())),
                    n_states=model["n_states"],
                    families=f"{model['emission']['family']} / {model['duration']['family']}",
                    provider=str(source.get("provider", source.get("kind", ""))),
                    trained_on=trained,
                    saved_at=str(manifest.get("created_at", ""))[:19],
                )
            )
        except Exception as exc:  # any broken bundle is listed, not fatal
            found.append(SavedModel(name=name, path=path, error=f"{type(exc).__name__}: {exc}"))
    return found


def _replace_dir(new: Path, target: Path) -> None:
    """Move `new` to `target`, keeping the old `target` until the move has worked."""
    old = target.with_name(f".{target.name}.{uuid.uuid4().hex[:8]}.old")
    if target.exists():
        target.rename(old)
    try:
        new.rename(target)
    except OSError:
        if old.exists():
            old.rename(target)
        raise
    shutil.rmtree(old, ignore_errors=True)


def save_model(
    workspace: Workspace,
    fit_job: Path,
    name: str,
    *,
    overwrite: bool = False,
    backtest_job: Path | None = None,
) -> Path:
    """Write the model of a finished fit job to `models/<name>.rkmodel` through `FinanceProject.save`.

    The CSV files of a model that reads local data are copied to `data/models/<name>/` (with `config.yaml`,
    for the command line), because a bundle does not record where relative paths pointed.

    Raises:
        ValueError: an invalid name.
        ModelExistsError: the name is taken and `overwrite` is false.
        HsmmkitError, OSError: the bundle cannot be written.
    """
    target = model_path(workspace, name)
    if target.exists() and not overwrite:
        raise ModelExistsError(f"a model called {name!r} already exists")
    config = load_config(fit_job / "config.yaml", FinanceConfig)
    assert isinstance(config, FinanceConfig)
    config.project.name = name
    config_dir = Path(json.loads((fit_job / "job.json").read_text(encoding="utf-8"))["config_dir"])
    fit = FinanceProject.load(fit_job / "model.rkmodel")
    data = read_prepared(fit_job / "prepared.parquet")

    workspace.models.mkdir(parents=True, exist_ok=True)
    draft = workspace.models / f".{uuid.uuid4().hex[:8]}{BUNDLE_SUFFIX}"
    try:
        FinanceProject(config, config_dir=config_dir).save(fit, draft, data)
        first, last = str(data.times[0])[:10], str(data.times[-1])[:10]
        (draft / UI_INFO).write_text(
            json.dumps({"trained_on": f"{first} to {last} ({len(data.times)} rows)"}), encoding="utf-8"
        )
        if backtest_job is not None:
            out = backtest_job / "out"
            (draft / BACKTEST_DIR).mkdir()
            for file in [*out.glob("*.parquet"), *(out / n for n in _BACKTEST_FILES)]:
                if file.is_file():
                    shutil.copyfile(file, draft / BACKTEST_DIR / file.name)
        files = csv_names(config)
        if files:
            data_folder = workspace.model_data(name)
            data_draft = data_folder.with_name(f".{uuid.uuid4().hex[:8]}")
            data_draft.mkdir(parents=True)
            for stem in files:
                shutil.copyfile(config_dir / f"{stem}.csv", data_draft / f"{stem}.csv")
            (data_draft / "config.yaml").write_text(to_yaml(config), encoding="utf-8")
            _replace_dir(data_draft, data_folder)
        _replace_dir(draft, target)
    finally:
        shutil.rmtree(draft, ignore_errors=True)
    return target


# --- predictions -------------------------------------------------------------------------------------


def save_predictions(workspace: Workspace, job: Path, models: Sequence[str]) -> Path:
    """Copy the outputs of a prediction job to `predictions/<timestamp>/<model>/`."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    folder = workspace.predictions / stamp
    counter = 1
    while folder.exists():
        counter += 1
        folder = workspace.predictions / f"{stamp}-{counter}"
    for name in models:
        shutil.copytree(job / "out" / name, folder / name)
    return folder


def zip_predictions(job: Path, models: Iterable[str]) -> bytes:
    """A zip file of the outputs of a prediction job (`<model>/<file>`)."""
    import io
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in models:
            for file in sorted((job / "out" / name).rglob("*")):
                if file.is_file():
                    archive.write(file, f"{name}/{file.relative_to(job / 'out' / name)}")
    return buffer.getvalue()
