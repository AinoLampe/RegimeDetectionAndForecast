"""The app folder (default `~/regimekit`): `models/`, `data/` and `predictions/` (ST-82)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DIR = "~/regimekit"
_NAME = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9 _.\-]{0,78}[A-Za-z0-9_\-])?")
_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(10)), *(f"lpt{i}" for i in range(10))}


def check_name(name: str) -> str:
    """`name` if it is usable as a file name on Windows and Linux, else `ValueError`."""
    if not _NAME.fullmatch(name) or name.split(".")[0].strip().lower() in _RESERVED:
        raise ValueError(
            "use 1-80 letters, digits, spaces, '_', '-' or '.', starting with a letter or digit "
            "and not ending in '.' or a space"
        )
    return name


@dataclass(frozen=True)
class Workspace:
    """The folders of the app below `root`."""

    root: Path

    @classmethod
    def open(cls, root: Path | str | None = None) -> Workspace:
        """The workspace at `root` (default `~/regimekit`), with its folders created on first use."""
        workspace = cls(Path(root or DEFAULT_DIR).expanduser().resolve())
        for folder in (workspace.models, workspace.data, workspace.predictions):
            folder.mkdir(parents=True, exist_ok=True)
        return workspace

    @property
    def models(self) -> Path:
        """Saved `.rkmodel` bundles."""
        return self.root / "models"

    @property
    def data(self) -> Path:
        """Data files: CSV uploads, the provider cache and job folders."""
        return self.root / "data"

    def model_data(self, name: str) -> Path:
        """`data/models/<name>`: the files of a saved model that reads local data."""
        return self.data / "models" / name

    @property
    def predictions(self) -> Path:
        """Saved predictions."""
        return self.root / "predictions"

    @property
    def uploads(self) -> Path:
        """Uploaded CSV files that are not yet tied to a saved model."""
        return self.data / "uploads"

    @property
    def cache(self) -> Path:
        """The provider cache of the app."""
        return self.data / "cache"

    @property
    def jobs(self) -> Path:
        """One folder per background job."""
        return self.data / "jobs"
