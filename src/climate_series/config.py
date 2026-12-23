"""Loading of the YAML configuration files."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REQUIRED = ["data_dir", "output_dir", "variables", "fft", "mstl", "hurst", "lyapunov", "plots", "grid"]


@dataclass
class Config:
    raw: dict[str, Any]
    root: Path

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.raw.get(key, default)

    def resolve(self, path: str | Path) -> Path:
        """Path relative to the project root."""
        return (self.root / path).resolve()

    @property
    def data_dir(self) -> Path:
        return self.resolve(self.raw["data_dir"])

    @property
    def output_dir(self) -> Path:
        return self.resolve(self.raw["output_dir"])


def load_config(path: str | Path, root: str | Path | None = None) -> Config:
    """Read a YAML file. Relative paths in it are resolved against ``root``,
    which defaults to the current working directory."""
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    missing = [k for k in REQUIRED if k not in raw]
    if missing:
        raise KeyError(f"{path}: missing keys {missing}")
    if isinstance(raw["variables"], str):
        raw["variables"] = [raw["variables"]]
    return Config(raw=raw, root=Path(root) if root else Path.cwd())
