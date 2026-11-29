from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "experiment.yaml"


@dataclass(frozen=True)
class Config:
    seed: int
    raw_dir: Path
    artifacts_dir: Path
    metrics_dir: Path
    figures_dir: Path
    test_size: float
    n_splits: int
    spatial_group: str
    anchors: tuple[float, float, float]
    cuts: tuple[float, float]
    target_recall: float
    models: dict[str, dict[str, Any]]
    tuning: dict[str, Any]
    primary_model: str
    interpret: dict[str, Any]

    def ensure_dirs(self) -> None:
        for d in (self.artifacts_dir, self.metrics_dir, self.figures_dir):
            d.mkdir(parents=True, exist_ok=True)


def load_config(path: str | Path | None = None) -> Config:
    raw = yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text())
    paths = {k: ROOT / v for k, v in raw["paths"].items()}
    return Config(
        seed=int(raw["seed"]),
        test_size=float(raw["split"]["test_size"]),
        n_splits=int(raw["cv"]["n_splits"]),
        spatial_group=raw["cv"]["spatial_group"],
        anchors=tuple(raw["triage"]["anchors"]),
        cuts=tuple(raw["triage"]["cuts"]),
        target_recall=float(raw["triage"]["target_recall"]),
        models=raw["models"],
        tuning=raw["tuning"],
        primary_model=raw["primary_model"],
        interpret=raw["interpret"],
        **paths,
    )
