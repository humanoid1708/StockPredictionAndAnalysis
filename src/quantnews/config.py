"""Configuration loading and project paths."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Paths:
    root: Path
    data: Path
    raw: Path
    interim: Path
    processed: Path
    artifacts: Path
    reports: Path
    mlruns: Path
    raw_news_csv: Path

    def ensure(self) -> "Paths":
        for p in (self.data, self.raw, self.interim, self.processed, self.artifacts, self.reports):
            p.mkdir(parents=True, exist_ok=True)
        return self


@lru_cache(maxsize=4)
def load_config(path: str | None = None) -> dict[str, Any]:
    cfg_path = Path(path or os.environ.get("QUANTNEWS_CONFIG", PROJECT_ROOT / "configs" / "config.yaml"))
    with open(cfg_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_paths(cfg: dict[str, Any] | None = None) -> Paths:
    cfg = cfg or load_config()
    p = cfg["paths"]
    data = PROJECT_ROOT / p["data_dir"]
    return Paths(
        root=PROJECT_ROOT,
        data=data,
        raw=data / "raw",
        interim=data / "interim",
        processed=data / "processed",
        artifacts=PROJECT_ROOT / p["artifacts_dir"],
        reports=PROJECT_ROOT / p["reports_dir"],
        mlruns=PROJECT_ROOT / p["mlruns"],
        raw_news_csv=Path(os.environ.get("QUANTNEWS_NEWS_CSV") or PROJECT_ROOT / p["raw_news_csv"]).resolve(),
    ).ensure()
