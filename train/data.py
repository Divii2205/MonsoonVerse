"""Shared data access for training and evaluation (never imported by the server)."""
from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
WEIGHTS = REPO / "weights"


def config() -> dict:
    cfg = yaml.safe_load((REPO / "train" / "config.yaml").read_text())
    cfg["data_dir"] = os.environ.get("MONSOON_DATA", cfg["data_dir"])
    return cfg


def data_path(name: str) -> Path:
    return Path(config()["data_dir"]) / name


def cache_dir() -> Path:
    p = data_path(config()["cache_dir"])
    p.mkdir(parents=True, exist_ok=True)
    return p


def to_date(yyyymmdd: int) -> dt.date:
    x = int(yyyymmdd)
    return dt.date(x // 10000, x // 100 % 100, x % 100)


def year_mask(dates: np.ndarray, years) -> np.ndarray:
    y = dates // 10000
    return (y >= years[0]) & (y <= years[1])


def load_cache():
    """data [N,6,32,36] float32, dates [N] yyyymmdd ints, static [2,32,36]."""
    z = np.load(cache_dir() / "cache.npz")
    return z["data"], z["dates"], z["static"]


def load_stats() -> dict:
    return json.loads(data_path(config()["stats_file"]).read_text())


def grader_std() -> np.ndarray:
    return np.array(load_stats()["std"], "f4")
