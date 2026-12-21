from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from metrics import metrics_1d_vs_radius, metrics_vs_radius  # noqa: E402
from model import build_model  # noqa: E402

DEVICE = torch.device("cpu")
RADIUS = 0.1


def _loader(seed: int, samples: int = 8) -> DataLoader:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(samples, 3, 32, 32, generator=g)
    y = torch.randint(0, 10, (samples,), generator=g)
    return DataLoader(TensorDataset(x, y), batch_size=samples, shuffle=False)


def _model(seed: int = 0) -> torch.nn.Module:
    torch.manual_seed(seed)
    return build_model("model1").to(DEVICE)


def _cfg(results_dir: Path, steps: int) -> SimpleNamespace:
    return SimpleNamespace(
        RESULTS_DIR=str(results_dir), RADIUS_LIST=[RADIUS], GRID_STEPS=steps, SEED=42
    )


def _run(fn, results_dir: Path, steps: int, loader_seed: int, model_seed: int = 0):
    return fn(
        "model1",
        _model(model_seed),
        _loader(loader_seed),
        DEVICE,
        _cfg(results_dir, steps),
        max_batches=1,
    )


def _assert_same(a: pd.DataFrame, b: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(
        a.reset_index(drop=True), b.reset_index(drop=True), rtol=1e-6, atol=1e-9
    )


@pytest.mark.parametrize("fn", [metrics_vs_radius, metrics_1d_vs_radius])
def test_other_data_does_not_reuse_surface(tmp_path, fn):
    shared = tmp_path / "shared"
    _run(fn, shared, steps=3, loader_seed=1)
    reused = _run(fn, shared, steps=3, loader_seed=2)
    fresh = _run(fn, tmp_path / "fresh", steps=3, loader_seed=2)
    _assert_same(reused, fresh)


@pytest.mark.parametrize("fn", [metrics_vs_radius, metrics_1d_vs_radius])
def test_other_grid_does_not_reuse_surface(tmp_path, fn):
    shared = tmp_path / "shared"
    _run(fn, shared, steps=3, loader_seed=1)
    reused = _run(fn, shared, steps=5, loader_seed=1)
    fresh = _run(fn, tmp_path / "fresh", steps=5, loader_seed=1)
    _assert_same(reused, fresh)


def test_other_weights_do_not_reuse_surface(tmp_path):
    shared = tmp_path / "shared"
    _run(metrics_vs_radius, shared, steps=3, loader_seed=1, model_seed=0)
    reused = _run(metrics_vs_radius, shared, steps=3, loader_seed=1, model_seed=7)
    fresh = _run(metrics_vs_radius, tmp_path / "fresh", steps=3, loader_seed=1, model_seed=7)
    _assert_same(reused, fresh)


def test_legacy_unkeyed_cache_is_ignored(tmp_path):
    shared = tmp_path / "shared"
    shared.mkdir()
    grid = np.linspace(-RADIUS, RADIUS, 3)
    a, b = np.meshgrid(grid, grid, indexing="ij")
    n = sum(p.numel() for p in _model().parameters())
    np.savez(
        shared / f"surface_model1_r{RADIUS}.npz",
        alpha_grid=a,
        beta_grid=b,
        f=np.full((3, 3), 123.0) + a**2,
        theta_flat=np.zeros(n, dtype=np.float32),
        d1_flat=np.ones(n, dtype=np.float32),
        d2_flat=np.ones(n, dtype=np.float32),
        seed=np.array(42),
    )
    reused = _run(metrics_vs_radius, shared, steps=3, loader_seed=1)
    fresh = _run(metrics_vs_radius, tmp_path / "fresh", steps=3, loader_seed=1)
    _assert_same(reused, fresh)
