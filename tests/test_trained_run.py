from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import config  # noqa: E402
import trained_run  # noqa: E402
from model import build_model  # noqa: E402
from surface import weights_sha256  # noqa: E402


def test_measured_plane_reports_the_hashes_of_the_model(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", str(tmp_path))
    torch.manual_seed(0)
    model = build_model("model1").eval()
    data = TensorDataset(torch.randn(12, 3, 32, 32), torch.randint(0, 10, (12,)))
    loader = trained_run.PreloadedLoader(DataLoader(data, batch_size=4), max_batches=2)
    assert len(loader) == 2
    before = weights_sha256(model)
    rows, q3 = trained_run.measure_plane(
        model, "model1", loader, torch.device("cpu"), seed=42, radii=[0.05, 0.1], steps=3,
        max_batches=2,
    )
    assert [r["radius"] for r in rows] == [0.05, 0.1]
    assert {r["weights_sha256"] for r in rows} == {before} == {weights_sha256(model)}
    assert {r["theta_sha256"] for r in rows} == {trained_run.theta_sha256(model)}
    assert rows[0]["f_center"] == pytest.approx(rows[1]["f_center"])
    assert q3["L0"] == pytest.approx(rows[0]["f_center"])


def test_r2_is_zero_for_the_mean_and_one_for_the_exact_surface():
    f = np.arange(9.0).reshape(3, 3)
    assert trained_run.r2_score(f, f) == 1.0
    assert trained_run.r2_score(f, np.full_like(f, f.mean())) == pytest.approx(0.0)
