from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from quadratic_fit import fit_hessian_quadratic  # noqa: E402


def _problem():
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Flatten(), torch.nn.Linear(12, 8), torch.nn.Tanh(), torch.nn.Linear(8, 10)
    )
    x, y = torch.randn(10, 3, 2, 2), torch.randint(0, 10, (10,))
    loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
    theta = torch.cat([p.detach().reshape(-1) for p in model.parameters()])
    d1, d2 = torch.randn_like(theta), torch.randn_like(theta)
    return model, loader, x, y, theta, d1, d2


def test_q3_gradient_is_the_mean_loss_gradient_with_uneven_batches():
    model, loader, x, y, theta, d1, d2 = _problem()
    loss = torch.nn.functional.cross_entropy(model(x), y)
    grads = torch.autograd.grad(loss, list(model.parameters()))
    grad = torch.cat([g.reshape(-1) for g in grads])

    axis = np.linspace(-0.1, 0.1, 3)
    alpha, beta = np.meshgrid(axis, axis, indexing="ij")
    params, _ = fit_hessian_quadratic(
        model, loader, torch.device("cpu"), alpha, beta,
        theta.numpy(), d1.numpy(), d2.numpy(),
    )
    assert np.isclose(params["g1"], float(grad @ d1), rtol=1e-4)
    assert np.isclose(params["g2"], float(grad @ d2), rtol=1e-4)
    assert np.isclose(params["L0"], loss.item(), rtol=1e-5)


def test_q3_frees_each_batch_before_the_next_one(monkeypatch):
    """Граф всех батчей сразу занимает гигабайты; backward должен идти по одному батчу."""
    model, loader, _, _, theta, d1, d2 = _problem()
    events: list[str] = []
    model.register_forward_hook(
        lambda *_: events.append("forward") if torch.is_grad_enabled() else None
    )
    real_backward = torch.Tensor.backward

    def backward(self, *args, **kwargs):
        events.append("backward")
        return real_backward(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "backward", backward)
    grid = np.zeros((1, 1))
    fit_hessian_quadratic(
        model, loader, torch.device("cpu"), grid, grid,
        theta.numpy(), d1.numpy(), d2.numpy(),
    )
    assert events == ["forward", "backward"] * len(loader)
