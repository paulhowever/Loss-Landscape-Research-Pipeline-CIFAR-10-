#!/usr/bin/env python3
"""Контрольный прогон на реальном CIFAR-10 с записью всех параметров в JSON."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
os.chdir(ROOT)

import config  # noqa: E402
from metrics import compute_metrics, extract_1d_profiles, profile_metrics_rows  # noqa: E402
from model import build_model  # noqa: E402
from quadratic_fit import (  # noqa: E402
    fit_diagonal_quadratic,
    fit_full_quadratic,
    fit_hessian_quadratic,
)
from surface import get_val_loader, load_or_compute_surface  # noqa: E402


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


@torch.no_grad()
def _loss_and_accuracy(model, loader, device, max_batches=None) -> dict:
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    loss, correct, n = 0.0, 0, 0
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss += criterion(logits, y).item()
        correct += int((logits.argmax(1) == y).sum().item())
        n += int(y.numel())
    return {"samples": n, "loss": loss / n, "accuracy": correct / n}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="model1", choices=["model1", "model2"])
    parser.add_argument("--radius", type=float, default=0.1)
    parser.add_argument("--grid-steps", type=int, default=11)
    parser.add_argument("--max-batches", type=int, default=10)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--out", default="docs/control_run.json")
    args = parser.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    device = torch.device(args.device)

    ckpt_path = os.path.join(config.CHECKPOINT_DIR, f"{args.model}_final.pth")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(args.model).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    loader = get_val_loader()

    t0 = time.perf_counter()
    full_test = _loss_and_accuracy(model, loader, device)
    used = _loss_and_accuracy(model, loader, device, max_batches=args.max_batches)
    t_eval = time.perf_counter() - t0

    t1 = time.perf_counter()
    data, npz_path = load_or_compute_surface(
        model, loader, device,
        radius=args.radius, steps=args.grid_steps, seed=config.SEED,
        model_name=args.model, cfg=config, max_batches=args.max_batches,
    )
    t_surface = time.perf_counter() - t1

    alpha, beta, f_true = data["alpha_grid"], data["beta_grid"], data["f"]
    t2 = time.perf_counter()
    p1, f1 = fit_full_quadratic(alpha, beta, f_true)
    p2, f2 = fit_diagonal_quadratic(alpha, beta, f_true)
    p3, f3 = fit_hessian_quadratic(
        model, loader, device, alpha, beta,
        theta_flat=data["theta_flat"], d1_flat=data["d1_flat"], d2_flat=data["d2_flat"],
        eps=config.EPS_HESSIAN, max_batches=args.max_batches,
    )
    t_fit = time.perf_counter() - t2

    metrics_2d = {
        name: compute_metrics(f_true, f_hat)
        for name, f_hat in (
            ("q1_full_quadratic", f1),
            ("q2_diagonal_quadratic", f2),
            ("q3_hessian_fd", f3),
        )
    }
    profiles = extract_1d_profiles(alpha, beta, f_true, f1, f2, f3)
    metrics_1d = profile_metrics_rows(profiles, model_name=args.model, radius=args.radius)
    c = args.grid_steps // 2
    cache_meta = json.loads(str(data["cache_meta"]))

    report = {
        "command": "python3 scripts/control_run.py " + " ".join(sys.argv[1:]),
        "code_commit": _git_commit(),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
            "device": str(device),
            "torch_threads": torch.get_num_threads(),
        },
        "weights": {
            "model": args.model,
            "checkpoint": ckpt_path,
            "checkpoint_sha256": _file_sha256(ckpt_path),
            "state_dict_sha256": cache_meta["weights_sha256"],
            "checkpoint_fields": {
                k: (None if isinstance(v, float) and np.isnan(v) else v)
                for k, v in ckpt.items() if k != "state_dict"
            },
        },
        "data": {
            "dataset": "CIFAR-10 test split (torchvision, train=False)",
            "transform": "ToTensor + Normalize(mean=(0.4914,0.4822,0.4465), std=(0.2023,0.1994,0.2010))",
            "shuffle": False,
            "batch_size": cache_meta["batch_size"],
            "batches_used": cache_meta["batches_used"],
            "samples_used": cache_meta["samples_used"],
            "data_sha256": cache_meta["data_sha256"],
        },
        "grid": {
            "radius": args.radius,
            "steps": args.grid_steps,
            "points": args.grid_steps**2,
            "direction_seed": config.SEED,
            "directions": "random, filter-wise normalized, Gram-Schmidt orthogonalized",
            "fd_step_eps_hessian": config.EPS_HESSIAN,
        },
        "cache": {"file": os.path.basename(npz_path), "key": str(data["cache_key"])},
        "checkpoint_quality": {"full_test_set": full_test, "samples_used": used},
        "surface": {
            "f_center": float(f_true[c, c]),
            "f_min": float(f_true.min()),
            "f_max": float(f_true.max()),
            "center_minus_eval_loss": float(f_true[c, c] - used["loss"]),
        },
        "metrics_2d": metrics_2d,
        "metrics_1d": metrics_1d,
        "fit_params": {"q1": p1, "q2": p2, "q3": p3},
        "wall_time_s": {
            "accuracy_eval": round(t_eval, 2),
            "surface": round(t_surface, 2),
            "fits": round(t_fit, 2),
            "total": round(time.perf_counter() - t0, 2),
        },
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    print(json.dumps({k: report[k] for k in ("checkpoint_quality", "surface", "metrics_2d",
                                             "wall_time_s")}, indent=2))


if __name__ == "__main__":
    main()
