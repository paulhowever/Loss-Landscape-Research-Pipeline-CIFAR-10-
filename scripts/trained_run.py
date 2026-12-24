#!/usr/bin/env python3
"""
Измерения обученных model1 и model2 на CIFAR-10.

  accuracy  — точность и потеря на 10 000 тестовых картинок → docs/trained_run.json
  surfaces  — сечения и ошибки q1/q2/q3 по радиусам          → docs/trained_surfaces.json

Чекпоинты — веса последней эпохи src/train.py. Для surfaces сначала нужен accuracy:
хеши весов сечений сверяются с docs/trained_run.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
os.chdir(ROOT)

import config  # noqa: E402
from control_run import _file_sha256, _git_commit, _loss_and_accuracy  # noqa: E402
from metrics import compute_metrics, extract_1d_profiles, profile_metrics_rows  # noqa: E402
from model import build_model  # noqa: E402
from quadratic_fit import (  # noqa: E402
    fit_diagonal_quadratic,
    fit_full_quadratic,
    fit_hessian_quadratic,
)
from surface import (  # noqa: E402
    _flatten_state_dict,
    get_val_loader,
    load_or_compute_surface,
    weights_sha256,
)

MODELS = ("model1", "model2")
RUN_JSON = "docs/trained_run.json"
SURFACES_JSON = "docs/trained_surfaces.json"


class PreloadedLoader:
    """Первые max_batches батчей загрузчика в памяти: картинки не декодируются для каждой точки."""

    def __init__(self, loader, max_batches: int) -> None:
        self.dataset = loader.dataset
        self.batch_size = loader.batch_size
        self._batches = []
        for i, batch in enumerate(loader):
            if i >= max_batches:
                break
            self._batches.append(batch)

    def __iter__(self):
        return iter(self._batches)

    def __len__(self) -> int:
        return len(self._batches)


def array_sha256(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.float32).tobytes()).hexdigest()


def theta_sha256(model: torch.nn.Module) -> str:
    """SHA-256 обучаемых параметров одним вектором, в порядке theta_flat из файла сечения."""
    params = {n: p.detach().cpu() for n, p in model.named_parameters()}
    return array_sha256(_flatten_state_dict(params, list(params)).numpy())


def r2_score(f_true: np.ndarray, f_hat: np.ndarray) -> float:
    """Доля разброса поверхности, описанная приближением; 0 — не лучше среднего по сетке."""
    return float(1.0 - np.mean((f_true - f_hat) ** 2) / np.var(f_true))


def _load(name: str, device: torch.device):
    path = os.path.join(config.CHECKPOINT_DIR, f"{name}_final.pth")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(name)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    return model.to(device).eval(), ckpt, path


def _environment(device: torch.device) -> dict:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "device": str(device),
    }


def _write(path: str, report: dict) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
        fh.write("\n")


def run_accuracy(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    loader = get_val_loader()
    models = {}
    for name in MODELS:
        model, ckpt, path = _load(name, device)
        started = time.perf_counter()
        test = _loss_and_accuracy(model, loader, device)
        seconds = time.perf_counter() - started
        with open(os.path.join(config.CHECKPOINT_DIR, f"{name}_history.json")) as fh:
            history = json.load(fh)
        cpu = torch.device("cpu")
        cpu_model = _load(name, cpu)[0]
        models[name] = {
            "parameters": sum(p.numel() for p in model.parameters()),
            "checkpoint": path,
            "checkpoint_sha256": _file_sha256(path),
            "state_dict_sha256": weights_sha256(model),
            "theta_sha256": theta_sha256(model),
            "checkpoint_fields": {k: v for k, v in ckpt.items() if k != "state_dict"},
            "full_test_set": test,
            "full_test_set_cpu_check": _loss_and_accuracy(cpu_model, loader, cpu),
            "eval_seconds": round(seconds, 2),
            "training": {
                "wall_time_s": round(sum(e["seconds"] for e in history["epochs"]), 1),
                **history,
            },
        }
        print(name, json.dumps(models[name]["full_test_set"]))
    report = {
        "command": "python scripts/trained_run.py " + " ".join(sys.argv[1:]),
        "code_commit": _git_commit(),
        "environment": _environment(device),
        "training_config": {
            "epochs": config.EPOCHS,
            "batch_size": config.BATCH_SIZE,
            "lr": config.LR,
            "optimizer": "SGD, momentum 0.9, weight decay 5e-4, CosineAnnealingLR",
            "seed": config.SEED,
            "train_images": 50000,
            "checkpoint_choice": "last epoch; nothing is selected on the test images",
        },
        "data": {
            "dataset": "CIFAR-10 test split (torchvision, train=False)",
            "shuffle": False,
            "batch_size": config.BATCH_SIZE,
        },
        "models": models,
    }
    _write(args.out or RUN_JSON, report)


def measure_plane(model, name: str, loader, device, seed: int, radii, steps: int,
                  max_batches: int) -> tuple[list[dict], dict]:
    """Сечения одной плоскости (seed) на всех радиусах и ошибки трёх приближений."""
    surfaces = []
    for radius in radii:
        started = time.perf_counter()
        data, path = load_or_compute_surface(
            model, loader, device, radius=radius, steps=steps, seed=seed,
            model_name=name, cfg=config, max_batches=max_batches,
        )
        surfaces.append((radius, data, path, time.perf_counter() - started))
    # Коэффициенты q3 от радиуса не зависят: считаем их один раз сразу для всех сеток.
    first = surfaces[0][1]
    q3_params, q3_values = fit_hessian_quadratic(
        model, loader, device,
        np.stack([d["alpha_grid"] for _, d, _, _ in surfaces]),
        np.stack([d["beta_grid"] for _, d, _, _ in surfaces]),
        theta_flat=first["theta_flat"], d1_flat=first["d1_flat"], d2_flat=first["d2_flat"],
        eps=config.EPS_HESSIAN, max_batches=max_batches,
    )
    rows = []
    for (radius, data, path, seconds), f3 in zip(surfaces, q3_values):
        alpha, beta, f = data["alpha_grid"], data["beta_grid"], data["f"]
        p1, f1 = fit_full_quadratic(alpha, beta, f)
        p2, f2 = fit_diagonal_quadratic(alpha, beta, f)
        i, j = np.unravel_index(int(np.argmin(f)), f.shape)
        c = steps // 2
        meta = json.loads(str(data["cache_meta"]))
        rows.append({
            "model": name,
            "direction_seed": seed,
            "radius": radius,
            "weights_sha256": meta["weights_sha256"],
            "theta_sha256": array_sha256(data["theta_flat"]),
            "cache_key": str(data["cache_key"]),
            "file": os.path.basename(path),
            "seconds": round(seconds, 1),
            "f_center": float(f[c, c]),
            "f_min": float(f.min()),
            "f_max": float(f.max()),
            "argmin": [float(alpha[i, j]), float(beta[i, j])],
            "metrics_2d": {
                key: {**compute_metrics(f, f_hat), "R2": r2_score(f, f_hat)}
                for key, f_hat in (("q1", f1), ("q2", f2), ("q3", f3))
            },
            "metrics_1d": profile_metrics_rows(
                extract_1d_profiles(alpha, beta, f, f1, f2, f3), model_name=name, radius=radius
            ),
            "fit_params": {"q1": p1, "q2": p2},
        })
    return rows, {"model": name, "direction_seed": seed, **q3_params}


def summarize(rows: list[dict]) -> list[dict]:
    """По модели и радиусу: среднее, минимум и максимум ошибок по плоскостям."""
    out = []
    for name in MODELS:
        for radius in sorted({r["radius"] for r in rows if r["model"] == name}):
            group = [r for r in rows if r["model"] == name and r["radius"] == radius]
            item = {
                "model": name,
                "radius": radius,
                "planes": len(group),
                "span_mean": float(np.mean([r["f_max"] - r["f_min"] for r in group])),
            }
            for q in ("q1", "q2", "q3"):
                item[q] = {}
                for metric in ("RMSE", "RelRMSE", "R2"):
                    values = [r["metrics_2d"][q][metric] for r in group]
                    item[q][metric] = {
                        "mean": float(np.mean(values)),
                        "min": float(np.min(values)),
                        "max": float(np.max(values)),
                    }
            out.append(item)
    return out


def run_surfaces(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    seeds = [int(s) for s in args.seeds.split(",")]
    radii = [float(r) for r in config.RADIUS_LIST]
    loader = PreloadedLoader(get_val_loader(), args.max_batches)
    with open(RUN_JSON, encoding="utf-8") as fh:
        trained = json.load(fh)["models"]
    started = time.perf_counter()
    rows, q3_params, used = [], [], {}
    for name in MODELS:
        model, _, path = _load(name, device)
        if weights_sha256(model) != trained[name]["state_dict_sha256"]:
            raise SystemExit(f"{path}: веса не те, что измерены в {RUN_JSON}")
        used[name] = _loss_and_accuracy(model, loader, device)
        for seed in seeds:
            plane_rows, params = measure_plane(
                model, name, loader, device, seed, radii, args.grid_steps, args.max_batches
            )
            rows += plane_rows
            q3_params.append(params)
            print(name, seed, [(r["radius"], round(r["metrics_2d"]["q1"]["RelRMSE"], 4))
                               for r in plane_rows], flush=True)
    points = args.grid_steps**2
    _write(args.out or SURFACES_JSON, {
        "command": "python scripts/trained_run.py " + " ".join(sys.argv[1:]),
        "code_commit": _git_commit(),
        "environment": _environment(device),
        "grid": {
            "steps": args.grid_steps,
            "points_per_surface": points,
            "surfaces": len(rows),
            "points_total": points * len(rows),
            "radii": radii,
            "direction_seeds": seeds,
            "directions": "random, filter-wise normalized, Gram-Schmidt orthogonalized",
            "fd_step_eps_hessian": config.EPS_HESSIAN,
        },
        "data": {
            "dataset": "CIFAR-10 test split (torchvision, train=False)",
            "batches_used": len(loader),
            "samples_used": used["model1"]["samples"],
        },
        "loss_on_used_samples": used,
        "wall_time_s": round(time.perf_counter() - started, 1),
        "summary": summarize(rows),
        "q3_params": q3_params,
        "surfaces": rows,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["accuracy", "surfaces"])
    parser.add_argument("--device", default=config.DEVICE)
    parser.add_argument("--grid-steps", type=int, default=11)
    parser.add_argument("--seeds", default="42,43,44", help="seed каждой плоскости")
    parser.add_argument("--max-batches", type=int, default=10)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    if args.stage == "accuracy":
        run_accuracy(args)
    else:
        run_surfaces(args)


if __name__ == "__main__":
    main()
