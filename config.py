"""Глобальные параметры эксперимента и путей."""

import torch

SEED = 42


def pick_device() -> str:
    """cuda, затем mps (Apple Silicon), иначе cpu."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DEVICE = pick_device()
DATA_DIR = "data/raw"
CHECKPOINT_DIR = "data/processed/checkpoints"
RESULTS_DIR = "data/processed/results"
GRID_STEPS = 51
RADIUS_DEFAULT = 1.0
RADIUS_LIST = [0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
EPOCHS = 30
BATCH_SIZE = 128
LR = 0.1
EPS_HESSIAN = 0.01  # шаг конечных разностей для FD-Гессиана

# Сводка по моделям (задача 1).
SUMMARY_RADIUS = 0.1

# Большой масштаб для демонстрации мультимодальности (задача 4).
LARGE_RADIUS = 5.0
LARGE_GRID_STEPS = 41
