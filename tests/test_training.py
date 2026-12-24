from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import config  # noqa: E402
import train  # noqa: E402


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [(True, True, "cuda"), (True, False, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_device_choice(monkeypatch, cuda, mps, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    assert config.pick_device() == expected


def _loaders():
    g = torch.Generator().manual_seed(0)
    data = TensorDataset(
        torch.randn(12, 3, 8, 8, generator=g), torch.randint(0, 10, (12,), generator=g)
    )
    return DataLoader(data, batch_size=4, shuffle=True), DataLoader(data, batch_size=4)


def _tiny_model() -> torch.nn.Module:
    torch.manual_seed(0)
    return torch.nn.Sequential(
        torch.nn.Conv2d(3, 4, 3),
        torch.nn.BatchNorm2d(4),
        torch.nn.Flatten(),
        torch.nn.Linear(4 * 6 * 6, 10),
    )


def _cfg(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(DEVICE="cpu", EPOCHS=3, LR=0.1, CHECKPOINT_DIR=str(tmp_path))


def _final_state(folder: Path) -> dict[str, torch.Tensor]:
    return torch.load(folder / "tiny_final.pth", weights_only=False)["state_dict"]


def test_resumed_training_gives_the_same_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "get_train_val_loaders", _loaders)
    whole, cut = tmp_path / "whole", tmp_path / "cut"
    whole.mkdir()
    cut.mkdir()
    train.train_model(_tiny_model(), "tiny", _cfg(whole))

    real_save = train._save_progress

    def save_then_stop(*args, **kwargs):
        real_save(*args, **kwargs)
        raise KeyboardInterrupt

    monkeypatch.setattr(train, "_save_progress", save_then_stop)
    with pytest.raises(KeyboardInterrupt):
        train.train_model(_tiny_model(), "tiny", _cfg(cut))
    monkeypatch.setattr(train, "_save_progress", real_save)
    train.train_model(_tiny_model(), "tiny", _cfg(cut), resume=True)

    expected, got = _final_state(whole), _final_state(cut)
    assert expected.keys() == got.keys()
    for name in expected:
        assert torch.equal(expected[name], got[name]), name


def test_history_has_one_row_per_epoch(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "get_train_val_loaders", _loaders)
    train.train_model(_tiny_model(), "tiny", _cfg(tmp_path))
    log = json.loads((tmp_path / "tiny_history.json").read_text(encoding="utf-8"))
    assert log["device"] == "cpu"
    assert [row["epoch"] for row in log["epochs"]] == [1, 2, 3]
    assert set(log["epochs"][0]) == {"epoch", "lr", "train_loss", "val_accuracy", "seconds"}
