"""Числа на страницах и сечения должны относиться к измеренным обученным весам."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import config  # noqa: E402
import render_results  # noqa: E402
import trained_run  # noqa: E402

SHA256 = re.compile(r"[0-9a-f]{64}")
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]


def _json(name: str) -> dict:
    return json.loads((ROOT / "docs" / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", ["model1", "model2"])
def test_trained_run_covers_the_full_test_set(name):
    m = _json("trained_run.json")["models"][name]
    test = m["full_test_set"]
    assert test["samples"] == 10_000
    assert 0 < test["accuracy"] < 1
    assert test["loss"] > 0
    assert m["checkpoint_fields"]["epoch"] == config.EPOCHS
    assert m["checkpoint_fields"]["val_accuracy"] == pytest.approx(test["accuracy"], abs=5e-4)
    assert m["full_test_set_cpu_check"]["accuracy"] == pytest.approx(test["accuracy"], abs=5e-4)
    assert [e["epoch"] for e in m["training"]["epochs"]] == list(range(1, config.EPOCHS + 1))
    for key in ("checkpoint_sha256", "state_dict_sha256", "theta_sha256"):
        assert SHA256.fullmatch(m[key])


def test_surfaces_come_from_the_measured_weights():
    models = _json("trained_run.json")["models"]
    surfaces = _json("trained_surfaces.json")
    grid = surfaces["grid"]
    got = {(s["model"], s["direction_seed"], s["radius"]) for s in surfaces["surfaces"]}
    assert got == {
        (m, seed, r) for m in models for seed in grid["direction_seeds"] for r in config.RADIUS_LIST
    }
    for s in surfaces["surfaces"]:
        assert s["weights_sha256"] == models[s["model"]]["state_dict_sha256"]
        assert s["theta_sha256"] == models[s["model"]]["theta_sha256"]
        used = surfaces["loss_on_used_samples"][s["model"]]
        assert s["f_center"] == pytest.approx(used["loss"], abs=1e-5)


def test_summary_is_computed_from_the_surfaces():
    surfaces = _json("trained_surfaces.json")
    for got, want in zip(
        surfaces["summary"], trained_run.summarize(surfaces["surfaces"]), strict=True
    ):
        assert got["model"] == want["model"]
        for q in ("q1", "q2", "q3"):
            for metric, stats in want[q].items():
                assert got[q][metric] == pytest.approx(stats)


def test_wording_of_the_answer_holds():
    """Слова в render_results.answer постоянны: при новых числах их надо перечитать."""
    surfaces = _json("trained_surfaces.json")
    rows = surfaces["surfaces"]
    assert all(r["metrics_2d"]["q3"]["R2"] < 0 for r in rows if r["radius"] >= 0.3)
    assert all(r["metrics_2d"]["q3"]["R2"] > 0.9 for r in rows if r["radius"] == 0.05)
    assert all(r["metrics_2d"]["q1"]["R2"] < 0.5 for r in rows if r["radius"] == 1.0)
    centers = [r["fit_params"]["q1"]["c"] for r in rows
               if r["model"] == "model1" and r["radius"] == 0.3]
    assert max(centers) < 0
    q1 = {(s["model"], s["radius"]): s["q1"]["RelRMSE"]["mean"] for s in surfaces["summary"]}
    ratios = [q1["model2", r] / q1["model1", r] for r in surfaces["grid"]["radii"]]
    assert min(ratios) < 1 < max(ratios)
    for row in rows:
        q1, q2 = row["fit_params"]["q1"], row["fit_params"]["q2"]
        assert q1["a"] > 1e-3 and q1["a"] * q1["d"] - q1["b"] ** 2 > 1e-3
        assert min(q2["a"], q2["d"]) > 1e-3


def test_page_tables_match_the_json():
    run, surfaces = render_results.load()
    for page in render_results.PAGES:
        text = (ROOT / page).read_text(encoding="utf-8")
        assert "<!-- begin:" in text, page
        assert render_results.render(text, run, surfaces) == text, page


def test_pages_claim_only_measured_accuracy():
    measured = {
        round(100 * m["full_test_set"]["accuracy"], 2)
        for m in _json("trained_run.json")["models"].values()
    }
    measured.add(round(100 * _json("control_run.json")["checkpoint_quality"]["full_test_set"][
        "accuracy"], 2))
    for page in PAGES:
        for line in page.read_text(encoding="utf-8").splitlines():
            if not re.search(r"точност|accuracy|верн", line, re.IGNORECASE):
                continue
            for value in re.findall(r"(\d+(?:[.,]\d+)?)\s*%", line):
                assert float(value.replace(",", ".")) in measured, f"{page.name}: {line}"
