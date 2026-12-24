#!/usr/bin/env python3
"""
Переносит числа из docs/trained_run.json и docs/trained_surfaces.json в таблицы страниц
и рисует docs/figures/trained_error_vs_radius.png.

    python scripts/render_results.py          # переписать таблицы и рисунок
    python scripts/render_results.py --check  # код 1, если таблицы разошлись с JSON
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGES = ("README.md", "docs/results_summary.md", "docs/report.md")
FIGURE = ROOT / "docs/figures/trained_error_vs_radius.png"
MODEL_LABELS = {"model1": "`model1` (с остаточными связями)", "model2": "`model2` (без них)"}
Q_LABELS = {"q1": "q1, полная", "q2": "q2, диагональная", "q3": "q3, Гессиан"}


def num(value: float, digits: int) -> str:
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def pct(value: float) -> str:
    """Доля в процентах: два знака до 10 %, один до 100 %, дальше целые."""
    v = 100 * value
    return num(v, 2 if abs(v) < 10 else 1 if abs(v) < 100 else 0) + " %"


def radius(value: float) -> str:
    return f"{value:g}".replace(".", ",")


def table(header: list[str], rows: list[list[str]], align: str) -> str:
    marks = {"l": "---", "r": "---:"}
    lines = [header, [marks[a] for a in align], *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def accuracy_table(run: dict, _: dict) -> str:
    rows = []
    for name, m in run["models"].items():
        t = m["full_test_set"]
        rows.append([
            MODEL_LABELS[name],
            f"{m['parameters']:,}".replace(",", " "),
            str(m["checkpoint_fields"]["epoch"]),
            num(100 * t["accuracy"], 2) + " %",
            num(t["loss"], 4),
        ])
    return table(
        ["Сеть", "Параметров", "Эпоха", "Точность, 10 000 тестовых картинок", "Потеря"],
        rows, "lrrrr",
    )


def errors_table(_: dict, surf: dict) -> str:
    rows = [
        [f"`{s['model']}`", radius(s["radius"]), num(s["span_mean"], 4),
         *(pct(s[q]["RelRMSE"]["mean"]) for q in Q_LABELS)]
        for s in surf["summary"]
    ]
    return table(["Сеть", "r", "Размах потери", "q1", "q2", "q3"], rows, "lrrrrr")


def spread_table(_: dict, surf: dict) -> str:
    rows = [
        [f"`{s['model']}`", radius(s["radius"]),
         *(f"{pct(s[q]['RelRMSE']['min'])} … {pct(s[q]['RelRMSE']['max'])}" for q in Q_LABELS)]
        for s in surf["summary"]
    ]
    return table(["Сеть", "r", "q1", "q2", "q3"], rows, "lrrrr")


def r2_table(_: dict, surf: dict) -> str:
    rows = [
        [f"`{s['model']}`", radius(s["radius"]), *(num(s[q]["R2"]["min"], 3) for q in Q_LABELS)]
        for s in surf["summary"]
    ]
    return table(["Сеть", "r", "q1", "q2", "q3"], rows, "lrrrr")


def provenance_table(run: dict, surf: dict) -> str:
    env, grid = run["environment"], surf["grid"]
    rows = []
    for name, m in run["models"].items():
        rows += [
            [f"`{name}`: SHA-256 файла чекпоинта", f"`{m['checkpoint_sha256']}`"],
            [f"`{name}`: SHA-256 state_dict", f"`{m['state_dict_sha256']}`"],
            [f"`{name}`: код обучения, время",
             f"`{m['training']['code_commit'][:7]}`, "
             f"{num(m['training']['wall_time_s'] / 60, 0)} мин на {m['training']['device']}"],
        ]
    rows += [
        ["Среда", f"Python {env['python']}, torch {env['torch']}, numpy {env['numpy']}, "
                  f"{env['platform']}"],
        ["Картинки для сечений", f"первые {surf['data']['samples_used']} тестовых, "
                                 f"{surf['data']['batches_used']} батчей"],
        ["Сетка", f"{grid['steps']}×{grid['steps']}, {grid['surfaces']} сечений, "
                  f"{grid['points_total']} точек, {num(surf['wall_time_s'] / 60, 0)} мин"],
        ["Плоскости", "seed " + ", ".join(map(str, grid["direction_seeds"]))],
    ]
    return table(["Что", "Значение"], rows, "ll")


BLOCKS = {
    "accuracy": accuracy_table,
    "errors": errors_table,
    "spread": spread_table,
    "r2": r2_table,
    "provenance": provenance_table,
}
MARKER = re.compile(r"(<!-- begin:(\w+) -->\n).*?(<!-- end:\2 -->)", re.DOTALL)


def render(text: str, run: dict, surf: dict) -> str:
    return MARKER.sub(lambda m: m[1] + BLOCKS[m[2]](run, surf) + "\n" + m[3], text)


def load() -> tuple[dict, dict]:
    return tuple(
        json.loads((ROOT / "docs" / name).read_text(encoding="utf-8"))
        for name in ("trained_run.json", "trained_surfaces.json")
    )


def draw(surf: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    colors = {"q1": "#257de0", "q2": "#f47230", "q3": "#00b894"}
    ink, muted = "#191919", "#666666"
    radii = surf["grid"]["radii"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, dpi=150)
    for ax, name in zip(axes, MODEL_LABELS):
        rows = [s for s in surf["summary"] if s["model"] == name]
        for q, label in Q_LABELS.items():
            err = {k: [100 * s[q]["RelRMSE"][k] for s in rows] for k in ("mean", "min", "max")}
            ax.fill_between(radii, err["min"], err["max"], color=colors[q], alpha=0.15, lw=0)
            ax.plot(radii, err["mean"], color=colors[q], lw=2, marker="o", ms=6,
                    mec="white", mew=1, label=label)
        ax.set(xscale="log", yscale="log")
        ax.set_xticks(radii, [radius(r) for r in radii])
        ax.minorticks_off()
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g} %".replace(".", ",")))
        ax.set_title(name, color=ink, fontsize=11, loc="left")
        ax.set_xlabel("Радиус сечения r", color=muted)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.tick_params(colors=muted, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#cccccc")
    axes[0].set_ylabel("RMSE / размах потери", color=muted)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncols=3, frameon=False, labelcolor=ink,
               fontsize=9)
    fig.suptitle("Ошибка q1, q2 и q3 в зависимости от радиуса", x=0.01, ha="left",
                 color=ink, fontsize=12)
    fig.tight_layout()
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, facecolor="white", metadata={"Software": None})
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run, surf = load()
    stale = []
    for page in PAGES:
        path = ROOT / page
        old = path.read_text(encoding="utf-8")
        new = render(old, run, surf)
        if new != old:
            stale.append(page)
            if not args.check:
                path.write_text(new, encoding="utf-8")
    if args.check:
        if stale:
            print("Таблицы разошлись с JSON:", ", ".join(stale))
        return int(bool(stale))
    draw(surf)
    return 0


if __name__ == "__main__":
    sys.exit(main())
