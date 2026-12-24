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
        [f"`{s['model']}`", radius(s["radius"]), num(s["span_mean"], 3 if s["span_mean"] < 100 else 0),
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


def center_table(_: dict, surf: dict) -> str:
    rows = []
    for s in surf["summary"]:
        group = [r for r in surf["surfaces"]
                 if (r["model"], r["radius"]) == (s["model"], s["radius"])]
        fitted = [r["fit_params"]["q1"]["c"] for r in group]
        rows.append([
            f"`{s['model']}`", radius(s["radius"]), num(group[0]["f_center"], 3),
            num(sum(fitted) / len(fitted), 3), f"{num(min(fitted), 3)} … {num(max(fitted), 3)}",
        ])
    return table(
        ["Сеть", "r", "Потеря в центре", "По q1, среднее", "По q1, от и до"], rows, "lrrrr"
    )


def answer(_: dict, surf: dict) -> str:
    """Ответ на вопрос исследования: формулировки постоянны, числа берутся из JSON."""

    def values(q: str, metric: str, *radii: float, stat: str = "mean") -> list[float]:
        return [s[q][metric][stat] for s in surf["summary"] if s["radius"] in radii]

    def span(items: list[float], show) -> str:
        low, high = show(min(items)), show(max(items))
        return f"{low.removesuffix(' %')}–{high}"

    def r2(value: float) -> str:
        return num(value, 2)

    def by_model(q: str, r: float) -> dict[str, float]:
        return {s["model"]: s[q]["RelRMSE"]["mean"] for s in surf["summary"] if s["radius"] == r}

    fitted = [r["fit_params"]["q1"]["c"] for r in surf["surfaces"]
              if r["model"] == "model1" and r["radius"] == 0.3]
    center = surf["loss_on_used_samples"]["model1"]["loss"]
    top = max(r["f_max"] for r in surf["surfaces"] if r["radius"] == 1.0)
    errors = [by_model("q1", r) for r in surf["grid"]["radii"]]
    ratios = [e["model2"] / e["model1"] for e in errors]
    return "\n".join([
        "Хорошо — только вблизи весов. Ошибка ниже — RMSE в процентах от размаха потери, "
        "R² — доля описанного разброса.",
        "",
        f"- **`q1` при r ≤ 0,1 точна:** ошибка {span(values('q1', 'RelRMSE', 0.05, 0.1), pct)}, "
        f"R² не ниже {r2(min(values('q1', 'R2', 0.05, 0.1, stat='min')))}.",
        f"- **При r от 0,2 до 0,5 `q1` описывает поверхность в целом, но не центр:** ошибка "
        f"{span(values('q1', 'RelRMSE', 0.2, 0.3, 0.5), pct)}. Потеря растёт быстрее квадрата, и "
        f"подгонка жертвует серединой: у `model1` при r = 0,3 она даёт в центре "
        f"{num(sum(fitted) / len(fitted), 2)} вместо {num(center, 2)}, "
        "хотя отрицательной потеря не бывает.",
        f"- **При r = 1 квадратичная функция не подходит:** R² у `q1` "
        f"{span(values('q1', 'R2', 1.0), r2)}. Ошибка "
        f"{span(values('q1', 'RelRMSE', 1.0), pct)} выглядит небольшой только потому, что потеря "
        f"в углах доходит до {round(top, -3) / 1000:.0f} тысяч.",
        f"- **Без перекрёстного члена (`q2`) вблизи весов заметно хуже:** при r = 0,05 ошибка "
        f"{span(values('q2', 'RelRMSE', 0.05), pct)} против "
        f"{span(values('q1', 'RelRMSE', 0.05), pct)} у `q1`.",
        f"- **`q3` по Гессиану в точке работает только у самых весов:** при r = 0,05 ошибка "
        f"{span(values('q3', 'RelRMSE', 0.05), pct)}, при r = 0,1 уже "
        f"{span(values('q3', 'RelRMSE', 0.1), pct)}, а начиная с r = 0,3 она хуже среднего "
        "значения по сетке (R² меньше нуля).",
        "",
        f"Отношение ошибки `q1` у `model2` к ошибке у `model1` меняется с радиусом от "
        f"{num(min(ratios), 2)} до {num(max(ratios), 2)}: ни одна сеть не описывается лучше на "
        "всех радиусах. Каждая обучена один раз, поэтому о влиянии остаточных связей это не "
        "говорит.",
    ])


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
    "center": center_table,
    "answer": answer,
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
