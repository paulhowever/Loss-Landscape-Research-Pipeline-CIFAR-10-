# Loss Landscape · CIFAR-10

**Насколько точно квадратичная функция описывает окрестность весов нейросети?** В проекте строятся одномерные профили и двумерные сечения функции потерь. Для каждой плоскости сравниваются полная и диагональная регрессии, а также приближение через конечные разности.

[Протокол](docs/reproducibility.md) · [Результаты](docs/results_summary.md) · [Реализация](src/quadratic_fit.py) · [Запуск](#9-how-to-run)

| Вариант | Что проверяем |
|---|---|
| `q1` | Полная квадратичная форма с перекрёстным членом |
| `q2` | Диагональное приближение без взаимодействия направлений |
| `q3` | Локальная аппроксимация с оценкой Гессиана конечными разностями |

## Ответ

<!-- begin:answer -->
Хорошо — только вблизи весов. Ошибка ниже — RMSE в процентах от размаха потери, R² — доля описанного разброса.

- **`q1` при r ≤ 0,1 точна:** ошибка 0,92–2,93 %, R² не ниже 0,97.
- **При r от 0,2 до 0,5 `q1` описывает поверхность в целом, но не центр:** ошибка 4,32–9,01 %. Потеря растёт быстрее квадрата, и подгонка жертвует серединой: у `model1` при r = 0,3 она даёт в центре −0,18 вместо 0,21, хотя отрицательной потеря не бывает.
- **При r = 1 квадратичная функция не подходит:** R² у `q1` 0,29–0,32. Ошибка 9,77–11,1 % выглядит небольшой только потому, что потеря в углах доходит до 47 тысяч.
- **Без перекрёстного члена (`q2`) вблизи весов заметно хуже:** при r = 0,05 ошибка 4,77–5,03 % против 0,92–0,99 % у `q1`.
- **`q3` по Гессиану в точке работает только у самых весов:** при r = 0,05 ошибка 4,10–4,45 %, при r = 0,1 уже 7,77–11,5 %, а начиная с r = 0,3 она хуже среднего значения по сетке (R² меньше нуля).

Отношение ошибки `q1` у `model2` к ошибке у `model1` меняется с радиусом от 0,87 до 1,39: ни одна сеть не описывается лучше на всех радиусах. Каждая обучена один раз, поэтому о влиянии остаточных связей это не говорит.
<!-- end:answer -->

![Ошибка q1, q2 и q3 в зависимости от радиуса](docs/figures/trained_error_vs_radius.png)

Ошибка — RMSE приближения, делённая на размах потери на том же сечении; среднее по трём плоскостям.

<!-- begin:errors -->
| Сеть | r | Размах потери | q1 | q2 | q3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `model1` | 0,05 | 0,037 | 0,92 % | 4,77 % | 4,10 % |
| `model1` | 0,1 | 0,141 | 2,11 % | 6,04 % | 7,77 % |
| `model1` | 0,2 | 1,283 | 4,32 % | 6,86 % | 15,2 % |
| `model1` | 0,3 | 5,099 | 5,02 % | 7,29 % | 20,6 % |
| `model1` | 0,5 | 11,929 | 9,01 % | 10,3 % | 34,1 % |
| `model1` | 1 | 29055 | 9,77 % | 10,0 % | 12,3 % |
| `model2` | 0,05 | 0,068 | 0,99 % | 5,03 % | 4,45 % |
| `model2` | 0,1 | 0,314 | 2,93 % | 6,98 % | 11,5 % |
| `model2` | 0,2 | 2,416 | 4,50 % | 7,61 % | 19,1 % |
| `model2` | 0,3 | 5,231 | 4,57 % | 8,10 % | 26,9 % |
| `model2` | 0,5 | 16,907 | 7,86 % | 9,00 % | 21,9 % |
| `model2` | 1 | 21093 | 11,1 % | 11,1 % | 13,5 % |
<!-- end:errors -->

Сечения построены на весах двух сетей, обученных по [config.py](config.py) (30 эпох, взята последняя):

<!-- begin:accuracy -->
| Сеть | Параметров | Эпоха | Точность, 10 000 тестовых картинок | Потеря |
| --- | ---: | ---: | ---: | ---: |
| `model1` (с остаточными связями) | 2 777 674 | 30 | 93,19 % | 0,2151 |
| `model2` (без них) | 2 735 946 | 30 | 92,60 % | 0,2398 |
<!-- end:accuracy -->

Разброс между плоскостями, хеши весов и ограничения — в [результатах](docs/results_summary.md).

> **25 декабря 2026.** Эти числа заменяют [отчёт в PDF от 6 мая 2026](docs/archive/отчет.pdf), он перенесён в архив. Таблица 2 в нём подана как результат на CIFAR-10, но её числа совпадают с синтетическим прогоном на необученных весах. Для точности после обучения и сравнения двух сетей в нём нет источника в репозитории. Текущий текст — [docs/report.md](docs/report.md).

Павел Тищенко и Илья Воронин · Проект по методам оптимизации

## 1. Вопрос исследования

Что меняется при увеличении радиуса сечения и какова цена упрощения полной квадратичной формы до диагональной? Для сравнения фиксируются веса и направления, а сам эксперимент повторяется на трёх плоскостях.

## 2. Problem Statement

Для обученной модели с параметрами `theta` рассматривается функция:

```math
f(\alpha, \beta) = L\left(\theta + \alpha d_1 + \beta d_2\right),
```

где `d1`, `d2` — случайные направления в пространстве параметров после filter-wise normalization.  
Требуется:
- вычислить `f(alpha, beta)` на сетке `[-r, r] x [-r, r]`;
- построить 1D-срезы `f(alpha, 0)` и `f(0, beta)`;
- сравнить аппроксимации `q1/q2/q3` по метрикам и трендам по радиусу `r`.

## 3. Methodology

### Модели
- `model1`: residual ResNet-like (с shortcut-связями).
- `model2`: plain-вариант той же структуры (без residual-суммирования).

### Pipeline
1. Обучение на CIFAR-10 (`src/train.py`) или загрузка чекпоинта.
2. Расчёт 2D-surface (`src/surface.py`).
3. Квадратичные аппроксимации (`src/quadratic_fit.py`):
   - `q1`: full quadratic + PD-проекция,
   - `q2`: diagonal quadratic,
   - `q3`: Hessian-based FD approximation.
4. Метрики и sweep по радиусам (`src/metrics.py`).
5. Визуализации (`src/plotting.py`).

### Важное свойство воспроизводимости
При фиксированном `SEED` направления `d1`, `d2` воспроизводимы. Для разных радиусов в одном запуске используется одна и та же плоскость сравнения.

## 4. Dataset / Input Data

- Датасет: `CIFAR-10` через `torchvision.datasets.CIFAR10`.
- train transforms: `RandomCrop(32, padding=4)`, `RandomHorizontalFlip`, `Normalize`.
- val transforms: `ToTensor`, `Normalize`.
- Локальное размещение: `data/raw/`.

## 5. Experiments

Покрытые сценарии:
- 2D surface + `q1/q2/q3` (базовый эксперимент),
- 1D-срезы из той же плоскости,
- sweep по радиусу `RADIUS_LIST = [0.05, 0.1, 0.2, 0.3, 0.5, 1.0]`.

Быстрый режим для оперативного обновления отчётных таблиц:
- `--grid-steps 21 --max-batches 1`.

## 6. Откуда берутся числа

Точность и хеши весов лежат в [trained_run.json](docs/trained_run.json), ошибки приближений — в [trained_surfaces.json](docs/trained_surfaces.json). Таблицы на этой странице, в [результатах](docs/results_summary.md) и в [отчёте](docs/report.md) собирает `python scripts/render_results.py`, а [тест](tests/test_trained_results.py) сверяет их с файлами.

Имя сохранённой поверхности содержит ключ: хэш данных, по которым считается loss (режим synthetic/real, число батчей и примеров), SHA-256 весов, радиус, размер сетки и seed направлений. Поверхность берётся из кэша только при полном совпадении ключа, файлы старого формата без ключа не читаются. Это проверяет [тест](tests/test_surface_cache.py).

## 7. Project Structure

```text
Loss-Landscape-Research-Pipeline-CIFAR-10-/
├── Makefile
├── README.md
├── config.py
├── requirements.txt
├── run_pipeline.py
├── scripts/
│   ├── control_run.py
│   ├── trained_run.py
│   └── render_results.py
├── tests/
├── src/
│   ├── model.py
│   ├── train.py
│   ├── surface.py
│   ├── quadratic_fit.py
│   ├── metrics.py
│   └── plotting.py
├── notebooks/
│   └── main_analysis.ipynb
├── data/
│   ├── raw/
│   └── processed/
└── docs/
    ├── CHANGELOG.md
    ├── CONTRIBUTING.md
    ├── abstract.md
    ├── reproducibility.md
    ├── results_summary.md
    ├── trained_run.json
    ├── trained_surfaces.json
    ├── archive/
    ├── implementation_report.md
    ├── report.md
    ├── final_gate.md
    └── roadmap.md
```

## 8. Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -U pip
python3 -m pip install -r requirements.txt
```

## 9. How to Run

### Full run (train + analysis)
```bash
python3 run_pipeline.py --model model1
```

### Analysis only (if checkpoint exists)
```bash
python3 run_pipeline.py --model model1 --skip-train
```

### Форсировать устройство (CPU / CUDA / MPS)
```bash
# Форсировать CPU:
python3 run_pipeline.py --model model1 --skip-train --device cpu
```

### Fast run (for quick research iteration)
```bash
python3 run_pipeline.py --model model1 --skip-train --grid-steps 21 --max-batches 1
```

### Smoke run without CIFAR-10
```bash
MPLBACKEND=Agg python3 run_pipeline.py \
  --model model1 \
  --skip-train \
  --synthetic-smoke \
  --synthetic-samples 128 \
  --grid-steps 5 \
  --radius-default 0.1 \
  --radius-list 0.1 \
  --max-batches 1
```

## 10. Reproducibility

Кратко:
- фиксирован `SEED=42`;
- `d1/d2` сохраняются в `.npz` вместе с `theta_flat`;
- pipeline детерминирован на уровне протокола, но численно может отличаться между CPU/GPU.

Подробный protocol: `docs/reproducibility.md`.

## 11. Повторить результаты

```bash
python src/train.py --model model1
python src/train.py --model model2
python scripts/trained_run.py accuracy
python scripts/trained_run.py surfaces
python scripts/render_results.py
```

CIFAR-10 скачается в `data/raw/`. Веса в репозитории не хранятся, их SHA-256 записан в [trained_run.json](docs/trained_run.json).

## 12. Limitations

- Расчёт surface дорогой по времени (особенно при `51x51` и `max_batches=10`).
- Значения зависят от платформы (CPU/GPU, версии BLAS/CUDA), хотя качественные тренды сохраняются.
- В текущей политике репозитория heavy-артефакты (`.npz`, `.pth`, large PNG sets) не коммитятся.

## 13. Future Work

- Sweep по `eps` для `q3` и анализ устойчивости.
- Повторить обучение с несколькими `seed`: сейчас каждая архитектура обучена один раз.
- Сравнение `train-loss surface` vs `val-loss surface`.

## 14. Authors / Course / Context

- Авторы — Павел Тищенко и Илья Воронин.
- Контекст: проектная лабораторная работа по анализу loss landscape.
- Статья-ориентир: Li et al., [*Visualizing the Loss Landscape of Neural Nets*](https://arxiv.org/abs/1712.09913) (NeurIPS 2018).

## 15. Repository Policy

- В текущей версии проекта отдельный файл лицензии не публикуется.
- Для публичного OSS-релиза вопрос лицензирования должен быть согласован отдельно.

---

## Дополнительно

- Техническая детализация: `docs/implementation_report.md`
- Сводка результатов: `docs/results_summary.md`
- Синтетический тест и чек-лист проверки: `docs/final_gate.md`
- Правила contribution: `docs/CONTRIBUTING.md`
