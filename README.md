# Loss Landscape · CIFAR-10

**Насколько точно квадратичная функция описывает окрестность весов нейросети?** В проекте строятся одномерные профили и двумерные сечения функции потерь. Для каждой плоскости сравниваются полная и диагональная регрессии, а также приближение через конечные разности.

[Протокол](docs/reproducibility.md) · [Статус измерений](docs/results_summary.md) · [Реализация](src/quadratic_fit.py) · [Запуск](#9-how-to-run)

| Вариант | Что проверяем |
|---|---|
| `q1` | Полная квадратичная форма с перекрёстным членом |
| `q2` | Диагональное приближение без взаимодействия направлений |
| `q3` | Локальная аппроксимация с оценкой Гессиана конечными разностями |

> **Статус эксперимента.** Сохранённое сечение на сетке 5×5 при `r=0.1` воспроизводится на синтетических входах. [Контрольный прогон на CIFAR-10](docs/control_run.md) показал, что использованный чекпоинт `model1` не обучен: точность на тесте 9,68 %, потеря ≈ ln 10. Поэтому оба результата описывают окрестность необученной сети. Для выводов о CIFAR-10 нужен обученный чекпоинт.
>
> **24 декабря 2026.** [Отчёт в PDF от 6 мая 2026](docs/archive/отчет.pdf) перенесён в архив и заменён [отчётом в репозитории](docs/report.md). Таблица 2 в нём подана как результат на CIFAR-10, но её числа совпадают с синтетическим smoke-прогоном на сетке 5×5. Точность после обучения и сравнение двух сетей в нём ничем в репозитории не подтверждены.

Павел Тищенко и Илья Воронин · Проект по методам оптимизации

## 1. Вопрос исследования

Что меняется при увеличении радиуса сечения и какова цена упрощения полной квадратичной формы до диагональной? Для сравнения фиксируются веса и направления. Для проверки устойчивости эксперимент нужно повторить на нескольких плоскостях.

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

## 6. Статус результатов

[Сводка и происхождение измерений](docs/results_summary.md) отделяют техническую проверку от эксперимента на изображениях CIFAR-10. Пока нет подтверждённого сравнения двух архитектур в одинаковых условиях.

Имя сохранённой поверхности содержит ключ: хэш данных, по которым считается loss (режим synthetic/real, число батчей и примеров), SHA-256 весов, радиус, размер сетки и seed направлений. Поверхность берётся из кэша только при полном совпадении ключа, файлы старого формата без ключа не читаются. Это проверяет [тест](tests/test_surface_cache.py).

## 7. Project Structure

```text
Loss-Landscape-Research-Pipeline-CIFAR-10-/
├── Makefile
├── README.md
├── config.py
├── requirements.txt
├── run_pipeline.py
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

## 11. Что проверить в следующем прогоне

Обучить `model1` и проверить точность на тесте. [Скрипт контрольного прогона](scripts/control_run.py) записывает тип входов, SHA-256 чекпоинта, размер сетки и число батчей. Сравнить `q1`, `q2` и `q3` на одних весах и направлениях, затем повторить протокол для второй архитектуры.

## 12. Limitations

- Расчёт surface дорогой по времени (особенно при `51x51` и `max_batches=10`).
- Значения зависят от платформы (CPU/GPU, версии BLAS/CUDA), хотя качественные тренды сохраняются.
- В текущей политике репозитория heavy-артефакты (`.npz`, `.pth`, large PNG sets) не коммитятся.

## 13. Future Work

- Sweep по `eps` для `q3` и анализ устойчивости.
- Несколько случайных плоскостей (несколько `seed`) с оценкой `mean±std`.
- Сравнение `train-loss surface` vs `val-loss surface`.
- Полный прогон `model2` для проверки гипотезы о влиянии остаточных связей.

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
