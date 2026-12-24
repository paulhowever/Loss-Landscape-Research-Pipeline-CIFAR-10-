# Reproducibility Protocol

Документ описывает, как воспроизвести эксперименты и получить сравнимые артефакты.

## 1. Environment

- Python: `3.11+`
- OS: macOS/Linux (GPU опционально)
- Установка:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -U pip
python3 -m pip install -r requirements.txt
```

## 2. Determinism Policy

- Базовый сид: `SEED = 42` (`config.py`).
- Для `compute_surface` используется фиксированный `seed`, поэтому направления `d1`, `d2` воспроизводимы.
- При sweep по радиусам с одинаковым `seed` используется одна и та же плоскость, что корректно для сравнения радиусов.
- Межплатформенная bit-exact воспроизводимость не гарантируется (CPU vs GPU), но качественные тренды должны совпадать.

## 2.1 Геометрия плоскости

После генерации случайных направлений `d1`, `d2` выполняется ортогонализация Грам-Шмидта:
`d2 ← d2 - (<d2,d1>/<d1,d1>) * d1`, затем перенормировка filter-wise.
Это гарантирует ортогональность осей плоскости и устраняет неоднозначность интерпретации
поверхности при визуализации.

## 3. Data Access

Ожидается CIFAR-10 в `data/raw/` через `torchvision`.

Если автоскачивание недоступно (SSL):
1. вручную положить `cifar-10-batches-py` в `data/raw/`,
2. либо создать symlink в `data/raw/cifar-10-batches-py`.

## 4. Canonical Commands

Сохранённая поверхность используется повторно только при совпадении ключа кэша: хэш данных, по которым считается loss (режим synthetic/real, число батчей и примеров), SHA-256 весов, радиус, размер сетки и seed направлений ([код](../src/surface.py), [тест](../tests/test_surface_cache.py)). Файлы `surface_{model}_r{radius}.npz` старого формата без ключа игнорируются. Для `--skip-train` в режиме CIFAR-10 нужен заранее подготовленный чекпоинт.

### 4.1 Smoke (без внешних зависимостей)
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

### 4.2 Fast research run
```bash
python3 run_pipeline.py --model model1 --skip-train --grid-steps 21 --max-batches 1
```

### 4.3 Full quality run
```bash
python3 run_pipeline.py --model model1 --skip-train
```

### 4.4 Обучение и числа отчёта

```bash
python src/train.py --model model1      # 30 эпох; после обрыва добавить --resume
python src/train.py --model model2
python scripts/trained_run.py accuracy  # docs/trained_run.json
python scripts/trained_run.py surfaces  # docs/trained_surfaces.json
python scripts/render_results.py        # таблицы страниц и рисунок
```

`--resume` восстанавливает веса, оптимизатор, планировщик и генератор случайных чисел PyTorch на CPU, от которого зависят порядок картинок и аугментации ([тест](../tests/test_training.py) сверяет веса с непрерванным обучением на CPU). Генератор NumPy и состояние видеокарты не сохраняются; в обучении они не используются. На GPU повтор до бита не гарантирован.

## 5. Expected Artifacts (local)

В `data/processed/results/`:
- `surface_*.npz`
- `metrics_vs_radius_*.csv`
- `metrics_1d_vs_radius_*.csv`
- `profile_1d_*.csv`
- `figures/*.png`

В `data/processed/checkpoints/`:
- `model*_final.pth`, `model*_epoch{10,20,30}.pth`
- `model*_last.pth`, `model*_history.json`

## 6. Artifact Publishing Policy

Репозиторий хранит код и документацию.  
Тяжёлые артефакты (`data/processed/**`, dataset в `data/raw/`) остаются локальными и игнорируются `.gitignore`.

Для ревью и отчёта публикуются:
- агрегированные таблицы и интерпретация (`docs/results_summary.md`),
- точность, потеря и SHA-256 чекпоинтов (`docs/trained_run.json`), ошибки приближений (`docs/trained_surfaces.json`).

## 7. Runtime Budget (ориентир)

- Full run (`51x51`, `max_batches=10`) на CPU может занимать часы.
- Fast run (`21x21`, `max_batches=1`) рассчитан на быструю итерацию и обновление отчёта.

## 8. Known Failure Modes

- SSL при загрузке CIFAR-10.
- Различия значений метрик между платформами.
- Длительное время расчёта при full-grid.
