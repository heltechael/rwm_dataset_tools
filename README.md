# RoboWeedMaPS Dataset Tools

A toolkit for extracting YOLO-format training datasets from the RoboWeedMaPS (RWM) SQL Server and training YOLOv11 object detection models on the result. Built and maintained by the **Computer Vision in Biosystems** research group at Aarhus University.

## Overview

RoboWeedMaPS (RWM) is a large, ongoing collection of top-down field images annotated with crop and weed bounding boxes. This repository does two things:

1. **Dataset extraction** — queries the RWM SQL database, resolves species-level labels into a target class list via an EPPO taxonomy hierarchy, filters by training approval / spatial geometry / upload IDs, and writes a YOLO-compatible dataset to disk.
2. **YOLOv11 training** — a thin config-driven wrapper around Ultralytics YOLO that reads a single YAML file describing the model, dataset, optimizer, augmentation, and loss.

Inference is explicitly **not** in scope for this repo.

Key features:

- SQL Server queries with joins across `Images`, `Annotations`, `AnnotationData`, `PlantInfo`, and `Uploads`.
- EPPO taxonomy walking via `config/weed_data.csv` so fine-grained species (e.g. `LOLPE`) fold up to the nearest target class (e.g. `1GRAF`, `PPPMM`).
- Special handling for PSEZ (Plant Stem Emergence Zone) annotations — kept only when the PSEZ center lies inside a valid crop bbox (`ZEAMX`, `BEAVA`, `BRSOL`).
- **GeoJSON spatial filtering** — restrict extraction to images whose GPS points intersect a polygon, evaluated server-side in SQL Server using `geography::STIntersects`.
- **Force-include uploads** — explicit `UploadId` list that bypasses the spatial filter (useful for non-geotagged uploads like OPPD).
- Symlink-by-default or copy output (configurable per-run).
- Deterministic `fixed_sets` for train/val/test assignment of specific uploads and ImageIds.
- YOLOv5 and YOLOv11 output formats; YOLOv11 uses `imgsz=1600` by default.
- Sample training config (`training/configs/model_configs/cropweedx_2.5.0.yaml`) with Focal Loss, AdamW, and full augmentation controls.

## Installation

All Python execution is expected to run inside the `roboweedmaps` conda environment on AU-Loke:

```bash
git clone <repo-url> rwm_dataset_tools
cd rwm_dataset_tools
pip install -r requirements.txt
```

> `requirements.txt` does **not** list `ultralytics` itself — Ultralytics ships via the conda environment. Don't `pip install ultralytics` on top or version drift will bite.

### Database credentials (`.env`)

Database credentials are loaded from a `.env` file in the project root at config-load time. `.env` is gitignored — never commit it.

```bash
cp .env.example .env
# edit .env and fill in the values
```

`.env` must define the following variables:

| Variable | Example |
|---|---|
| `RWM_DB_SERVER` | `localhost` |
| `RWM_DB_NAME` | `RoboWeedMaps` |
| `RWM_DB_USER` | `SA` |
| `RWM_DB_PASSWORD` | *(your password)* |
| `RWM_DB_DRIVER` | `ODBC Driver 17 for SQL Server` |

At load time, `rwm_dataset_tools.utils.config.load_config` reads the `.env` file (via `python-dotenv`) and injects the values into `config['database']`. If any variable is missing the loader raises a clear error. Alternatively, export the variables in your shell and `.env` becomes optional.

## Dataset Extraction

The main entry point is `run.py`. It loads a config, applies optional CLI overrides, runs the extraction pipeline, and writes `dataset.yaml` + `images/{train,val,test}/` + `labels/{train,val,test}/` to the output directory.

### Basic usage

```bash
# Default: YOLOv11 format, imgsz=1600, output to /fast_data/rwm_dataset_yolov11/
conda run -n roboweedmaps python run.py

# Override the output directory
conda run -n roboweedmaps python run.py --output-dir /fast_data/my_dataset

# Copy images to NVMe instead of symlinking (I/O-bound training)
conda run -n roboweedmaps python run.py --copy-images --output-base-dir /fast_data

# Sanity-check DB connection + schema without writing files
conda run -n roboweedmaps python run.py --debug-db --dry-run
```

### Filtering options

```bash
# Geographic filter — only images whose GPS point falls inside the GeoJSON polygon(s)
conda run -n roboweedmaps python run.py --geojson-filter /path/to/zone.geojson

# Force-include specific uploads (e.g. OPPD non-geotagged uploads that a spatial
# filter would otherwise exclude). CLI list overrides the YAML `include_uploads` list.
conda run -n roboweedmaps python run.py --include-uploads 578 579 600

# Combine both: Danish fields only, plus OPPD uploads that have no GPS data
conda run -n roboweedmaps python run.py \
    --geojson-filter /path/to/denmark.geojson \
    --include-uploads 578 579 600
```

### Alternate configs

```bash
# 4-class Australia/OREI variant (PPPMM, PPPDD, VICFX, ZEAMX)
conda run -n roboweedmaps python run.py --config config/australia_orei.yaml

# Alternative output format
conda run -n roboweedmaps python run.py --format yolov5
```

### All CLI flags

| Flag | Default | Purpose |
|---|---|---|
| `--config` | `config/models/yolov11.yaml` | Path to YAML config (supports `inherit:`) |
| `--format` | `yolov11` | Output format: `yolov5` or `yolov11` |
| `--output-dir` | *(from config)* | Override dataset output directory |
| `--output-base-dir` | `/fast_data` | Base directory used when `--output-dir` is not set |
| `--copy-images` | `False` | Copy images instead of symlinking |
| `--geojson-filter` | *(none)* | Path to GeoJSON polygon for spatial filtering |
| `--include-uploads` | *(from config)* | Space-separated `UploadId` list to force-include |
| `--seed` | `42` | Random seed for the train/val/test split |
| `--log-level` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` / `CRITICAL` |
| `--debug-db` | `False` | Run DB structure checks before extraction |
| `--dry-run` | `False` | DB checks only; write no files |

## Configuration

Configs live in `config/` and use a YAML `inherit:` directive for composition. `config/models/yolov11.yaml` inherits from `config/default.yaml` and overrides `img_size` and a few other fields.

| File | Purpose |
|---|---|
| `config/default.yaml` | Base config — DB credentials, ~45-class EPPO list, splits, held-back images, `include_uploads` defaults |
| `config/models/yolov11.yaml` | YOLOv11 overrides (`imgsz=1600`) |
| `config/models/yolov5.yaml` | Legacy YOLOv5 overrides (`imgsz=1280`) |
| `config/australia_orei.yaml` | 4-class subset for OREI / Australian field experiments |
| `config/weed_data.csv` | EPPO taxonomy hierarchy (child → parent) |
| `config/blacklist_plant_ids_annotation.csv` | PlantIds always excluded |

Key configurable fields under `dataset:` in `config/default.yaml`:

- `eppo_codes` — the target class list. Class indices are assigned in list order, so **order matters** once labels are written.
- `split_probabilities` — default `train: 0.85 / val: 0.15 / test: 0.00`.
- `fixed_sets` — `train_uploads`, `val_uploads`, `test_uploads`, `train_images`, `val_images`, `test_images` that pin specific items to a split regardless of the seed.
- `held_back_images` — ImageIds excluded from all splits (known quality issues).
- `psez_crops` — the crops whose bounding boxes validate PSEZ annotations (default `['ZEAMX', 'BEAVA', 'BRSOL']`).
- `include_uploads` — UploadIds force-included even when a GeoJSON filter is active.
- `geojson_filter_path` — optional YAML-level GeoJSON path (CLI `--geojson-filter` overrides).

## Output Dataset Structure

```
/fast_data/rwm_dataset_yolov11/
├── dataset.yaml        # Ultralytics descriptor: nc, names, paths
├── images/
│   ├── train/          # {ImageId}.jpg — symlinks to /data/roboweedmaps/images/...
│   ├── val/
│   └── test/
└── labels/
    ├── train/          # {ImageId}.txt — one line per annotation, YOLO format
    ├── val/
    └── test/
```

Each label line follows the standard YOLO format:

```
<class_id> <x_center> <y_center> <width> <height>
```

with coordinates normalized to `[0, 1]` and clipped to image bounds.

## Training a YOLOv11 Model

A single sample training config is included in the repo at `training/configs/model_configs/cropweedx_2.5.0.yaml`. It is self-contained: base weights, dataset path, image size, epochs, batch size, optimizer, augmentation, and loss are all specified.

### Run training

```bash
conda run -n roboweedmaps python training/scripts/train_yolov11.py \
    --config training/configs/model_configs/cropweedx_2.5.0.yaml
```

Optional CLI overrides:

```bash
# Override base weights (e.g. resume from a previous CropWeedX best.pt)
conda run -n roboweedmaps python training/scripts/train_yolov11.py \
    --config training/configs/model_configs/cropweedx_2.5.0.yaml \
    --model_weights /fast_data/auloke_training_runs/cropweedx_2.5.0/weights/best.pt

# Override CUDA device
conda run -n roboweedmaps python training/scripts/train_yolov11.py \
    --config training/configs/model_configs/cropweedx_2.5.0.yaml \
    --device 0
```

### Sample config structure

`cropweedx_2.5.0.yaml` is organized into six sections:

| Section | Keys (examples from the sample) |
|---|---|
| `model` | `base_weights: /fast_data/default_models/yolo11x.pt` |
| `dataset` | `path: /fast_data/rwm_dataset_yolov11/dataset.yaml`, `img_size: 1600` |
| `training` | `epochs: 300`, `batch_size: 4`, `workers: 16`, `device: "0"`, `patience: 0`, `cache_images: true`, `box_loss_gain: 7.5`, `cls_loss_gain: 2.0`, `dfl_loss_gain: 1.5` |
| `optimizer` | `name: AdamW`, `lr0: 0.001`, `lrf: 0.001`, `warmup_epochs: 1.0` |
| `augmentation` | `hsv_h/s/v`, `degrees: 2.0`, `translate: 0.05`, `scale: 0.15`, `flipud: 0.5`, `fliplr: 0.5`, `mosaic: 0.5`, `mixup: 0.0`, `copy_paste: 0.0` |
| `loss` | `type: focal`, `focal_loss_gamma: 1.5` |
| `output` | `project: /fast_data/auloke_training_runs/`, `name: cropweedx_2.5.0`, `exist_ok: true` |

Tune any of these by copying the sample to a new file and editing in place. The wrapper passes all fields straight through to `ultralytics.YOLO.train()`.

### Verifying a dataset before a long training run

```bash
# Load the dataset through Ultralytics and sanity-check image/label pairing
conda run -n roboweedmaps python training/scripts/test_extraction.py \
    --dataset /fast_data/rwm_dataset_yolov11/dataset.yaml
```

## Repository Layout

```
rwm_dataset_tools/
├── run.py                              # Extraction CLI entry point
├── config/
│   ├── default.yaml                    # Base config (DB, class list, splits)
│   ├── australia_orei.yaml             # 4-class OREI/Australia variant
│   ├── weed_data.csv                   # EPPO taxonomy hierarchy
│   ├── blacklist_plant_ids_annotation.csv
│   └── models/
│       ├── yolov11.yaml                # imgsz=1600
│       └── yolov5.yaml                 # imgsz=1280 (legacy)
├── rwm_dataset_tools/                  # Importable Python package
│   ├── database/
│   │   ├── connection.py               # pyodbc connection wrapper
│   │   ├── queries.py                  # SQL joins + spatial / upload filters
│   │   └── debug.py                    # Schema sanity checks
│   ├── dataset/
│   │   ├── extraction.py               # Pipeline orchestrator
│   │   ├── processing.py               # PSEZ, EPPO resolution, split assignment
│   │   └── formats/
│   │       ├── yolo.py                 # Directory + YOLO label writing
│   │       ├── yolov11.py              # imgsz=1600, symlink default
│   │       └── yolov5.py               # imgsz=1280
│   └── utils/
│       ├── config.py                   # YAML loader with `inherit:` support
│       ├── taxonomy.py                 # Loads weed_data.csv into EPPO maps
│       ├── geometry.py                 # GeoJSON → SQL Server WKT
│       ├── path.py                     # Symlink / copy helpers
│       └── logging.py
└── training/
    ├── scripts/
    │   ├── train_yolov11.py            # YAML-driven Ultralytics wrapper
    │   └── test_extraction.py          # Dataset load check
    ├── configs/model_configs/
    │   └── cropweedx_2.5.0.yaml        # Sample training config
    └── utils/
        ├── augmentations.py
        └── metrics.py
```

## EPPO Class List (default config)

The default config maps everything to a ~45-class list mixing generic fallbacks, crops, and specific weeds:

- **Generic fallbacks**: `PPPMM` (monocot weed), `PPPDD` (dicot weed)
- **Crops**: `VICFX` (faba bean), `PIBSA` (field pea), `ZEAMX` (maize), `SOLTU` (potato), `SPQOL` (spinach), `BEAVA` (sugar beet), `BRSOL` (white cabbage), `FAGES` (buckwheat), `1LUPG` (lupinus), `LENCU` (lentil), `BRSNN` (brassica napus)
- **Grasses**: `1GRAF` (poaceae), `VLPMY` (vulpia myuros), `POAAN` (poa annua)
- **Specific weeds**: `CIRAR`, `CHEAL`, `FUMOF`, `1MATG`, `GERMO`, `EPHHE`, `EQUAR`, `GALAP`, `1CRUF`, `SINAR`, `POLAV`, `VERPE`, `VIOAR`, `POLCO`, `TAROF`, `POLLA`, `ATXPA`, `SENVU`, `1POLF`, `1SONG`, `STEME`, `PAPRH`, `SOLNI`, `1RUMG`, `PAVSA`, `1TRFG`, `1BRSG`, `VERAR`, `1LACG`
- **Special**: `PSEZ` (Plant Stem Emergence Zone — only emitted around `ZEAMX`/`BEAVA`/`BRSOL` crop boxes)

The `australia_orei.yaml` variant collapses everything to four classes: `PPPMM`, `PPPDD`, `VICFX`, `ZEAMX`.

## EPPO Hierarchy Resolution

Most RWM annotations are at species level, but the target class list is at family or broader groupings. For each annotation, `find_relevant_eppo()` in `rwm_dataset_tools/dataset/processing.py` picks the nearest target class via:

1. **Direct match** — annotation's EPPO is already in the target list.
2. **Prefix match** — annotation's EPPO starts with a target code.
3. **Hierarchy walk** — traverse child → parent in `weed_data.csv` (max 10 levels) until a target is reached.
4. **Cotyledon fallback** — cotyledon ID `-100` → `PPPMM` (monocot), `-101` → `PPPDD` (dicot).
5. **Skip** — no match found; annotation excluded.

For **unapproved** annotations (`Approved = 0`), only the cotyledon fallback applies. Hierarchy walking is gated to approved annotations so noisy species-level labels don't propagate through the taxonomy.
