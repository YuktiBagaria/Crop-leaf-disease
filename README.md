# Multi-Crop Leaf Disease Classification (CNN)

A lightweight custom CNN for multi-crop plant leaf disease classification
across apple, corn, grape, and tomato — 22 classes, PlantVillage-derived
images. This repository supports a paper submitted to **CIARP 2026**
(Iberoamerican Congress on Pattern Recognition).

## Model

`paper_model.keras` is the canonical trained model referenced by the
paper — a 4-block CNN (filters 32→64→128→256, GlobalAveragePooling2D
head, 729,910 parameters), measured at **96.15% test accuracy** on the
held-out `test/` split. See `reviewer_analysis/architecture/` for a full,
verified architecture breakdown (every layer's shape/params, derived
directly from the loaded checkpoint) and `reviewer_analysis/` for the
class-distribution and imbalance analysis.

This repo also includes an ImageNet-pretrained transfer-learning
baseline for comparison, `mobilenetv3_baseline.keras` (93.76% test
accuracy), with full results in `bench_results/`. A second baseline,
**ResNet50 (93.76% test accuracy), is not shipped as a weights file** —
at 157MB it's over GitHub's 100MB per-file limit, and it's cheap to
reproduce: `python3 train_resnet50.py` regenerates it in about
**14 minutes** (both transfer-learning phases, on an AMD Radeon RX
7800 XT). Its results are still in `bench_results/resnet50_result.json`.

## Dataset

Images come from a Roboflow Universe project:

> **i_cannot_not_anymore** (v2), exported 2025-08-04.
> https://universe.roboflow.com/ivp-opfcg/i_cannot_not_anymore-effwk
> Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
> Provided by a Roboflow user; hosted via Roboflow (https://roboflow.com).

Per Roboflow's export documentation, images were auto-oriented, resized
to 128×128, and augmented (horizontal/vertical flip, ±7° shear,
salt-and-pepper noise) to produce multiple versions of each source photo
before the dataset was split.

**Exact export archived for traceability:** exported via roboflow.com on
**August 4, 2025 at 8:15 AM GMT** (63,116 images total) — recorded
verbatim in `README.roboflow.txt` in this repo, in case the live
Roboflow project is later moved, renamed, or reorganized by its owner.

**The dataset is not included in this repository** (63,000+ image files —
outside normal git-repo practice, and better served by linking to the
canonical Roboflow source than re-hosting a copy). To reproduce:

1. Download the dataset from the Roboflow project link above (folder-structured export).
2. Place it at the repo root as `train/`, `valid/`, `test/` (80:10:10 split,
   22 class subfolders each, matching Roboflow's own export layout).

## Environment

**This project depends on a self-built ROCm TensorFlow
(`tensorflow_rocm==2.20.0.dev0+selfbuilt`) — not a package you can
`pip install` from PyPI.** Tested on an AMD Radeon RX 7800 XT (gfx1101)
against ROCm 7.2.x. You must build TensorFlow from source against your
ROCm install before installing anything else in this repo.
See `requirements.txt` for the exact pinned versions of everything else,
and the `[TODO]` note in that file — the specific build steps used for
the ROCm TensorFlow wheel are not yet documented here.

Once the ROCm TensorFlow build is in place:

```bash
pip install -r requirements.txt
# or: conda env create -f environment.yml
```

Before any training/evaluation run, confirm the GPU is actually being
used (this project's scripts print this automatically):

```python
import tensorflow as tf
print(tf.__version__)
print(tf.config.list_physical_devices('GPU'))
```

If `list_physical_devices('GPU')` returns an empty list, you're silently
running on CPU — check your ROCm install before proceeding.

## Running evaluation

```bash
python3 evaluate.py                                    # evaluates paper_model.keras against test/
python3 evaluate.py --model mobilenetv3_baseline.keras  # evaluate any other checkpoint
```

(To evaluate the ResNet50 baseline, regenerate it first — see "Training"
below — then point `--model` at `resnet50_baseline.keras`.)

Reports test accuracy, weighted precision/recall/F1, and a confusion-matrix
summary. Read-only — never modifies the checkpoint it loads.

## Training

`train_and_evaluate.py` reproduces the custom CNN's training pipeline
(data loading, augmentation, model definition, training loop, and
evaluation) end to end — converted from `training_notebook.ipynb`, the
original notebook, which is also included for reference. `train_mobilenetv3.py` /
`train_resnet50.py` (with `bench_common.py` as shared infrastructure)
reproduce the two transfer-learning baselines — see their docstrings for
the two-phase (frozen base → selective unfreeze) approach and CLI usage
(`--probe-only` for a quick 1-epoch timing check before committing to a
full run). `python3 train_resnet50.py` (full run, no `--probe-only`)
takes about **14 minutes** on an AMD Radeon RX 7800 XT and produces
`resnet50_baseline.keras`, which is not shipped in this repo (see
"Model" above).

## Repository structure

```
paper_model.keras            canonical model (see above)
evaluate.py                  evaluate any checkpoint against test/
train_and_evaluate.py        full training + evaluation pipeline (custom CNN)
training_notebook.ipynb      original notebook train_and_evaluate.py was converted from
train_mobilenetv3.py         MobileNetV3Small transfer-learning baseline
train_resnet50.py            ResNet50 transfer-learning baseline (weights not shipped, see above)
bench_common.py              shared benchmarking utilities
bench_report.py              prints the params/time/accuracy/latency comparison table
mobilenetv3_baseline.keras   trained baseline weights
bench_results/                benchmark result JSON/CSV files
reviewer_analysis/            architecture diagrams, class-distribution analysis
LICENSE                      MIT (code only -- dataset is separately CC BY 4.0)
CITATION.md                  BibTeX stub for citing this work
```

## Citation

See `CITATION.md` for a BibTeX stub — this work is accepted at CIARP
2026; author names, DOI, and page numbers will be filled in once the
camera-ready proceedings entry is finalized.
