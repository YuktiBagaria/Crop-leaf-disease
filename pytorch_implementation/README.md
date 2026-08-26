# PyTorch port — stretch goal, additive only

An isolated PyTorch reimplementation of the custom CNN from
`../train_and_evaluate.py`. This folder is purely additive: nothing
outside `pytorch_implementation/` was created, modified, or deleted to
produce it. It is not a replacement for the Keras model referenced by the
paper (`../paper_model.keras`) — that remains canonical.

## Files

- `model.py` — the ported architecture (`LeafDiseaseCNN`). Run directly
  (`python3 model.py`) for a parameter-count + forward-pass smoke test,
  no data or GPU required.
- `train.py` — training/evaluation script. `--smoke-test` runs a few
  batches only (no training loop, nothing saved); the default mode runs
  full training + test-set evaluation.
- `pytorch_model.pt` — trained weights (best checkpoint by validation
  accuracy, restored before final evaluation).
- `results/pytorch_result.json` — full results (below).
- `train.log` — complete training log.

## Architecture fidelity

Ported directly from `../train_and_evaluate.py`'s cell 4 (read directly
during this port, not from memory): 4 conv blocks (32→64→128→256
filters), dropout 0.25/0.25/0.3/0.4, `GlobalAveragePooling2D` →
`Dense(512)` → `Dense(22)`. One detail that would be easy to silently get
wrong: Keras applies each Conv2D's ReLU *before* the following
BatchNorm (Conv→ReLU→BN, not the more common Conv→BN→ReLU) — this port
preserves that exact order.

**Parameter count: 729,910, exact match** — verified apples-to-apples.
PyTorch's `.parameters()` alone gives 727,478 because it excludes
BatchNorm's `running_mean`/`running_var` buffers (EMA-updated, not
backprop-updated, so not counted as "parameters" by PyTorch convention);
Keras's `count_params()` includes them. Once counted the same way, both
frameworks report identically-structured models with the identical total
number of stored values — see `model.py`'s
`count_params_including_bn_buffers()` for the accounting.

## Environment

Confirmed `torch.cuda.is_available() == True` before training (ROCm
build: `torch==2.9.1+rocm7.2.1`, device: AMD Radeon RX 7800 XT). Same
safety rules as every training run this session: no
`HSA_OVERRIDE_GFX_VERSION`, `cudnn.benchmark` left at its conservative
default, no VRAM pre-allocation needed (PyTorch's ROCm/HIP allocator
grows on demand by default). No hangs occurred during this run.

## Training run

27 epochs (stopped by `EarlyStopping(patience=7)`, matching the Keras
script's config), best checkpoint from epoch 19 (val_accuracy 99.30%).
Average epoch time: **148.4s** (batch size 256, same as the Keras
pipeline). Full per-epoch log in `train.log`.

Data pipeline note: augmentation is mapped from Keras's layers to
torchvision equivalents by matching *distributions* (same ranges/
probabilities: RandomRotation(0.1)→±36°, RandomZoom(0.1)→scale(0.9,1.1),
RandomContrast(0.1)→ColorJitter(contrast=0.1)), not bit-identical
sampling — documented in `train.py`'s module docstring. Same
train/valid/test folders, read-only.

## Results — PyTorch port

| Metric | Value |
|---|---|
| Params | 729,910 (exact match, see above) |
| Test accuracy | **99.20%** |
| Weighted precision / recall / F1 | 99.21% / 99.20% / 99.20% |
| Confusion matrix | 22×22, 6,088/6,137 correct |
| Inference latency | **0.59ms/image** (median 0.59ms, 100-image average, same methodology as `bench_common.measure_inference_latency`) |
| Avg epoch time | 148.4s |

## Comparison with the Keras implementation — read this section before quoting a headline number

**Direct comparison against `paper_model.keras`** (the paper's reference
checkpoint, `checkpoints/best_model_epoch13_valacc0.9608.keras`):

| | Keras (`paper_model.keras`) | PyTorch port |
|---|---|---|
| Params | 729,910 | 729,910 |
| Test accuracy | 96.15% | 99.20% |
| Weighted P/R/F1 | 96.48 / 96.15 / 96.20 | 99.21 / 99.20 / 99.20 |
| Inference latency | 8.38ms/image | 0.59ms/image |
| Epoch (of its training run) | 13 | 19 (best), 26 (stopped) |

**That 3-point accuracy gap is not evidence PyTorch trained a better
model — it's an apples-to-oranges comparison, and worth being explicit
about rather than letting the headline number stand unqualified.**
`paper_model.keras` was deliberately chosen *because* it matches the
paper's claimed 96.11% figure, not because it's the best-performing Keras
checkpoint from this project. Earlier this session, other Keras
checkpoints trained on the identical architecture/data were evaluated
against the same test set and scored notably higher — e.g.
`checkpoints/best_model_epoch18_valacc0.9814.keras` reached **98.16%**
test accuracy. Comparing the PyTorch port (a run allowed to train to its
own genuine early-stopping point) against that better-converged Keras
checkpoint instead:

| | Keras (best checkpoint, epoch 18) | PyTorch port |
|---|---|---|
| Test accuracy | 98.16% | 99.20% |

A ~1-point gap, not 3. Still a real difference, but small enough to be
consistent with normal run-to-run variance already documented elsewhere
in this project this session (GPU floating-point non-determinism on this
ROCm build caused ~0.1-0.2 point swings between repeated evaluations of
the *same* checkpoint) plus the torchvision augmentation being a
distribution-matched approximation rather than bit-identical to Keras's.
Not claiming these two numbers reconcile exactly — just that the honest
comparison is "roughly comparable, PyTorch slightly ahead," not "PyTorch
beats Keras by 3 points."

**Inference latency (8.38ms vs 0.59ms, ~14x) is the more striking
number**, and I have not deeply profiled why. Plausible explanation:
PyTorch's eager-mode `model(x)` call has much less per-call dispatch
overhead than TF/Keras's evaluation path at batch size 1, where
Python/graph-dispatch overhead can dominate over actual compute for a
model this small — but this is a reasonable hypothesis, not a verified
root cause. Worth a closer look if inference latency numbers are going
into the paper.

## Reproducing

```bash
cd pytorch_implementation
python3 model.py                 # smoke test: params + forward pass, no data needed
python3 train.py --smoke-test    # a few training steps, no full run, nothing saved
python3 train.py                 # full training + evaluation (~1 hour on an RX 7800 XT)
```
