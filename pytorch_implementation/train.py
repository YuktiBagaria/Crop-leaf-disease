"""
Trains and evaluates the PyTorch port of the custom CNN (see model.py) on
the SAME train/valid/test folders used by ../train_and_evaluate.py --
read-only access via torchvision.datasets.ImageFolder, nothing outside
pytorch_implementation/ is ever written to.

Data pipeline choices, and their Keras equivalents (../train_and_evaluate.py
cell 3), documented here rather than left implicit:

  Keras layer                    torchvision equivalent           Mapping rationale
  ----------------------------------------------------------------------------------
  Rescaling(1/255)                transforms.ToTensor()            ToTensor() converts
                                                                     PIL uint8 [0,255] to
                                                                     float [0,1] -- identical.
  RandomFlip("horizontal")        RandomHorizontalFlip(p=0.5)       direct equivalent.
  RandomRotation(0.1)             RandomRotation(degrees=36)        Keras's factor is a
                                                                     fraction of 2*pi; 0.1
                                                                     -> +/-36 degrees.
  RandomZoom(0.1)                 RandomAffine(degrees=0,           Keras zoom factor 0.1
                                     scale=(0.9, 1.1))               -> scale range [0.9,1.1].
  RandomContrast(0.1)             ColorJitter(contrast=0.1)         ColorJitter samples
                                                                     factor in [1-c, 1+c],
                                                                     matching Keras's range.

torchvision has no single primitive that reproduces Keras's exact
per-layer random-sampling implementation bit-for-bit -- this mapping
matches the *distributions* (same ranges/probabilities), not the exact
sampling code. Flagging this rather than claiming pixel-identical
augmentation between frameworks.

Order note: Keras applies Rescaling BEFORE augmentation; here Resize +
augmentation happen on the PIL image first, then ToTensor() last (the
conventional torchvision pattern). This does not materially change any of
the above ops (all are scale-invariant or self-normalizing), but is a
real ordering difference worth being honest about.

GPU / environment safety (matching this session's established rules):
  - No HSA_OVERRIDE_GFX_VERSION set (this env var forcing gfx1101 to
    identify as gfx1100 is suspected to have caused an earlier
    driver-level GPU hang on the TF/Keras side of this project).
  - No manual VRAM pre-allocation -- PyTorch's ROCm/HIP caching allocator
    grows on demand by default, equivalent to TF's memory-growth setting;
    nothing extra needs to be configured for that.
  - torch.backends.cudnn.benchmark left at its default (False) rather
    than enabled -- cudnn/MIOpen's autotuning-benchmark mode is the
    closest PyTorch analog to the XLA GEMM autotuner that caused this
    session's earlier hangs; staying conservative here rather than
    opting into similar autotuning behavior.
  - No XLA-equivalent compilation step exists in this eager-mode script,
    so that specific hang mechanism doesn't apply -- but watch for the
    same symptoms (an unkillable D-state process, /dev/kfd held) if
    anything looks stuck, and stop rather than waiting it out.
"""
import argparse
import json
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import LeafDiseaseCNN, count_params, count_params_including_bn_buffers

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(THIS_DIR)  # ../  -- read-only access only, never written to
TRAIN_DIR = os.path.join(REPO_ROOT, "train")
VALID_DIR = os.path.join(REPO_ROOT, "valid")
TEST_DIR = os.path.join(REPO_ROOT, "test")
RESULTS_DIR = os.path.join(THIS_DIR, "results")

IMG_SIZE = (128, 128)
BATCH_SIZE = 256  # matches train_and_evaluate.py's BATCH_SIZE
SEED = 42
MAX_EPOCHS = 50   # matches train_and_evaluate.py's epochs=50 ceiling
EARLY_STOP_PATIENCE = 7   # matches EarlyStopping(patience=7)
LR_PLATEAU_PATIENCE = 3   # matches ReduceLROnPlateau(patience=3)
LR_PLATEAU_FACTOR = 0.5   # matches ReduceLROnPlateau(factor=0.5)
LR_MIN = 1e-7              # matches ReduceLROnPlateau(min_lr=1e-7)
INITIAL_LR = 0.001          # matches Adam(learning_rate=0.001)


def build_transforms():
    train_tf = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=36),
        transforms.RandomAffine(degrees=0, scale=(0.9, 1.1)),
        transforms.ColorJitter(contrast=0.1),
        transforms.ToTensor(),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.ToTensor(),
    ])
    return train_tf, eval_tf


def build_loaders(batch_size=BATCH_SIZE, num_workers=4):
    train_tf, eval_tf = build_transforms()
    train_ds = datasets.ImageFolder(TRAIN_DIR, transform=train_tf)
    valid_ds = datasets.ImageFolder(VALID_DIR, transform=eval_tf)
    test_ds = datasets.ImageFolder(TEST_DIR, transform=eval_tf)

    assert train_ds.classes == valid_ds.classes == test_ds.classes, \
        "class ordering mismatch between train/valid/test -- should not happen with ImageFolder"

    g = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                               generator=g)
    valid_loader = DataLoader(valid_ds, batch_size=batch_size, shuffle=False,
                               num_workers=num_workers, pin_memory=torch.cuda.is_available())
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=torch.cuda.is_available())
    return train_loader, valid_loader, test_loader, train_ds.classes


def setup_device():
    print(f"torch version: {torch.__version__}")
    available = torch.cuda.is_available()
    print(f"torch.cuda.is_available(): {available}")
    if not available:
        print("WARNING: no ROCm/CUDA device detected -- this will run on CPU and be much slower.")
        return torch.device("cpu")
    print(f"Device: {torch.cuda.get_device_name(0)}")
    return torch.device("cuda")


def run_epoch(model, loader, criterion, optimizer, device, train_mode):
    model.train() if train_mode else model.eval()
    total_loss, total_correct, total_n = 0.0, 0, 0
    with torch.set_grad_enabled(train_mode):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if train_mode:
                optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            if train_mode:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            total_correct += (logits.argmax(dim=1) == y).sum().item()
            total_n += x.size(0)
    return total_loss / total_n, total_correct / total_n


def smoke_test():
    """One batch, forward + backward + optimizer step. No full epoch, no save."""
    print("=== SMOKE TEST: one batch, forward + backward + optimizer step only ===")
    device = setup_device()
    torch.backends.cudnn.benchmark = False  # see module docstring

    t0 = time.time()
    train_loader, valid_loader, test_loader, classes = build_loaders(num_workers=2)
    print(f"Classes ({len(classes)}): {classes[:3]}...")
    print(f"train/valid/test dataset sizes: {len(train_loader.dataset)}, "
          f"{len(valid_loader.dataset)}, {len(test_loader.dataset)}")

    model = LeafDiseaseCNN(num_classes=len(classes)).to(device)
    total = count_params(model)
    total_keras_equiv = count_params_including_bn_buffers(model)
    print(f"Trainable params: {total:,}  |  Keras-equivalent (+BN buffers): {total_keras_equiv:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=INITIAL_LR)

    batch_iter = iter(train_loader)
    x, y = next(batch_iter)
    print(f"First batch: x.shape={tuple(x.shape)}, y.shape={tuple(y.shape)}, "
          f"x.min={x.min():.3f}, x.max={x.max():.3f}")

    model.train()
    n_smoke_steps = 10  # a few steps, not a full epoch -- still "quick smoke test" territory
    step_times = []
    for i in range(n_smoke_steps):
        if i == 0:
            xb, yb = x, y
        else:
            try:
                xb, yb = next(batch_iter)
            except StopIteration:
                break
        xb, yb = xb.to(device), yb.to(device)
        t_step0 = time.time()
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t_step0
        step_times.append(dt)
        print(f"  step {i}: loss={loss.item():.4f}, wall time={dt:.3f}s")

    cold_start = step_times[0]
    steady_state = step_times[1:]
    steady_avg = sum(steady_state) / len(steady_state) if steady_state else cold_start
    print(f"\nStep 0 (cold start, includes MIOpen/ROCm kernel selection): {cold_start:.3f}s")
    print(f"Steps 1-{len(step_times)-1} (steady state) average: {steady_avg:.3f}s")

    n_train_batches = len(train_loader)
    projected_epoch_s_cold = cold_start * n_train_batches
    projected_epoch_s_steady = steady_avg * n_train_batches
    print(f"\nNaive projection using cold-start time: {projected_epoch_s_cold:.1f}s "
          f"({projected_epoch_s_cold/60:.1f} min) -- almost certainly a large overestimate.")
    print(f"Projection using steady-state time: {projected_epoch_s_steady:.1f}s "
          f"({projected_epoch_s_steady/60:.1f} min) -- still only {len(steady_state)} "
          f"steady-state samples, treat as a rough estimate, not a committed number.")
    print(f"\nTotal smoke-test wall time: {time.time() - t0:.1f}s")
    print("DONE (smoke test only -- no training loop was run, nothing was saved)")


def measure_inference_latency(model, device, image_paths, transform, n=100, warmup=10):
    """Same methodology as bench_common.measure_inference_latency: batch=1,
    100-image average, warmup discarded."""
    from PIL import Image
    model.eval()
    tensors = []
    for p in image_paths[:n]:
        img = Image.open(p).convert("RGB")
        t = transform(img).unsqueeze(0).to(device)
        tensors.append(t)

    with torch.no_grad():
        for t in tensors[:warmup]:
            _ = model(t)
        if device.type == "cuda":
            torch.cuda.synchronize()

        times_ms = []
        for t in tensors[warmup:]:
            t0 = time.time()
            _ = model(t)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times_ms.append((time.time() - t0) * 1000.0)

    import numpy as np
    times_ms = np.array(times_ms)
    return {
        "n_measured": int(len(times_ms)),
        "n_warmup": int(warmup),
        "mean_ms": float(times_ms.mean()),
        "median_ms": float(np.median(times_ms)),
        "std_ms": float(times_ms.std()),
    }


def full_train_and_evaluate():
    from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
    import numpy as np

    os.makedirs(RESULTS_DIR, exist_ok=True)
    device = setup_device()
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(SEED)

    train_loader, valid_loader, test_loader, classes = build_loaders()
    num_classes = len(classes)
    model = LeafDiseaseCNN(num_classes=num_classes).to(device)
    total_params = count_params_including_bn_buffers(model)
    print(f"Parameter count (Keras-equivalent): {total_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=INITIAL_LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=LR_PLATEAU_FACTOR,
        patience=LR_PLATEAU_PATIENCE, min_lr=LR_MIN,
    )

    best_val_acc = -1.0
    best_state = None
    epochs_without_improvement = 0
    epoch_times = []

    for epoch in range(MAX_EPOCHS):
        t0 = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, train_mode=True)
        val_loss, val_acc = run_epoch(model, valid_loader, criterion, optimizer, device, train_mode=False)
        dt = time.time() - t0
        epoch_times.append(dt)
        scheduler.step(val_loss)
        print(f"Epoch {epoch}: {dt:.1f}s  train_loss={train_loss:.4f} train_acc={train_acc:.4f}  "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}  lr={optimizer.param_groups[0]['lr']:.2e}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= EARLY_STOP_PATIENCE:
                print(f"Early stopping at epoch {epoch} (no improvement for {EARLY_STOP_PATIENCE} epochs)")
                break

    model.load_state_dict(best_state)
    torch.save(model.state_dict(), os.path.join(THIS_DIR, "pytorch_model.pt"))
    print(f"Saved best model (val_acc={best_val_acc:.4f}) to pytorch_implementation/pytorch_model.pt")

    # --- test-set evaluation ---
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            logits = model(x)
            preds = logits.argmax(dim=1).cpu().numpy()
            y_pred.extend(preds)
            y_true.extend(y.numpy())
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    test_acc = float((y_true == y_pred).mean())
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    print(f"\nTest accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"Weighted precision/recall/F1: {prec:.4f} / {rec:.4f} / {f1:.4f}")

    # --- inference latency, same methodology as bench_common.py ---
    _, eval_tf = build_transforms()
    test_image_paths = [p for p, _ in test_loader.dataset.samples]
    test_image_paths.sort()
    latency = measure_inference_latency(model, device, test_image_paths, eval_tf)
    print(f"Inference latency: {latency['mean_ms']:.2f}ms/image (median {latency['median_ms']:.2f}ms)")

    result = {
        "model_name": "PyTorch port (LeafDiseaseCNN)",
        "params_total": total_params,
        "batch_size": BATCH_SIZE,
        "epoch_times_s": epoch_times,
        "avg_epoch_time_s": sum(epoch_times) / len(epoch_times),
        "n_epochs_run": len(epoch_times),
        "best_val_accuracy": best_val_acc,
        "test_accuracy": test_acc,
        "precision_weighted": float(prec),
        "recall_weighted": float(rec),
        "f1_weighted": float(f1),
        "confusion_matrix_diagonal_sum": int(np.trace(cm)),
        "confusion_matrix_total": int(cm.sum()),
        "inference_latency": latency,
    }
    with open(os.path.join(RESULTS_DIR, "pytorch_result.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"Wrote {os.path.join(RESULTS_DIR, 'pytorch_result.json')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true",
                     help="One batch only, forward+backward+step. No training loop, nothing saved.")
    args = ap.parse_args()

    if args.smoke_test:
        smoke_test()
    else:
        full_train_and_evaluate()
