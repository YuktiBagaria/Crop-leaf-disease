"""
Shared utilities for the MobileNetV3Small / ResNet50 baseline benchmark
(REVIEWER_CHANGES.md item 2). Import this BEFORE importing tensorflow
anywhere else in the process -- it sets the ROCm environment variables
that TensorFlow reads at library-load time.

Environment matches the last several clean evaluation runs this session:
no HSA_OVERRIDE_GFX_VERSION (forcing gfx1101 to identify as gfx1100 is
suspected to have caused an earlier driver-level GPU hang), XLA JIT/
autotune disabled (the GEMM autotuner was the other half of that hang),
memory growth enabled.
"""
import os

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TF_FORCE_GPU_ALLOW_GROWTH', 'true')
os.environ.setdefault('TF_XLA_FLAGS', '--tf_xla_auto_jit=0')

import glob
import json
import time
import warnings

warnings.filterwarnings('ignore')

import numpy as np
import tensorflow as tf

REPO = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(REPO, "train")
VALID_DIR = os.path.join(REPO, "valid")
TEST_DIR = os.path.join(REPO, "test")
RESULTS_DIR = os.path.join(REPO, "bench_results")
IMG_SIZE = (128, 128)
SEED = 42
UNFREEZE_LAST_N = 20  # last N layers of the backbone unfrozen in phase 2


def setup_gpu():
    """Standing CLAUDE.md rule: confirm TF version + GPU pickup before any run."""
    print(f"TensorFlow version: {tf.__version__}", flush=True)
    gpus = tf.config.list_physical_devices('GPU')
    print(f"Physical GPUs: {gpus}", flush=True)
    if not gpus:
        print("!!! WARNING: no GPU detected, this run would fall back to CPU !!!", flush=True)
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(e, flush=True)
    return gpus


def build_augmentation():
    """Identical augmentation block to train_and_evaluate.py (Pipeline B)."""
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom(0.1),
        tf.keras.layers.RandomContrast(0.1),
    ])


def build_datasets(batch_size, preprocess_input_fn, use_cache=True):
    """
    Loads train/valid/test from the fixed 80:10:10 split (unmodified,
    seed=42 matching the original pipeline). Augmentation is applied to
    the raw 0-255 float image (identical code across every model this
    benchmark trains); the model-specific preprocess_input_fn (e.g.
    keras.applications.resnet50.preprocess_input, or a plain
    Rescaling(1/255) for a from-scratch model) is applied last, since
    pretrained ImageNet weights expect their own specific normalization.

    preprocess_input_fn: callable(image_tensor) -> normalized image_tensor
    """
    augmentation = build_augmentation()

    train_set = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR, labels='inferred', label_mode='categorical',
        batch_size=batch_size, image_size=IMG_SIZE, shuffle=True, seed=SEED,
    )
    valid_set = tf.keras.utils.image_dataset_from_directory(
        VALID_DIR, labels='inferred', label_mode='categorical',
        batch_size=batch_size, image_size=IMG_SIZE, shuffle=False, seed=SEED,
    )
    test_set = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR, labels='inferred', label_mode='categorical',
        batch_size=batch_size, image_size=IMG_SIZE, shuffle=False,
    )
    class_names = train_set.class_names

    def prep_train(image, label):
        image = augmentation(image, training=True)
        image = preprocess_input_fn(image)
        return image, label

    def prep_eval(image, label):
        image = preprocess_input_fn(image)
        return image, label

    AUTOTUNE = tf.data.AUTOTUNE
    train_set = train_set.map(prep_train, num_parallel_calls=AUTOTUNE)
    valid_set = valid_set.map(prep_eval, num_parallel_calls=AUTOTUNE)
    test_set = test_set.map(prep_eval, num_parallel_calls=AUTOTUNE)
    if use_cache:
        train_set = train_set.cache()
        valid_set = valid_set.cache()
        test_set = test_set.cache()
    train_set = train_set.prefetch(AUTOTUNE)
    valid_set = valid_set.prefetch(AUTOTUNE)
    test_set = test_set.prefetch(AUTOTUNE)

    return train_set, valid_set, test_set, class_names


class EpochTimer(tf.keras.callbacks.Callback):
    """Records wall-clock seconds per epoch."""
    def __init__(self):
        super().__init__()
        self.epoch_times = []
        self._t0 = None

    def on_epoch_begin(self, epoch, logs=None):
        self._t0 = time.time()

    def on_epoch_end(self, epoch, logs=None):
        dt = time.time() - self._t0
        self.epoch_times.append(dt)
        print(f"  [EpochTimer] epoch {epoch} took {dt:.1f}s", flush=True)


def get_sample_test_image_paths(n=100):
    """Deterministic sample of n test images spread across classes."""
    classes = sorted(os.listdir(TEST_DIR))
    all_paths = []
    for c in classes:
        d = os.path.join(TEST_DIR, c)
        for f in sorted(os.listdir(d)):
            all_paths.append(os.path.join(d, f))
    all_paths.sort()
    if len(all_paths) <= n:
        return all_paths
    step = len(all_paths) / n
    idx = [int(i * step) for i in range(n)]
    return [all_paths[i] for i in idx]


def measure_inference_latency(model, preprocess_input_fn, image_paths=None, n=100, warmup=10):
    """
    True single-image (batch=1) latency, ms/image. Same methodology for
    every model in this benchmark, including a re-measurement of the
    confirmed custom-CNN checkpoint, so the numbers are comparable.
    """
    if image_paths is None:
        image_paths = get_sample_test_image_paths(n)

    tensors = []
    for p in image_paths:
        img = tf.keras.utils.load_img(p, target_size=IMG_SIZE)
        arr = tf.keras.utils.img_to_array(img)
        arr = tf.expand_dims(arr, 0)
        arr = preprocess_input_fn(arr)
        tensors.append(arr)

    # warm-up (first-call / XLA compile cost excluded from the measurement)
    for t in tensors[:warmup]:
        _ = model(t, training=False)

    times_ms = []
    for t in tensors[warmup:]:
        t0 = time.time()
        _ = model(t, training=False)
        times_ms.append((time.time() - t0) * 1000.0)

    times_ms = np.array(times_ms)
    return {
        "n_measured": int(len(times_ms)),
        "n_warmup": int(warmup),
        "mean_ms": float(times_ms.mean()),
        "median_ms": float(np.median(times_ms)),
        "std_ms": float(times_ms.std()),
    }


def write_result(name, result_dict):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"{name}_result.json")
    with open(path, "w") as f:
        json.dump(result_dict, f, indent=2)
    print(f"Wrote {path}", flush=True)
    return path
