"""
Evaluate a saved checkpoint against test/ and report accuracy,
precision/recall/F1 (weighted), and a confusion-matrix summary.

Read-only: loads the model for inference only, never saves/overwrites it.

Usage:
    python3 evaluate.py                          # evaluates paper_model.keras
    python3 evaluate.py --model some_other.keras  # evaluates any other checkpoint

Environment: same fixed ROCm setup used throughout this project (no
HSA_OVERRIDE_GFX_VERSION, XLA JIT/autotune disabled, GPU memory growth
enabled) -- see README.md's "Environment" section for why.
"""
import argparse
import os
import warnings

warnings.filterwarnings('ignore')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TF_FORCE_GPU_ALLOW_GROWTH', 'true')
os.environ.setdefault('TF_XLA_FLAGS', '--tf_xla_auto_jit=0')

import numpy as np
import tensorflow as tf
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, confusion_matrix

REPO = os.path.dirname(os.path.abspath(__file__))
TEST_DIR = os.path.join(REPO, "test")
IMG_SIZE = (128, 128)
BATCH_SIZE = 256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(REPO, "paper_model.keras"),
                     help="Path to the .keras checkpoint to evaluate (default: paper_model.keras)")
    args = ap.parse_args()

    print(f"TensorFlow version: {tf.__version__}")
    gpus = tf.config.list_physical_devices('GPU')
    print(f"Physical GPUs: {gpus}")
    if not gpus:
        print("WARNING: no GPU detected, this will run on CPU and be much slower.")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(e)

    if not os.path.isdir(TEST_DIR):
        raise SystemExit(
            f"test/ not found at {TEST_DIR}. This repo does not ship the dataset -- "
            f"see README.md's 'Dataset' section for how to fetch it from Roboflow."
        )

    print(f"Loading (read-only): {args.model}")
    model = tf.keras.models.load_model(args.model, compile=False)
    print(f"Parameter count: {model.count_params():,}")

    test_set = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR, labels='inferred', label_mode='categorical',
        batch_size=BATCH_SIZE, image_size=IMG_SIZE, shuffle=False,
    )
    class_names = test_set.class_names
    normalization_layer = tf.keras.layers.Rescaling(1. / 255)
    test_set = test_set.map(lambda x, y: (normalization_layer(x), y))
    test_set = test_set.cache().prefetch(tf.data.AUTOTUNE)

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    loss, acc = model.evaluate(test_set, verbose=1)
    print(f"\nTest Loss: {loss:.4f}")
    print(f"Test Accuracy: {acc:.4f} ({acc * 100:.2f}%)")

    y_true, y_pred = [], []
    for xb, yb in test_set:
        preds = model.predict(xb, verbose=0)
        y_pred.extend(np.argmax(preds, axis=-1))
        y_true.extend(np.argmax(yb.numpy(), axis=-1))
    y_true, y_pred = np.array(y_true), np.array(y_pred)

    acc_check = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    print(f"\nWeighted Precision: {prec:.4f}")
    print(f"Weighted Recall:    {rec:.4f}")
    print(f"Weighted F1:        {f1:.4f}")
    print(f"(sklearn accuracy check: {acc_check:.4f}, should match Test Accuracy above)")

    cm = confusion_matrix(y_true, y_pred)
    n, total, diag = cm.shape[0], cm.sum(), np.trace(cm)
    print(f"\nConfusion matrix: {n}x{n}, total={total}, correct(diagonal)={diag}")


if __name__ == "__main__":
    main()
