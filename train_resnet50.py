"""
ResNet50 baseline (REVIEWER_CHANGES.md item 2): ImageNet-pretrained,
transfer learning -- frozen base + trained head (phase 1), then selective
unfreeze of the last few backbone layers at a much lower LR (phase 2).

Using ResNet50, not EfficientNetB0 -- EfficientNetB0's ImageNet weight
loading is broken in this environment (Keras 3.11.1 / this TF build):
shape mismatch in stem_conv, reproducible even at the standard 224x224
input, confirmed during planning.

Saves to resnet50_baseline.keras -- never touches best_model.keras,
final_model.keras, or any other existing checkpoint.

Usage:
  python3 train_resnet50.py --probe-only     # time 1 epoch of phase 1, exit
  python3 train_resnet50.py                  # full phase 1 + phase 2 run
"""
import argparse
import bench_common as bc  # noqa: F401 -- must import first, sets ROCm env vars
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras import layers, Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, CSVLogger

NAME = "resnet50"
BATCH_SIZE = 256
FINAL_MODEL_PATH = "resnet50_baseline.keras"


def build_model(num_classes):
    base = ResNet50(include_top=False, weights='imagenet',
                     input_shape=(128, 128, 3), pooling='avg')
    base.trainable = False
    x = base.output
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(num_classes, activation='softmax', dtype='float32')(x)
    model = Model(base.input, out)
    return model, base


def unfreeze_last_n(base, n):
    base.trainable = True
    freeze_until = len(base.layers) - n
    for i, layer in enumerate(base.layers):
        if i < freeze_until:
            layer.trainable = False
        elif isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-only", action="store_true",
                     help="Time exactly 1 epoch of phase 1 and exit. No model saved.")
    args = ap.parse_args()

    bc.setup_gpu()

    print("Building datasets (batch=%d, augmentation identical to Pipeline B)..." % BATCH_SIZE, flush=True)
    train_set, valid_set, test_set, class_names = bc.build_datasets(BATCH_SIZE, preprocess_input)
    num_classes = len(class_names)
    print(f"Classes: {num_classes}", flush=True)

    print("Building ResNet50 (frozen base + head)...", flush=True)
    model, base = build_model(num_classes)
    print(f"Total params: {model.count_params():,}  "
          f"(backbone: {base.count_params():,})", flush=True)

    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss='categorical_crossentropy', metrics=['accuracy'])

    timer = bc.EpochTimer()

    if args.probe_only:
        print("=== PROBE MODE: 1 epoch of phase 1 only, no save ===", flush=True)
        model.fit(train_set, validation_data=valid_set, epochs=1, callbacks=[timer], verbose=2)
        t = timer.epoch_times[0]
        print(f"\nMeasured phase-1 epoch time: {t:.1f}s", flush=True)
        print(f"Projected phase 1 (up to 15 epochs): ~{t*15/60:.1f} min "
              f"(early stopping will likely cut this shorter)", flush=True)
        print(f"Projected phase 2 (up to 20 epochs, conservative lower-bound "
              f"using phase-1 per-epoch time -- unfrozen layers will likely "
              f"be somewhat slower): ~{t*20/60:.1f} min", flush=True)
        print(f"Rough total ceiling: ~{t*35/60:.1f} min", flush=True)
        return

    import os
    os.makedirs(bc.RESULTS_DIR, exist_ok=True)

    print("=== PHASE 1: frozen base, train head ===", flush=True)
    phase1_callbacks = [
        EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True, verbose=1),
        timer,
    ]
    model.fit(train_set, validation_data=valid_set, epochs=15,
              callbacks=phase1_callbacks, verbose=2)

    print("=== PHASE 2: unfreeze last %d backbone layers, fine-tune ===" % bc.UNFREEZE_LAST_N, flush=True)
    unfreeze_last_n(base, bc.UNFREEZE_LAST_N)
    model.compile(optimizer=Adam(learning_rate=1e-5),
                  loss='categorical_crossentropy', metrics=['accuracy'])
    print(f"Trainable params after unfreeze: "
          f"{sum(tf.keras.backend.count_params(w) for w in model.trainable_weights):,}", flush=True)

    timer2 = bc.EpochTimer()
    phase2_callbacks = [
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7, verbose=1),
        ModelCheckpoint(FINAL_MODEL_PATH, monitor='val_accuracy', save_best_only=True, verbose=1),
        CSVLogger(os.path.join(bc.RESULTS_DIR, f"{NAME}_training_log.csv"), append=False),
        timer2,
    ]
    model.fit(train_set, validation_data=valid_set, epochs=20,
              callbacks=phase2_callbacks, verbose=2)

    if not os.path.exists(FINAL_MODEL_PATH):
        model.save(FINAL_MODEL_PATH)

    print("Evaluating on test/ ...", flush=True)
    loss, acc = model.evaluate(test_set, verbose=1)
    print(f"Test accuracy: {acc:.4f} ({acc*100:.2f}%)", flush=True)

    print("Measuring single-image inference latency (100-image average)...", flush=True)
    latency = bc.measure_inference_latency(model, preprocess_input)
    print(f"Inference latency: {latency['mean_ms']:.2f}ms/image (median {latency['median_ms']:.2f}ms)", flush=True)

    result = {
        "model_name": "ResNet50",
        "model_path": FINAL_MODEL_PATH,
        "params_total": model.count_params(),
        "params_backbone": base.count_params(),
        "batch_size": BATCH_SIZE,
        "phase1_epoch_times_s": timer.epoch_times,
        "phase2_epoch_times_s": timer2.epoch_times,
        "avg_epoch_time_s": sum(timer.epoch_times + timer2.epoch_times) / len(timer.epoch_times + timer2.epoch_times),
        "test_loss": float(loss),
        "test_accuracy": float(acc),
        "inference_latency": latency,
    }
    bc.write_result(NAME, result)


if __name__ == "__main__":
    main()
