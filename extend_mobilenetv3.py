"""
Continues training mobilenetv3_baseline.keras for more epochs, since the
original phase-2 run hit its epoch ceiling (35 total) without EarlyStopping
ever triggering -- val_accuracy was still climbing. Same phase-2 config
(unfrozen last 20 backbone layers, Adam lr=1e-5, EarlyStopping/
ReduceLROnPlateau) so it can genuinely stop on its own this time.

Does NOT touch mobilenetv3_baseline.keras or bench_results/mobilenetv3_result.json
-- saves to mobilenetv3_baseline_extended.keras and
bench_results/mobilenetv3_extended_result.json. A separate promotion step
(promote_if_better.py) compares the two test accuracies afterward and only
then decides whether to replace mobilenetv3_baseline.keras.
"""
import os
import bench_common as bc  # noqa: F401 -- must import first, sets ROCm env vars
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, CSVLogger

NAME = "mobilenetv3_extended"
BATCH_SIZE = 256
SOURCE_MODEL_PATH = "mobilenetv3_baseline.keras"
EXTENDED_MODEL_PATH = "mobilenetv3_baseline_extended.keras"
EXTRA_EPOCHS = 40


def main():
    bc.setup_gpu()

    print(f"Loading {SOURCE_MODEL_PATH} to continue training...", flush=True)
    model = tf.keras.models.load_model(SOURCE_MODEL_PATH, compile=False)
    print(f"Total params: {model.count_params():,}", flush=True)
    trainable = sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)
    print(f"Trainable params (should match phase-2 unfrozen state): {trainable:,}", flush=True)

    model.compile(optimizer=Adam(learning_rate=1e-5),
                  loss='categorical_crossentropy', metrics=['accuracy'])

    print("Building datasets (batch=%d, identical pipeline, cache disabled -- "
          "running concurrently alongside the ResNet50 full run, avoiding a "
          "combined-RAM OOM risk from both processes caching the full train "
          "set in memory at once)..." % BATCH_SIZE, flush=True)
    train_set, valid_set, test_set, class_names = bc.build_datasets(
        BATCH_SIZE, preprocess_input, use_cache=False)

    os.makedirs(bc.RESULTS_DIR, exist_ok=True)
    timer = bc.EpochTimer()
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7, verbose=1),
        ModelCheckpoint(EXTENDED_MODEL_PATH, monitor='val_accuracy', save_best_only=True, verbose=1),
        CSVLogger(os.path.join(bc.RESULTS_DIR, f"{NAME}_training_log.csv"), append=False),
        timer,
    ]

    print(f"=== EXTENDED PHASE 2: up to {EXTRA_EPOCHS} more epochs ===", flush=True)
    model.fit(train_set, validation_data=valid_set, epochs=EXTRA_EPOCHS,
              callbacks=callbacks, verbose=2)

    if not os.path.exists(EXTENDED_MODEL_PATH):
        model.save(EXTENDED_MODEL_PATH)

    print("Evaluating on test/ ...", flush=True)
    loss, acc = model.evaluate(test_set, verbose=1)
    print(f"Test accuracy: {acc:.4f} ({acc*100:.2f}%)", flush=True)

    print("Measuring single-image inference latency (100-image average)...", flush=True)
    latency = bc.measure_inference_latency(model, preprocess_input)
    print(f"Inference latency: {latency['mean_ms']:.2f}ms/image (median {latency['median_ms']:.2f}ms)", flush=True)

    result = {
        "model_name": "MobileNetV3Small (extended)",
        "model_path": EXTENDED_MODEL_PATH,
        "source_model_path": SOURCE_MODEL_PATH,
        "params_total": model.count_params(),
        "batch_size": BATCH_SIZE,
        "extra_epoch_times_s": timer.epoch_times,
        "avg_epoch_time_s": sum(timer.epoch_times) / len(timer.epoch_times),
        "n_extra_epochs_run": len(timer.epoch_times),
        "test_loss": float(loss),
        "test_accuracy": float(acc),
        "inference_latency": latency,
    }
    bc.write_result(NAME, result)


if __name__ == "__main__":
    main()
