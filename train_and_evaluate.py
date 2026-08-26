"""
Training and evaluation script for the multi-crop leaf disease CNN
(apple/corn/grape/tomato, 22 classes, PlantVillage split).

Converted verbatim from `training_notebook.ipynb` (recovered original
notebook, 2026-08-22; filename cleaned up for public release, originally
`final 1 1.ipynb`) so the training/evaluation logic has a version-controllable
source of truth. Cell boundaries from the notebook are preserved as
comments below for traceability.

This is Pipeline B: GlobalAveragePooling2D-based architecture (729,910
params), batch size 256, with augmentation. It produces final_model.keras
/ interrupted_model.keras / emergency_save.keras / the checkpoints/ and
logs/ directories, and training_log.csv.

NOTE ON ENVIRONMENT: HSA_OVERRIDE_GFX_VERSION is intentionally NOT set.
gfx1101 (RX 7800 XT) is natively supported on ROCm 7.2.4, and forcing it
to identify as gfx1100 (an earlier version of this script did that) is
suspected to have caused a driver-level GPU hang (unkillable D-state
process, stuck in the kernel's ttm_global_swapout path) during a
diagnostic run. TF_XLA_FLAGS disables XLA JIT/autotuning, which also
appeared to be involved in that hang.

This script has not been executed. Run it manually and confirm before
treating its output as canonical.
"""

# --- cell 0: Imports ---
import os
import warnings
warnings.filterwarnings('ignore')

# Set before importing TensorFlow so they take effect at init time.
# NOTE: HSA_OVERRIDE_GFX_VERSION intentionally NOT set - gfx1101 (7800 XT) is
# natively supported on ROCm 7.2.4, and forcing it to identify as gfx1100 was
# the likely cause of the earlier driver-level GPU hang.
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
os.environ['TF_XLA_FLAGS'] = '--tf_xla_auto_jit=0'  # disable XLA JIT/autotuning entirely

import tensorflow as tf
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import numpy as np
import json
import cv2
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.layers import Dense, Conv2D, MaxPool2D, Flatten, Dropout, BatchNormalization, GlobalAveragePooling2D
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint


def main():
    # --- cell 1: GPU Environment Setup (fixed: no HSA override, XLA autotune disabled) ---
    print("Setting up ROCm environment for AMD 7800XT...")
    tf.keras.mixed_precision.set_global_policy('float32')
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"Found {len(gpus)} GPU(s)")
        except RuntimeError as e:
            print(e)
    print(f"TensorFlow version: {tf.__version__}")
    print(f"GPU Available: {len(tf.config.list_physical_devices('GPU'))} device(s)")

    # --- cell 2: Optimized Data Loading (UNCHANGED) ---
    print("Loading datasets with optimizations...")
    BATCH_SIZE = 256
    AUTOTUNE = tf.data.AUTOTUNE
    training_set = tf.keras.utils.image_dataset_from_directory(
        'train',
        labels='inferred',
        label_mode='categorical',
        batch_size=BATCH_SIZE,
        image_size=(128, 128),
        shuffle=True,
        seed=42
    )
    validation_set = tf.keras.utils.image_dataset_from_directory(
        'valid',
        labels='inferred',
        label_mode='categorical',
        batch_size=BATCH_SIZE,
        image_size=(128, 128),
        shuffle=False,
        seed=42
    )
    class_names = training_set.class_names
    num_classes = len(class_names)
    print(f"Number of classes: {num_classes}")
    print(f"Classes: {class_names[:5]}...")

    # --- cell 3: Data Preprocessing and Augmentation (UNCHANGED) ---
    normalization_layer = tf.keras.layers.Rescaling(1./255)
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom(0.1),
        tf.keras.layers.RandomContrast(0.1),
    ])

    def preprocess_training(image, label):
        image = normalization_layer(image)
        image = data_augmentation(image, training=True)
        return image, label

    def preprocess_validation(image, label):
        image = normalization_layer(image)
        return image, label

    training_set_p = training_set.map(preprocess_training, num_parallel_calls=AUTOTUNE)
    validation_set_p = validation_set.map(preprocess_validation, num_parallel_calls=AUTOTUNE)
    training_set_p = training_set_p.cache().prefetch(buffer_size=AUTOTUNE)
    validation_set_p = validation_set_p.cache().prefetch(buffer_size=AUTOTUNE)
    print("Data pipeline optimized")

    # --- cell 4: Build Optimized Model (UNCHANGED) ---
    print("Building optimized model...")
    model = Sequential()
    model.add(Conv2D(32, 3, padding='same', activation='relu', input_shape=(128, 128, 3)))
    model.add(BatchNormalization())
    model.add(Conv2D(32, 3, activation='relu'))
    model.add(BatchNormalization())
    model.add(MaxPool2D(2))
    model.add(Dropout(0.25))
    model.add(Conv2D(64, 3, padding='same', activation='relu'))
    model.add(BatchNormalization())
    model.add(Conv2D(64, 3, activation='relu'))
    model.add(BatchNormalization())
    model.add(MaxPool2D(2))
    model.add(Dropout(0.25))
    model.add(Conv2D(128, 3, padding='same', activation='relu'))
    model.add(BatchNormalization())
    model.add(Conv2D(128, 3, activation='relu'))
    model.add(BatchNormalization())
    model.add(MaxPool2D(2))
    model.add(Dropout(0.3))
    model.add(Conv2D(256, 3, padding='same', activation='relu'))
    model.add(BatchNormalization())
    model.add(MaxPool2D(2))
    model.add(Dropout(0.4))
    model.add(GlobalAveragePooling2D())
    model.add(Dense(512, activation='relu'))
    model.add(BatchNormalization())
    model.add(Dropout(0.5))
    model.add(Dense(num_classes, activation='softmax', dtype='float32'))
    print("Model architecture complete")
    model.summary()

    # --- cell 5: Compile Model (UNCHANGED) ---
    initial_learning_rate = 0.001
    model.compile(
        optimizer=Adam(learning_rate=initial_learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    print("Model compiled")

    # --- cell 6: Setup Callbacks (UNCHANGED) ---
    import datetime
    os.makedirs('checkpoints', exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7, verbose=1),
        ModelCheckpoint(filepath='checkpoints/best_model_epoch{epoch:02d}_valacc{val_accuracy:.4f}.keras', monitor='val_accuracy', save_best_only=True, verbose=1),
        ModelCheckpoint(filepath='checkpoints/checkpoint_epoch{epoch:02d}.keras', save_freq=5 * len(training_set), verbose=0),
        tf.keras.callbacks.TensorBoard(log_dir=f'logs/{datetime.datetime.now().strftime("%Y%m%d-%H%M%S")}', histogram_freq=1, write_graph=False, update_freq='epoch'),
        tf.keras.callbacks.CSVLogger('training_log.csv', append=True)
    ]

    # --- cell 7: Start Training (UNCHANGED) ---
    print("=" * 50)
    print("STARTING TRAINING")
    print("=" * 50)
    print(f"Total training samples: ~{len(training_set) * BATCH_SIZE}")
    print(f"Total validation samples: ~{len(validation_set) * BATCH_SIZE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Initial learning rate: {initial_learning_rate}")
    print("=" * 50)
    try:
        history = model.fit(
            training_set_p,
            validation_data=validation_set_p,
            epochs=50,
            callbacks=callbacks,
            verbose=2
        )
        model.save('final_model.keras')
        print("\nTraining completed successfully!")
        print("Final model saved to: final_model.keras")
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
        model.save('interrupted_model.keras')
        print("Model saved to: interrupted_model.keras")
    except Exception as e:
        print(f"\n\nError during training: {e}")
        model.save('emergency_save.keras')
        print("Emergency save to: emergency_save.keras")
        raise

    # --- cell 8: Plot Training History (UNCHANGED) ---
    def plot_training_history():
        df = pd.read_csv('training_log.csv')
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        ax1.plot(df['epoch'], df['accuracy'], label='Training', linewidth=2)
        ax1.plot(df['epoch'], df['val_accuracy'], label='Validation', linewidth=2)
        ax1.set_xlabel('Epoch'); ax1.set_ylabel('Accuracy'); ax1.set_title('Model Accuracy'); ax1.legend(); ax1.grid(True, alpha=0.3)
        ax2.plot(df['epoch'], df['loss'], label='Training', linewidth=2)
        ax2.plot(df['epoch'], df['val_loss'], label='Validation', linewidth=2)
        ax2.set_xlabel('Epoch'); ax2.set_ylabel('Loss'); ax2.set_title('Model Loss'); ax2.legend(); ax2.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=100)
        plt.show()
        final_epoch = df.iloc[-1]
        print("\n" + "=" * 50 + "\nFINAL METRICS\n" + "=" * 50)
        print(f"Final Training Accuracy: {final_epoch['accuracy']:.4f}")
        print(f"Final Validation Accuracy: {final_epoch['val_accuracy']:.4f}")
        print(f"Final Training Loss: {final_epoch['loss']:.4f}")
        print(f"Final Validation Validation Loss: {final_epoch['val_loss']:.4f}")

    # --- cell 9: Load Final Model (UNCHANGED) ---
    print("Loading final model for evaluation...")
    try:
        loaded_model = tf.keras.models.load_model('final_model.keras')
        print("Model loaded successfully!")
        loaded_model.summary()
    except Exception as e:
        loaded_model = None
        print(f"Error loading model: {e}")
        print("Please ensure training was completed and 'final_model.keras' exists.")

    # --- cell 10: Advanced Prediction with "Unrecognized" Feature (UNCHANGED) ---
    def calculate_entropy(predictions):
        epsilon = 1e-8
        predictions = np.clip(predictions, epsilon, 1.0)
        entropy = -np.sum(predictions * np.log(predictions), axis=-1)
        return entropy

    def predict_with_ood_detection(model, image_path, class_names,
                                    confidence_threshold=0.9,
                                    entropy_threshold=2.5,
                                    show_plot=True):
        try:
            img = cv2.imread(image_path)
            if img is None:
                print(f"Error: Could not load image from {image_path}")
                return None
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            image = tf.keras.preprocessing.image.load_img(image_path, target_size=(128, 128))
            input_arr = tf.keras.preprocessing.image.img_to_array(image) / 255.0
            input_arr = np.array([input_arr])
            predictions = model.predict(input_arr, verbose=0)
            max_confidence = np.max(predictions)
            predicted_class_idx = np.argmax(predictions)
            entropy = calculate_entropy(predictions)[0]
            top_3_indices = np.argsort(predictions[0])[-3:][::-1]
            top_3_probs = predictions[0][top_3_indices]
            confidence_gap = top_3_probs[0] - top_3_probs[1]
            is_confident = max_confidence >= confidence_threshold
            is_certain = entropy <= entropy_threshold
            is_clear_winner = confidence_gap > 0.2
            if is_confident and is_certain and is_clear_winner:
                prediction_result = class_names[predicted_class_idx]
                status = "RECOGNIZED"
                color = 'green'
            else:
                prediction_result = "NOT RECOGNIZED"
                status = "OUT-OF-DISTRIBUTION"
                color = 'red'
            if show_plot:
                fig = plt.figure(figsize=(12, 5))
                ax1 = plt.subplot(1, 2, 1)
                ax1.imshow(img_rgb)
                ax1.set_title("Input Image", fontsize=12, fontweight='bold')
                ax1.axis('off')
                ax2 = plt.subplot(1, 2, 2)
                top_3_names = [class_names[i] for i in top_3_indices]
                bars = ax2.barh(range(3), top_3_probs, color='lightblue')
                bars[0].set_color(color)
                ax2.set_yticks(range(3)); ax2.set_yticklabels(top_3_names)
                ax2.set_xlabel('Confidence'); ax2.set_title('Top 3 Predictions'); ax2.set_xlim([0, 1])
                for i, (bar, prob) in enumerate(zip(bars, top_3_probs)):
                    ax2.text(prob + 0.02, i, f'{prob:.3f}', va='center')
                plt.suptitle(f"Prediction: {prediction_result} ({status})", fontsize=16, fontweight='bold', color=color)
                plt.tight_layout(rect=[0, 0, 1, 0.96])
                plt.show()
            return {'prediction': prediction_result, 'status': status, 'confidence': float(max_confidence)}
        except Exception as e:
            print(f"Error in prediction: {str(e)}")
            return None

    # --- cell 11: single demo prediction (path relative to repo root) ---
    image_path = 'test/Grape___Leaf_blight_(Isariopsis_Leaf_Spot)/1ff7813b-922e-4ef4-988a-85b3f0c76759___FAM_L-Blight-4891_JPG.rf.eaf01e777f36cc5dc481e43468a9e1fe.jpg'
    if loaded_model is not None and os.path.exists(image_path):
        predict_with_ood_detection(loaded_model, image_path, class_names)
    else:
        print(f"Path not found: {image_path}")

    # --- cell 12: MODIFIED - FINAL EVALUATION ON THE TRUE TEST SET ---
    print("Loading the unseen test set for final, unbiased evaluation...")
    try:
        test_set = tf.keras.utils.image_dataset_from_directory(
            'test',
            labels='inferred',
            label_mode='categorical',
            batch_size=BATCH_SIZE,
            image_size=(128, 128),
            shuffle=False
        )
        test_set = test_set.map(preprocess_validation, num_parallel_calls=AUTOTUNE)
        test_set = test_set.cache().prefetch(buffer_size=AUTOTUNE)
        print("Test set loaded and preprocessed.")
        print("\nEvaluating model performance on the unseen TEST set...")
        loss, accuracy = loaded_model.evaluate(test_set, verbose=1)
        print("\n" + "=" * 50)
        print("FINAL UNBIASED PERFORMANCE")
        print("=" * 50)
        print(f"Test Loss: {loss:.4f}")
        print(f"Test Accuracy: {accuracy:.4f} ({accuracy:.2%})")
        print("=" * 50)
        print("\nGenerating confusion matrix from the TEST set...")
        y_pred = []
        y_true = []
        for image_batch, label_batch in test_set:
            y_true.extend(np.argmax(label_batch, axis=-1))
            preds = loaded_model.predict(image_batch, verbose=0)
            y_pred.extend(np.argmax(preds, axis=-1))
        print("Predictions gathered from the test set.")
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(12, 12))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix (on Test Set)', fontsize=16)
        plt.ylabel('Actual Label'); plt.xlabel('Predicted Label')
        plt.xticks(rotation=90); plt.yticks(rotation=0)
        plt.tight_layout()
        plt.show()
    except FileNotFoundError:
        print("\nERROR: 'test' directory not found.")
        print("Please make sure you have a folder named 'test' with your testing images.")
    except Exception as e:
        print(f"\nAn error occurred during test set evaluation: {e}")


if __name__ == '__main__':
    main()
