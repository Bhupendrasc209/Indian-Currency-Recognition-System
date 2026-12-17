# =====================================================
# INDIAN CURRENCY RECOGNITION SYSTEM
# COMPLETE MODEL EVALUATION
# =====================================================

# 1. IMPORT LIBRARIES

import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)


# =====================================================
# 2. PROJECT PATHS AND CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "Datasets"

MODEL_PATH = BASE_DIR / "models" / "currency_model.keras"

IMG_SIZE = (224, 224)

BATCH_SIZE = 32


# =====================================================
# 3. CHECK FILES
# =====================================================

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset folder not found: {DATASET_PATH}"
    )

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )


print("\nDataset path verified.")
print("Model path verified.")


# =====================================================
# 4. LOAD COMPLETE DATASET
# =====================================================

print("\nLoading complete dataset...")

dataset = tf.keras.utils.image_dataset_from_directory(

    DATASET_PATH,

    image_size=IMG_SIZE,

    batch_size=BATCH_SIZE,

    label_mode="categorical",

    shuffle=False

)

# Get class names

class_names = dataset.class_names

NUM_CLASSES = len(class_names)

print("\nDataset loaded successfully.")

print("Total currency classes:", NUM_CLASSES)

print("Classes:", class_names)


# =====================================================
# 5. LOAD TRAINED MODEL
# =====================================================

print("\nLoading trained model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model loaded successfully!")


# Check output classes

if model.output_shape[-1] != NUM_CLASSES:

    raise ValueError(
        "Model output classes do not match dataset classes."
    )


# =====================================================
# 6. EXTRACT ACTUAL LABELS
# =====================================================

print("\nExtracting actual labels...")

y_true = np.concatenate([

    np.argmax(labels.numpy(), axis=1)

    for images, labels in dataset

])

print("Actual labels extracted.")


# =====================================================
# 7. PREDICT ALL CURRENCY IMAGES
# =====================================================

print("\nPredicting currency images...")

predictions = model.predict(

    dataset,

    verbose=1

)

y_pred = np.argmax(predictions, axis=1)

print("Predictions completed!")


# =====================================================
# 8. CHECK CLASS-WISE IMAGE COUNTS
# =====================================================

print("\n========== CLASS-WISE IMAGE COUNTS ==========")

for i, name in enumerate(class_names):

    actual_count = np.sum(y_true == i)

    predicted_count = np.sum(y_pred == i)

    print(
        f"{name}: Actual={actual_count}, "
        f"Predicted={predicted_count}"
    )


# =====================================================
# 9. CALCULATE ACCURACY
# =====================================================

accuracy = accuracy_score(y_true, y_pred) * 100

print("\n====================================")

print(f"OVERALL ACCURACY: {accuracy:.2f}%")

print("====================================")


# =====================================================
# 10. GENERATE CONFUSION MATRIX
# =====================================================

cm = confusion_matrix(

    y_true,

    y_pred,

    labels=range(NUM_CLASSES)

)


plt.figure(figsize=(13, 10))

plt.imshow(cm, interpolation="nearest", cmap="Blues")

plt.title("Indian Currency Recognition - Confusion Matrix")

plt.colorbar()

plt.xticks(
    range(NUM_CLASSES),
    class_names,
    rotation=45,
    ha="right"
)

plt.yticks(
    range(NUM_CLASSES),
    class_names
)

plt.xlabel("Predicted Currency")

plt.ylabel("Actual Currency")


# Display values

for i in range(NUM_CLASSES):

    for j in range(NUM_CLASSES):

        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )


plt.tight_layout()

plt.savefig(
    BASE_DIR / "confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# =====================================================
# 11. CLASSIFICATION REPORT
# =====================================================

print("\n========== CLASSIFICATION REPORT ==========\n")

report = classification_report(

    y_true,

    y_pred,

    labels=range(NUM_CLASSES),

    target_names=class_names,

    zero_division=0

)

print(report)


# =====================================================
# 12. SAVE RESULTS
# =====================================================

report_path = BASE_DIR / "classification_report.txt"

with open(report_path, "w", encoding="utf-8") as file:

    file.write("INDIAN CURRENCY RECOGNITION SYSTEM\n")

    file.write("MODEL EVALUATION RESULTS\n\n")

    file.write(f"Overall Accuracy: {accuracy:.2f}%\n\n")

    file.write(report)


# =====================================================
# 13. SAVE CONFUSION MATRIX DATA
# =====================================================

df = pd.DataFrame(

    cm,

    index=class_names,

    columns=class_names

)

df.to_csv(
    BASE_DIR / "confusion_matrix.csv"
)


# =====================================================
# 14. FINAL RESULT
# =====================================================

print("\n====================================")

print("MODEL EVALUATION COMPLETED")

print("====================================")

print(f"Accuracy: {accuracy:.2f}%")

print("\nGenerated files:")

print("1. confusion_matrix.png")

print("2. classification_report.txt")

print("3. confusion_matrix.csv")

print("\n====================================")