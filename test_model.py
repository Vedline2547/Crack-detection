
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score
)
from sklearn.model_selection import train_test_split

DATASET_DIR = Path("archive")
MODEL_PATH = "crack_mobilenet_final.keras"

IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32
SEED = 42

class_names = ["Negative", "Positive"]

# LOAD MODEL
model = tf.keras.models.load_model(MODEL_PATH)

print("\nModel loaded successfully.")

# COLLECT IMAGE PATHS
file_paths = []
labels = []

for label, class_name in enumerate(class_names):
    folder = DATASET_DIR / class_name

    for file in folder.iterdir():
        if file.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]:
            file_paths.append(str(file))
            labels.append(label)

# USE THE SAME SPLIT AS TRAINING
_, X_test, _, y_test = train_test_split(
    file_paths,
    labels,
    test_size=0.2,
    random_state=SEED,
    stratify=labels
)

print("Test images:", len(X_test))

# LOAD AND PREPROCESS IMAGES
def load_image(path, label):
    image = tf.io.read_file(path)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(
        image,
        (IMG_HEIGHT, IMG_WIDTH)
    )

    return image, label

test_dataset = tf.data.Dataset.from_tensor_slices(
    (X_test, y_test)
)

test_dataset = (
    test_dataset
    .map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

# MODEL PREDICTIONS
y_probabilities = model.predict(test_dataset)

y_pred = np.argmax(y_probabilities, axis=1)

y_true = np.array(y_test)

# EVALUATION
accuracy = accuracy_score(y_true, y_pred)

print("\n========== MODEL PERFORMANCE ==========")

print(f"\nTest Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")

print(
    classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4,
        zero_division=0
    )
)

# CONFUSION MATRIX
cm = confusion_matrix(y_true, y_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(cmap="Blues", values_format="d")

plt.title("Concrete Crack Detection - Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

# TEST INDIVIDUAL PREDICTIONS
print("\n========== SAMPLE PREDICTIONS ==========")

for i in range(min(10, len(X_test))):

    image = tf.io.read_file(X_test[i])

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image = tf.image.resize(
        image,
        (IMG_HEIGHT, IMG_WIDTH)
    )

    image = tf.expand_dims(image, axis=0)

    prediction = model.predict(image, verbose=0)[0]

    predicted_class = class_names[np.argmax(prediction)]

    confidence = np.max(prediction) * 100

    actual_class = class_names[y_true[i]]

    result = "CORRECT" if predicted_class == actual_class else "WRONG"

    print(f"\nImage: {Path(X_test[i]).name}")
    print(f"Actual: {actual_class}")
    print(f"Predicted: {predicted_class}")
    print(f"Confidence: {confidence:.2f}%")
    print(f"Result: {result}")

print("\nTesting completed.")
