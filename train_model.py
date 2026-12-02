"""Train the CNN using the GTSRB training directory.

Expected layout:
    data/Train/0/*.png
    data/Train/1/*.png
    ...
    data/Train/42/*.png

The folder names are numeric GTSRB class IDs (0 through 42).
"""
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

DATA_DIR = Path("data/Train")
MODEL_DIR = Path("models")
IMAGE_SIZE = (30, 30)
NUM_CLASSES = 43

def load_dataset():
    images, labels = [], []
    for class_id in range(NUM_CLASSES):
        folder = DATA_DIR / str(class_id)
        if not folder.exists():
            raise FileNotFoundError(f"Missing class folder: {folder}")
        for file in folder.iterdir():
            if file.suffix.lower() not in {".png", ".jpg", ".jpeg", ".ppm", ".bmp"}:
                continue
            try:
                image = Image.open(file).convert("RGB").resize(IMAGE_SIZE)
                images.append(np.asarray(image, dtype=np.float32))
                labels.append(class_id)
            except Exception as error:
                print(f"Skipping {file}: {error}")
    if not images:
        raise RuntimeError(f"No images found under {DATA_DIR.resolve()}")
    x = np.asarray(images, dtype=np.float32)
    y = to_categorical(np.asarray(labels), NUM_CLASSES)
    return train_test_split(x, y, test_size=0.2, random_state=42, stratify=np.argmax(y, axis=1))

def build_model():
    # CNN structure follows the 30x30 RGB, 43-class approach described in the project report.
    model = Sequential([
        Conv2D(32, (5, 5), activation="relu", input_shape=(30, 30, 3)),
        Conv2D(32, (5, 5), activation="relu"),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),
        Conv2D(64, (3, 3), activation="relu"),
        Conv2D(64, (3, 3), activation="relu"),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),
        Flatten(),
        Dense(128, activation="relu"),
        Dropout(0.5),
        Dense(NUM_CLASSES, activation="softmax")
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model

if __name__ == "__main__":
    MODEL_DIR.mkdir(exist_ok=True)
    x_train, x_test, y_train, y_test = load_dataset()
    model = build_model()
    callbacks = [EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True)]
    model.fit(x_train, y_train, batch_size=32, epochs=20,
              validation_data=(x_test, y_test), callbacks=callbacks)
    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test accuracy: {accuracy:.4f}")
    model.save(MODEL_DIR / "traffic_sign.keras")
    print(f"Saved model to {MODEL_DIR / 'traffic_sign.keras'}")
