import os

import numpy as np
import tensorflow as tf

from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    MaxPooling2D,
    BatchNormalization,
    Dropout,
    Flatten,
    Dense
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.datasets import mnist


MODEL_PATH = "models/trained_model.keras"


def load_mnist_data():

    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    # Normalize pixel values: 0-255 → 0-1
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    # Add channel dimension
    # (60000, 28, 28)
    #       ↓
    # (60000, 28, 28, 1)

    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    return x_train, y_train, x_test, y_test


def build_model():

    model = Sequential([

        Input(shape=(28, 28, 1)),

        # Feature extraction
        Conv2D(
            32,
            (3, 3),
            activation="relu",
            padding="same"
        ),

        BatchNormalization(),

        Conv2D(
            32,
            (3, 3),
            activation="relu",
            padding="same"
        ),

        MaxPooling2D(
            pool_size=(2, 2)
        ),

        Dropout(0.25),

        # More feature extraction
        Conv2D(
            64,
            (3, 3),
            activation="relu",
            padding="same"
        ),

        BatchNormalization(),

        Conv2D(
            64,
            (3, 3),
            activation="relu",
            padding="same"
        ),

        MaxPooling2D(
            pool_size=(2, 2)
        ),

        Dropout(0.25),

        # Convert feature maps into vector
        Flatten(),

        # Classification
        Dense(
            128,
            activation="relu"
        ),

        Dropout(0.5),

        # 10 digits: 0-9
        Dense(
            10,
            activation="softmax"
        )
    ])

    model.compile(
        optimizer=Adam(
            learning_rate=0.001
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def train_model():

    print("Loading MNIST dataset...")

    x_train, y_train, x_test, y_test = load_mnist_data()

    print("Training data:", x_train.shape)
    print("Testing data :", x_test.shape)

    model = build_model()

    model.summary()

    os.makedirs(
        "models",
        exist_ok=True
    )

    callbacks = [

        EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True
        ),

        ModelCheckpoint(
            MODEL_PATH,
            monitor="val_accuracy",
            save_best_only=True
        )
    ]

    print("\nStarting training...\n")

    history = model.fit(
        x_train,
        y_train,
        validation_split=0.1,
        epochs=10,
        batch_size=32,
        callbacks=callbacks
    )

    print("\nEvaluating model...\n")

    test_loss, test_accuracy = model.evaluate(
        x_test,
        y_test,
        verbose=0
    )

    print(
        f"Test Accuracy: {test_accuracy:.4f}"
    )

    print(
        f"Test Loss: {test_loss:.4f}"
    )

    print(
        f"\nModel saved at: {MODEL_PATH}"
    )

    return model, history


if __name__ == "__main__":
    train_model()