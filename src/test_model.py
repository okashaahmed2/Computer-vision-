import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.datasets import mnist


MODEL_PATH = "models/trained_model.keras"


def main():

    print("--------------------------------")
    print("Testing Trained CNN Model")
    print("--------------------------------")

    # Load trained model
    model = load_model(
        MODEL_PATH
    )

    print("\nLoading MNIST test dataset...")

    # Load MNIST
    (_, _), (x_test, y_test) = mnist.load_data()

    # Normalize
    x_test = (
        x_test.astype("float32") / 255.0
    )

    # Add channel dimension
    x_test = np.expand_dims(
        x_test,
        axis=-1
    )

    print(
        "Test data shape:",
        x_test.shape
    )

    # Evaluate model
    loss, accuracy = model.evaluate(
        x_test,
        y_test,
        verbose=0
    )

    print("\n--------------------------------")
    print(
        f"Test Loss     : {loss:.4f}"
    )
    print(
        f"Test Accuracy : {accuracy:.2%}"
    )
    print("--------------------------------")

    # Test a few individual predictions
    print("\nSample Predictions:")
    print("--------------------------------")

    predictions = model.predict(
        x_test[:10],
        verbose=0
    )

    for i in range(10):

        predicted_digit = np.argmax(
            predictions[i]
        )

        confidence = np.max(
            predictions[i]
        )

        actual_digit = y_test[i]

        print(
            f"Actual: {actual_digit} | "
            f"Predicted: {predicted_digit} | "
            f"Confidence: {confidence:.2%}"
        )


if __name__ == "__main__":
    main()