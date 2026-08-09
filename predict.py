import os
import numpy as np
from tensorflow.keras.models import load_model

from src.preprocess import preprocess_image


MODEL_PATH = "models/trained_model.keras"
IMAGE_PATH = "images/sample_digit3.png"


def main():

    print("--------------------------------")
    print("Handwritten Character Recognition")
    print("--------------------------------")

    # Check model
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    # Check image
    if not os.path.exists(IMAGE_PATH):
        raise FileNotFoundError(
            f"Image not found: {IMAGE_PATH}"
        )

    # Load trained model
    model = load_model(
        MODEL_PATH
    )

    print("\nModel loaded successfully.")

    # Preprocess custom image
    image = preprocess_image(
        IMAGE_PATH
    )

    print(
        "Input shape:",
        image.shape
    )

    # Prediction
    probabilities = model.predict(
        image,
        verbose=0
    )[0]

    # Predicted class
    predicted_digit = int(
        np.argmax(probabilities)
    )

    # Confidence
    confidence = float(
        np.max(probabilities)
    )

    print("\n--------------------------------")
    print("Prediction Result")
    print("--------------------------------")

    print(
        f"Predicted Digit : {predicted_digit}"
    )

    print(
        f"Confidence      : {confidence:.2%}"
    )

    # Show all probabilities
    print("\nClass Probabilities")
    print("--------------------------------")

    for digit, probability in enumerate(
        probabilities
    ):
        print(
            f"Digit {digit}: "
            f"{probability:.2%}"
        )

    print("--------------------------------")


if __name__ == "__main__":
    main()