import cv2
import numpy as np


def preprocess_image(image_path):

    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    # -----------------------------
    # 1. Grayscale
    # -----------------------------

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # Remove tiny noise
    gray = cv2.GaussianBlur(
        gray,
        (3, 3),
        0
    )

    # -----------------------------
    # 2. Detect background
    # -----------------------------

    border = np.concatenate([
        gray[0, :],
        gray[-1, :],
        gray[:, 0],
        gray[:, -1]
    ])

    background_mean = np.mean(border)

    # -----------------------------
    # 3. Threshold
    # -----------------------------

    if background_mean < 127:

        # Black background → white digit
        _, binary = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

    else:

        # White background → black digit
        _, binary = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

    # -----------------------------
    # 4. Make handwriting stronger
    # -----------------------------

    kernel = np.ones(
        (3, 3),
        np.uint8
    )

    binary = cv2.dilate(
        binary,
        kernel,
        iterations=1
    )

    # Connect broken strokes
    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        kernel
    )

    # -----------------------------
    # 5. Find contours
    # -----------------------------

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Remove tiny noise
    contours = [
        c for c in contours
        if cv2.contourArea(c) > 100
    ]

    if not contours:
        raise ValueError(
            "No handwritten character detected."
        )

    # Largest character
    contour = max(
        contours,
        key=cv2.contourArea
    )

    # -----------------------------
    # 6. Crop character
    # -----------------------------

    x, y, w, h = cv2.boundingRect(
        contour
    )

    character = binary[
        y:y + h,
        x:x + w
    ]

    # -----------------------------
    # 7. Resize to 20x20
    # -----------------------------

    scale = 20 / max(w, h)

    new_w = max(
        1,
        int(w * scale)
    )

    new_h = max(
        1,
        int(h * scale)
    )

    character = cv2.resize(
        character,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    # -----------------------------
    # 8. Create 28x28 MNIST canvas
    # -----------------------------

    canvas = np.zeros(
        (28, 28),
        dtype=np.uint8
    )

    x_offset = (28 - new_w) // 2
    y_offset = (28 - new_h) // 2

    canvas[
        y_offset:y_offset + new_h,
        x_offset:x_offset + new_w
    ] = character

    # -----------------------------
    # 9. Normalize
    # -----------------------------

    image_array = (
        canvas.astype("float32") / 255.0
    )

    # -----------------------------
    # 10. Add channel dimension
    # -----------------------------

    image_array = np.expand_dims(
        image_array,
        axis=-1
    )

    # -----------------------------
    # 11. Add batch dimension
    # -----------------------------

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array