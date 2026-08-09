import numpy as np


def normalize_images(images):

    normalized_images = images.astype(np.float32) / 255.0

    return normalized_images


def reshape_images(images):

    reshaped_images = images.reshape(
        images.shape[0],
        images.shape[1],
        images.shape[2],
        1
    )

    return reshaped_images