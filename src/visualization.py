import matplotlib.pyplot as plt
import random


def display_random_images(images, labels):

    plt.figure(figsize=(8, 8))

    for index in range(9):

        random_index = random.randint(0, len(images) - 1)

        plt.subplot(3, 3, index + 1)

        plt.imshow(images[random_index], cmap="gray")

        plt.title(f"Label : {labels[random_index]}")

        plt.axis("off")

    plt.tight_layout()

    plt.show()