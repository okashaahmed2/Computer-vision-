import cv2
import matplotlib.pyplot as plt

from preprocess import preprocess_image


image = preprocess_image(
    "images/sample_digit1.png"
)

image = image[0].squeeze()

plt.imshow(image, cmap="gray")
plt.title("Final Image Given to CNN")
plt.axis("off")
plt.show()