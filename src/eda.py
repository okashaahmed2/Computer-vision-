import matplotlib.pyplot as plt
from collections import Counter


def plot_class_distribution(labels):

    class_counts = Counter(labels)

    print("\n========== CLASS DISTRIBUTION ==========\n")

    for digit in sorted(class_counts.keys()):
        print(f"Digit {digit} : {class_counts[digit]} images")

    plt.figure(figsize=(8, 5))

    plt.bar(
        class_counts.keys(),
        class_counts.values()
    )

    plt.title("MNIST Class Distribution")

    plt.xlabel("Digit")

    plt.ylabel("Number of Images")

    plt.grid(axis="y")

    plt.show()