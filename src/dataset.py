from tensorflow.keras.datasets import mnist


def load_dataset():

    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    return (x_train, y_train), (x_test, y_test)