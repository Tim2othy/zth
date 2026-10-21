import numpy as np
from torch import from_numpy


def read_images(path):
    pixels = np.fromfile(path, dtype=np.uint8, offset=16)
    return pixels.reshape(-1, 1, 28 * 28).astype(np.float32) / 255


def read_labels(path):
    labels = np.fromfile(path, dtype=np.uint8, offset=8)
    return np.eye(10, dtype=np.float32)[labels]


x_train = read_images("input/train-images-idx3-ubyte")
y_train = read_labels("input/train-labels-idx1-ubyte")
x_test = read_images("input/t10k-images-idx3-ubyte")
y_test = read_labels("input/t10k-labels-idx1-ubyte")

x_test, x_train, y_test, y_train = map(from_numpy, (x_test, x_train, y_test, y_train))
