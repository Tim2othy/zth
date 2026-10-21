from pathlib import Path

import numpy as np
import torch as to

DATA = Path(__file__).resolve().parent.parent / "data"


def read_images(path):
    pixels = np.fromfile(path, dtype=np.uint8, offset=16)
    return pixels.reshape(-1, 1, 28 * 28).astype(np.float32) / 255


def read_labels(path):
    labels = np.fromfile(path, dtype=np.uint8, offset=8)
    return np.eye(10, dtype=np.float32)[labels]


def load_mnist():
    folder = DATA / "mnist"
    x_train = to.from_numpy(read_images(folder / "train-images-idx3-ubyte"))
    y_train = to.from_numpy(read_labels(folder / "train-labels-idx1-ubyte"))
    x_test = to.from_numpy(read_images(folder / "t10k-images-idx3-ubyte"))
    y_test = to.from_numpy(read_labels(folder / "t10k-labels-idx1-ubyte"))
    return x_train, y_train, x_test, y_test


def load_cifar():
    from torchvision.datasets import CIFAR10

    train_set = CIFAR10(DATA / "cifar", train=True, download=True)
    test_set = CIFAR10(DATA / "cifar", train=False, download=True)

    x_train = to.tensor(train_set.data, dtype=to.float32) / 255
    x_test = to.tensor(test_set.data, dtype=to.float32) / 255
    mean = x_train.mean(dim=(0, 1, 2))
    std = x_train.std(dim=(0, 1, 2))
    x_train = ((x_train - mean) / std).reshape(len(x_train), -1)
    x_test = ((x_test - mean) / std).reshape(len(x_test), -1)
    y_train = to.nn.functional.one_hot(to.tensor(train_set.targets), 10).float()
    y_test = to.tensor(test_set.targets)
    return x_train, y_train, x_test, y_test
