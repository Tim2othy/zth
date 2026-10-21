import torch as to
from load_mnist import to_torch, x_test, x_train, y_test, y_train
from mnist_1 import test, train

x_test, x_train, y_test, y_train = to_torch(x_test, x_train, y_test, y_train)


def backprop_fc(bias, weights: to.Tensor, input: to.Tensor, output_error: to.Tensor):
    input_error = to.matmul(output_error, weights.T)
    weights *= 1 - lr * weight_decay
    weights -= lr * to.matmul(input.T, output_error)
    bias -= lr * to.sum(output_error, dim=0, keepdim=True)
    return input_error


lr: float = 0.02
weight_decay: float = 1e-5

d_input = 28 * 28
d1 = 100
d2 = 50
d3 = 10

w1 = to.randn(d_input, d1) * (2 / d_input) ** 0.5
b1 = to.zeros(1, d1)
w2 = to.randn(d1, d2) * (2 / d1) ** 0.5
b2 = to.zeros(1, d2)
w3 = to.randn(d2, d3) * (2 / d2) ** 0.5
b3 = to.zeros(1, d3)

train()
test()
