import torch as to
from torchvision.datasets import CIFAR10

train_set = CIFAR10("data", train=True, download=True)
test_set = CIFAR10("data", train=False, download=True)

x_train = to.tensor(train_set.data, dtype=to.float32) / 255
x_test = to.tensor(test_set.data, dtype=to.float32) / 255
mean = x_train.mean(dim=(0, 1, 2))
std = x_train.std(dim=(0, 1, 2))
x_train = ((x_train - mean) / std).reshape(len(x_train), -1)
x_test = ((x_test - mean) / std).reshape(len(x_test), -1)
y_train = to.nn.functional.one_hot(to.tensor(train_set.targets), 10).float()
y_test = to.tensor(test_set.targets)


def cross_entropy(y_true, y_pred):
    return -to.mean(to.log(y_pred[to.arange(len(y_pred)), to.argmax(y_true, dim=1)]))


def relu(x):
    return to.clamp(x, min=0)


def relu_prime(x):
    return x > 0


def softmax(x):
    exp_values = to.exp(x - to.max(x, dim=1, keepdim=True)[0])
    return exp_values / to.sum(exp_values, dim=1, keepdim=True)


def backprop_fc(bias, weights: to.Tensor, input: to.Tensor, output_error: to.Tensor):
    input_error = to.matmul(output_error, weights.T)
    weights *= 1 - lr * weight_decay
    weights -= lr * to.matmul(input.T, output_error)
    bias -= lr * to.sum(output_error, dim=0, keepdim=True)
    return input_error


def train():
    for epoch in range(epochs):
        train_loss = 0
        perm = to.randperm(len(x_train))
        for i in range(0, len(x_train), batch_size):
            """forward propagation"""
            idx = perm[i : i + batch_size]
            pixels = x_train[idx].reshape(len(idx), -1)
            label = y_train[idx].reshape(len(idx), -1)

            output1 = relu(to.matmul(pixels, w1) + b1)
            output2 = relu(to.matmul(output1, w2) + b2)
            output3 = to.matmul(output2, w3) + b3
            prediction = softmax(output3)

            """backward propagation"""
            error_direct = (prediction - label) / len(idx)
            error3 = backprop_fc(b3, w3, output2, error_direct)
            error3 *= relu_prime(output2)
            error2 = backprop_fc(b2, w2, output1, error3)
            error2 *= relu_prime(output1)
            backprop_fc(b1, w1, pixels, error2)

            train_loss += cross_entropy(label, prediction) * len(idx)
        print(f"Epoch {epoch + 1}/{epochs} the loss is {train_loss / len(x_train):.3f}")


def test():
    test_error_rate = 0
    for i in range(10000):
        """forward propagation"""
        pixels = x_test[i].reshape(1, -1)
        label = y_test[i]

        output1 = relu(to.matmul(pixels, w1) + b1)
        output2 = relu(to.matmul(output1, w2) + b2)
        output3 = to.matmul(output2, w3) + b3

        prediction = to.argmax(output3)
        test_error_rate += label != prediction

    print(f"Test error rate: {test_error_rate / 10000:.3f}")


lr: float = 0.1
weight_decay: float = 1e-5
batch_size: int = 32
epochs: int = 5

d_input = 32 * 32 * 3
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
