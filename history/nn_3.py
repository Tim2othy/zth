import torch as to
from load_mnist import to_torch, x_test, x_train, y_test, y_train

x_test, x_train, y_test, y_train = to_torch(x_test, x_train, y_test, y_train)


def cross_entropy(y_true, y_pred):
    return -to.log(y_pred[0, to.argmax(y_true)])


def relu(x):
    return to.clamp(x, min=0)


def relu_prime(x):
    return x > 0


def softmax(x):
    exp_values = to.exp(x - to.max(x, dim=1, keepdim=True)[0])
    return exp_values / to.sum(exp_values, dim=1, keepdim=True)


def backprop_fc(bias, weights: to.Tensor, input: to.Tensor, output_error: to.Tensor):
    input_error = to.matmul(output_error, weights.T)
    weights = weights * (1 - lr * weight_decay) - lr * to.matmul(input.T, output_error)
    bias -= lr * to.sum(output_error, dim=0, keepdim=True)
    return input_error


def train():
    train_loss = 0
    for i in range(60000):
        """forward propagation"""
        pixels = x_train[i]
        label = y_train[i]

        output1 = relu(to.matmul(pixels, w1) + b1)
        output2 = relu(to.matmul(output1, w2) + b2)
        output3 = to.matmul(output2, w3) + b3
        prediction = softmax(output3)

        """backward propagation"""
        error_direct = prediction - label
        error3 = backprop_fc(b3, w3, output2, error_direct)
        error3 *= relu_prime(output2)
        error2 = backprop_fc(b2, w2, output1, error3)
        error2 *= relu_prime(output1)
        backprop_fc(b1, w1, pixels, error2)

        train_loss += cross_entropy(label, prediction)
        if (i + 1) % 7500 == 0:
            print(f"At {i + 1}/{60000} the loss is {train_loss / 7500:.3f}")
            train_loss = 0


def test():
    test_error_rate = 0
    for i in range(10000):
        """forward propagation"""
        pixels = x_test[i]
        label_vec = y_test[i]
        label = to.argmax(label_vec)

        output1 = relu(to.matmul(pixels, w1) + b1)
        output2 = relu(to.matmul(output1, w2) + b2)
        output3 = to.matmul(output2, w3) + b3

        prediction = to.argmax(output3)
        test_error_rate += label != prediction

    print(f"Test error rate: {test_error_rate / 10000:.3f}")


lr: float = 0.02
weight_decay: float = 1e-4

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
