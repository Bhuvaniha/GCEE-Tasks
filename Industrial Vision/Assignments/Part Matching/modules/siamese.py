import numpy as np

from modules.layers import Conv2D, Dense, Flatten, MaxPool2, ReLU, Tanh


class SharedEncoder:
    def __init__(self, embedding_size=32, seed=7):
        self.conv1 = Conv2D(1, 8, 3, seed + 1)
        self.relu1 = ReLU()
        self.pool1 = MaxPool2(2)
        self.conv2 = Conv2D(8, 16, 3, seed + 2)
        self.relu2 = ReLU()
        self.pool2 = MaxPool2(2)
        self.flatten = Flatten()
        self.dense = Dense(16 * 6 * 6, embedding_size, seed + 3)
        self.tanh = Tanh()

    def parameters(self):
        values = []
        values.append(self.conv1.kernels)
        values.append(self.conv1.biases)
        values.append(self.conv2.kernels)
        values.append(self.conv2.biases)
        values.append(self.dense.weights)
        values.append(self.dense.biases)
        return values

    def gradients(self):
        values = []
        values.append(self.conv1.dkernels)
        values.append(self.conv1.dbiases)
        values.append(self.conv2.dkernels)
        values.append(self.conv2.dbiases)
        values.append(self.dense.dweights)
        values.append(self.dense.dbiases)
        return values

    def forward(self, x):
        out = self.conv1.forward(x)
        out = self.relu1.forward(out)
        out = self.pool1.forward(out)
        out = self.conv2.forward(out)
        out = self.relu2.forward(out)
        out = self.pool2.forward(out)
        out = self.flatten.forward(out)
        out = self.dense.forward(out)
        return self.tanh.forward(out)

    def backward(self, dout):
        grad = self.tanh.backward(dout)
        grad = self.dense.backward(grad)
        grad = self.flatten.backward(grad)
        grad = self.pool2.backward(grad)
        grad = self.relu2.backward(grad)
        grad = self.conv2.backward(grad)
        grad = self.pool1.backward(grad)
        grad = self.relu1.backward(grad)
        grad = self.conv1.backward(grad)
        return self.gradients()


def contrastive_loss(first, second, targets, margin):
    batch = len(targets)
    total = 0.0
    dfirst = np.zeros_like(first)
    dsecond = np.zeros_like(second)

    for index in range(batch):
        difference = first[index] - second[index]
        squared = np.sum(difference * difference)
        distance = np.sqrt(squared + 0.00000001)

        if targets[index] == 1:
            total += squared
            scale = 2.0
        else:
            gap = max(margin - distance, 0.0)
            total += gap * gap
            scale = -2.0 * gap / distance

        dfirst[index] = scale * difference / batch
        dsecond[index] = -dfirst[index]

    return total / batch, dfirst, dsecond
