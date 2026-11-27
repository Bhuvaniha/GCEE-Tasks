import numpy as np


class Conv2D:
    def __init__(self, in_channels, out_channels, kernel_size, seed):
        rng = np.random.default_rng(seed)
        limit = np.sqrt(2.0 / (in_channels * kernel_size * kernel_size))
        self.kernels = rng.normal(0.0, limit,
                                  (out_channels, in_channels, kernel_size, kernel_size))
        self.kernels = self.kernels.astype(np.float32)
        self.biases = np.zeros(out_channels, dtype=np.float32)
        self.dkernels = np.zeros_like(self.kernels)
        self.dbiases = np.zeros_like(self.biases)
        self.input_image = None
        self.padded_image = None

    def forward(self, x):
        batch, channels, height, width = x.shape
        kernel_rows = self.kernels.shape[2]
        kernel_cols = self.kernels.shape[3]
        pad = kernel_rows // 2
        padded = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
        output = np.zeros((batch, self.kernels.shape[0], height, width), dtype=np.float32)

        for out_channel in range(self.kernels.shape[0]):
            for in_channel in range(channels):
                for row in range(kernel_rows):
                    for col in range(kernel_cols):
                        window = padded[:, in_channel, row:row + height, col:col + width]
                        weight = self.kernels[out_channel, in_channel, row, col]
                        output[:, out_channel] += window * weight
            output[:, out_channel] += self.biases[out_channel]

        self.input_image = x
        self.padded_image = padded
        return output

    def backward(self, dout):
        x = self.input_image
        padded = self.padded_image
        batch, channels, height, width = x.shape
        kernel_rows = self.kernels.shape[2]
        kernel_cols = self.kernels.shape[3]
        pad = kernel_rows // 2
        out_height = dout.shape[2]
        out_width = dout.shape[3]

        for out_channel in range(self.kernels.shape[0]):
            self.dbiases[out_channel] = np.sum(dout[:, out_channel])
            for in_channel in range(channels):
                for row in range(kernel_rows):
                    for col in range(kernel_cols):
                        window = padded[:, in_channel, row:row + out_height, col:col + out_width]
                        product = window * dout[:, out_channel]
                        self.dkernels[out_channel, in_channel, row, col] = np.sum(product)

        dx = np.zeros_like(padded)
        for out_channel in range(self.kernels.shape[0]):
            for in_channel in range(channels):
                for row in range(kernel_rows):
                    for col in range(kernel_cols):
                        weight = self.kernels[out_channel, in_channel, row, col]
                        dx[:, in_channel, row:row + out_height, col:col + out_width] += (
                            dout[:, out_channel] * weight
                        )

        if pad > 0:
            return dx[:, :, pad:pad + height, pad:pad + width]
        return dx


class MaxPool2:
    def __init__(self, size=2):
        self.size = size
        self.mask = None
        self.counts = None

    def forward(self, x):
        batch, channels, height, width = x.shape
        out_height = height // self.size
        out_width = width // self.size
        output = np.zeros((batch, channels, out_height, out_width), dtype=np.float32)
        mask = np.zeros_like(x)
        counts = np.zeros_like(x)

        for row in range(out_height):
            for col in range(out_width):
                top = row * self.size
                left = col * self.size
                for channel in range(channels):
                    values = x[:, channel, top:top + self.size, left:left + self.size]
                    best = np.max(values, axis=1)
                    best = np.max(best, axis=1)
                    output[:, channel, row, col] = best
                    total = np.zeros(batch, dtype=np.float32)
                    for dy in range(self.size):
                        for dx in range(self.size):
                            chosen = (values[:, dy, dx] == best).astype(np.float32)
                            mask[:, channel, top + dy, left + dx] = chosen
                            total += chosen
                    for dy in range(self.size):
                        for dx in range(self.size):
                            counts[:, channel, top + dy, left + dx] = total

        self.mask = mask
        self.counts = counts
        return output

    def backward(self, dout):
        dx = np.zeros_like(self.mask)
        batch = dout.shape[0]
        channels = dout.shape[1]

        for row in range(dout.shape[2]):
            for col in range(dout.shape[3]):
                top = row * self.size
                left = col * self.size
                for channel in range(channels):
                    count = self.counts[:, channel, top, left]
                    for dy in range(self.size):
                        for offset_x in range(self.size):
                            chosen = self.mask[:, channel, top + dy, left + offset_x]
                            for index in range(batch):
                                dx[index, channel, top + dy, left + offset_x] = (
                                    chosen[index] * dout[index, channel, row, col] / count[index]
                                )
        return dx


class ReLU:
    def __init__(self):
        self.mask = None

    def forward(self, x):
        self.mask = x > 0
        return np.maximum(x, 0.0)

    def backward(self, dout):
        return dout * self.mask


class Tanh:
    def __init__(self):
        self.output_values = None

    def forward(self, x):
        self.output_values = np.tanh(x)
        return self.output_values

    def backward(self, dout):
        return dout * (1.0 - self.output_values * self.output_values)


class Flatten:
    def __init__(self):
        self.shape = None

    def forward(self, x):
        self.shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, dout):
        return dout.reshape(self.shape)


class Dense:
    def __init__(self, in_features, out_units, seed):
        rng = np.random.default_rng(seed)
        limit = np.sqrt(6.0 / (in_features + out_units))
        self.weights = rng.uniform(-limit, limit, (in_features, out_units)).astype(np.float32)
        self.biases = np.zeros(out_units, dtype=np.float32)
        self.dweights = np.zeros_like(self.weights)
        self.dbiases = np.zeros_like(self.biases)
        self.input_values = None

    def forward(self, x):
        self.input_values = x
        return np.dot(x, self.weights) + self.biases

    def backward(self, dout):
        x = self.input_values
        self.dweights = np.dot(x.T, dout)
        self.dbiases = np.sum(dout, axis=0)
        return np.dot(dout, self.weights.T)
