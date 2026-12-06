"""Activation layers: no weights, just forward() and backward().   (Session 85 §6)
backward(dout) = dout * f'(z)  — the chain rule, element by element."""
import numpy as np
from .layers import Layer


class ReLU(Layer):
    def forward(self, x, training=True):
        self.cache = x
        #>> TODO
        return np.maximum(0, x)
        #<<

    def backward(self, dout):
        #>> TODO: pass the gradient only where the input was > 0
        return dout * (self.cache > 0)
        #<<


class LeakyReLU(Layer):
    def __init__(self, alpha=0.01):
        super().__init__()
        self.alpha = alpha

    def forward(self, x, training=True):
        self.cache = x
        #>> TODO
        return np.where(x > 0, x, self.alpha * x)
        #<<

    def backward(self, dout):
        #>> TODO
        return dout * np.where(self.cache > 0, 1.0, self.alpha)
        #<<


class Sigmoid(Layer):
    def forward(self, x, training=True):
        #>> TODO: store the OUTPUT s in self.cache — the slope is s*(1-s)
        self.cache = 1 / (1 + np.exp(-x))
        return self.cache
        #<<

    def backward(self, dout):
        #>> TODO
        s = self.cache
        return dout * s * (1 - s)
        #<<


class Tanh(Layer):
    def forward(self, x, training=True):
        #>> TODO
        self.cache = np.tanh(x)
        return self.cache
        #<<

    def backward(self, dout):
        #>> TODO
        return dout * (1 - self.cache ** 2)
        #<<
