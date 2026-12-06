"""Activation layers: no weights, just forward() and backward().   (Session 85 §6)
backward(dout) = dout * f'(z)  — the chain rule, element by element."""
import numpy as np
from .layers import Layer


class ReLU(Layer):
    def forward(self, x, training=True):
        self.cache = x
        # TODO
        raise NotImplementedError("TODO")

    def backward(self, dout):
        # TODO: pass the gradient only where the input was > 0
        raise NotImplementedError("TODO: pass the gradient only where the input was > 0")


class LeakyReLU(Layer):
    def __init__(self, alpha=0.01):
        super().__init__()
        self.alpha = alpha

    def forward(self, x, training=True):
        self.cache = x
        # TODO
        raise NotImplementedError("TODO")

    def backward(self, dout):
        # TODO
        raise NotImplementedError("TODO")


class Sigmoid(Layer):
    def forward(self, x, training=True):
        # TODO: store the OUTPUT s in self.cache — the slope is s*(1-s)
        raise NotImplementedError("TODO: store the OUTPUT s in self.cache — the slope is s*(1-s)")

    def backward(self, dout):
        # TODO
        raise NotImplementedError("TODO")


class Tanh(Layer):
    def forward(self, x, training=True):
        # TODO
        raise NotImplementedError("TODO")

    def backward(self, dout):
        # TODO
        raise NotImplementedError("TODO")
