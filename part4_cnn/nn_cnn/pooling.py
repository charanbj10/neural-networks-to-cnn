"""MaxPool2D (2x2, stride 2). No weights. Backward sends each gradient to the position that
held the maximum; the other three positions in the window get 0."""
import numpy as np
from nn.layers import Layer


class MaxPool2D(Layer):
    def __init__(self, size=2):
        super().__init__()
        self.size = size

    def forward(self, x, training=True):
        N, H, W, C = x.shape
        s = self.size
        # TODO: windows = x.reshape(N, H//s, s, W//s, s, C); out = max over axes (2, 4); mask = (windows == out expanded); cache mask
        raise NotImplementedError("TODO: windows = x.reshape(N, H//s, s, W//s, s, C); out = max over axes (2, 4); mask = (windows == out expanded); cache mask")

    def backward(self, dout):
        mask, shape = self.cache
        # TODO: (mask * dout expanded the same way).reshape(shape)
        raise NotImplementedError("TODO: (mask * dout expanded the same way).reshape(shape)")
