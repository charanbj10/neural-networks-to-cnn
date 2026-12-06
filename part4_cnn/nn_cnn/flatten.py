"""Flatten: (N, H, W, C) -> (N, H·W·C). No weights — backward just reshapes back."""
from nn.layers import Layer


class Flatten(Layer):
    def forward(self, x, training=True):
        self.shape = x.shape
        # TODO
        raise NotImplementedError("TODO")

    def backward(self, dout):
        # TODO
        raise NotImplementedError("TODO")
