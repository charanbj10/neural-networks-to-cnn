"""Losses. forward(output, y) -> scalar loss; backward() -> dLoss/dOutput.   (Session 86 §2, §6)"""
import numpy as np


class SoftmaxCrossEntropy:
    """Takes LOGITS (raw Dense outputs) and integer labels — exactly like Keras'
    SparseCategoricalCrossentropy(from_logits=True). Softmax and cross-entropy together have a
    beautifully simple gradient:  dL/dZ = (P − Y_onehot) / N"""

    def forward(self, Z, y):
        # TODO: stable softmax -> P (keep it in self.cache with y), return mean -log P[correct]
        raise NotImplementedError("TODO: stable softmax -> P (keep it in self.cache with y), return mean -log P[correct]")

    def backward(self):
        # TODO: (P − one_hot(y)) / N
        raise NotImplementedError("TODO: (P − one_hot(y)) / N")


class MSE:
    """Regression: no output activation. y has the same shape as the output."""

    def forward(self, y_hat, y):
        self.cache = (y_hat, y)
        # TODO
        raise NotImplementedError("TODO")

    def backward(self):
        y_hat, y = self.cache
        # TODO: derivative of mean((y_hat - y)^2) w.r.t. y_hat
        raise NotImplementedError("TODO: derivative of mean((y_hat - y)^2) w.r.t. y_hat")
