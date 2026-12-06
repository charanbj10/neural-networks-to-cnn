"""Losses. forward(output, y) -> scalar loss; backward() -> dLoss/dOutput.   (Session 86 §2, §6)"""
import numpy as np


class SoftmaxCrossEntropy:
    """Takes LOGITS (raw Dense outputs) and integer labels — exactly like Keras'
    SparseCategoricalCrossentropy(from_logits=True). Softmax and cross-entropy together have a
    beautifully simple gradient:  dL/dZ = (P − Y_onehot) / N"""

    def forward(self, Z, y):
        #>> TODO: stable softmax -> P (keep it in self.cache with y), return mean -log P[correct]
        E = np.exp(Z - Z.max(axis=1, keepdims=True))
        P = E / E.sum(axis=1, keepdims=True)
        self.cache = (P, y)
        return -np.mean(np.log(P[np.arange(len(y)), y] + 1e-12))
        #<<

    def backward(self):
        #>> TODO: (P − one_hot(y)) / N
        P, y = self.cache
        d = P.copy()
        d[np.arange(len(y)), y] -= 1
        return d / len(y)
        #<<


class MSE:
    """Regression: no output activation. y has the same shape as the output."""

    def forward(self, y_hat, y):
        self.cache = (y_hat, y)
        #>> TODO
        return np.mean((y_hat - y) ** 2)
        #<<

    def backward(self):
        y_hat, y = self.cache
        #>> TODO: derivative of mean((y_hat - y)^2) w.r.t. y_hat
        return 2 * (y_hat - y) / y_hat.size
        #<<
