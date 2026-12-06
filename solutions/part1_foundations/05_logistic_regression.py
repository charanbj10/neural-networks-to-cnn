"""
STEP 5 — One neuron learns: logistic regression           (class notes: Session 86 §1)
-------------------------------------------------------------------------------------
Logistic regression = the same neuron + a sigmoid, trained with cross-entropy.
  Forward:   z = X @ w + b,     p = sigmoid(z),     L = BCE(p, y)
  Backward (derive this on paper with the chain rule before coding!):
      dL/dz = (p − y) / N
      dL/dw = X.T @ dL/dz        dL/db = sum(dL/dz)
That's backpropagation for a one-layer network. Part 2 does the same through many layers.
"""
import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "utils").is_dir())
sys.path.insert(0, str(ROOT))

import numpy as np
from utils.data import blobs, xor
from utils.grad_check import numerical_grad, rel_error


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def forward(X, w, b):
    #>> TODO: return p, shape (N,)
    return sigmoid(X @ w + b)
    #<<


def loss(p, y):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    #>> TODO: binary cross-entropy
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    #<<


def backward(X, p, y):
    """Returns dw (same shape as w) and db (scalar)."""
    #>> TODO: use the three formulas in the docstring at the top
    dz = (p - y) / len(y)
    return X.T @ dz, np.sum(dz)
    #<<


def train(X, y, lr=0.5, epochs=300):
    w, b = np.zeros(X.shape[1]), 0.0
    #>> TODO: loop: forward, backward, w -= lr*dw, b -= lr*db. Return w, b.
    for _ in range(epochs):
        p = forward(X, w, b)
        dw, db = backward(X, p, y)
        w -= lr * dw
        b -= lr * db
    return w, b
    #<<


if __name__ == "__main__":
    X, y = blobs()
    w = np.random.randn(2); b = 0.1
    dw, db = backward(X, forward(X, w, b), y)
    num_dw = numerical_grad(lambda: loss(forward(X, w, b), y), w)
    print(f"gradient check: relative error = {rel_error(dw, num_dw):.2e}  (should be < 1e-6)")
    assert rel_error(dw, num_dw) < 1e-6
    w, b = train(X, y)
    acc = ((forward(X, w, b) > 0.5) == y).mean()
    assert acc > 0.85, acc
    print(f"Step 5 passed: accuracy on blobs {acc:.0%}")

    Xx, yx = xor()
    w, b = train(Xx, yx, epochs=2000)
    print(f"accuracy on XOR: {((forward(Xx, w, b) > 0.5) == yx).mean():.0%}  ← stuck. One line can't split XOR.")
    # NEXT: Part 2 adds a hidden layer and XOR becomes easy.
