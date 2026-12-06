"""
STEP 8 — Vanishing gradients and the fixes                (class notes: Session 85 §5–§6)
-------------------------------------------------------------------------------------
Backprop multiplies one slope per layer. Sigmoid's slope is at most 0.25, so in a deep sigmoid
network the gradient reaching the first layers is ~0 and they stop learning.
Fixes from class: ReLU, the right initialisation (He for ReLU, Glorot for sigmoid), batch norm.

You'll measure the gradient size at every layer of a 10-layer network.
"""
import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "utils").is_dir())
sys.path.insert(0, str(ROOT))

import numpy as np
import nn
from utils.data import spiral

X, y = spiral(n_per_class=100)
DEPTH, WIDTH = 10, 32


def deep_net(act, init, batchnorm=False):
    layers, prev = [], 2
    for i in range(DEPTH):
        layers.append(nn.Dense(prev, WIDTH, init=init, seed=i))
        if batchnorm:
            layers.append(nn.BatchNorm(WIDTH))
        layers.append(act())
        prev = WIDTH
    layers.append(nn.Dense(prev, 3, init="glorot", seed=99))
    return nn.Sequential(*layers)


def gradient_norms(model):
    """One forward+backward pass on the whole data set. Returns ||dW|| for each Dense layer, first to last."""
    loss = nn.SoftmaxCrossEntropy()
    #>> TODO: forward, loss.forward, backward(loss.backward()); then collect np.linalg.norm(layer.grads["W"]) for Dense layers
    loss.forward(model.forward(X, training=True), y)
    model.backward(loss.backward())
    return [float(np.linalg.norm(l.grads["W"])) for l in model.layers if isinstance(l, nn.Dense)]
    #<<


configs = {
    "sigmoid + small init": (nn.Sigmoid, "small", False),
    "sigmoid + glorot":     (nn.Sigmoid, "glorot", False),
    "relu + small init":    (nn.ReLU, "small", False),
    "relu + he":            (nn.ReLU, "he", False),
    "sigmoid + batchnorm":  (nn.Sigmoid, "glorot", True),
}
norms = {}
print(f"{'':22s} ||dW|| at layer 1 ... layer {DEPTH + 1}")
for name, (act, init, bn) in configs.items():
    norms[name] = gradient_norms(deep_net(act, init, bn))
    print(f"{name:22s} " + " ".join(f"{g:8.1e}" for g in norms[name]))

ratio = lambda g: g[0] / g[-1]                    # first layer vs last layer
assert ratio(norms["sigmoid + small init"]) < 1e-6, "the first layer should get almost no gradient"
assert ratio(norms["relu + he"]) > 1e-2, "with ReLU + He the first layer should still get a real gradient"
print("Step 8 passed")
# THINK: which row shows vanishing gradients? Which fix helped most?
# TRY:  train "sigmoid + small init" and "relu + he" with model.fit(...) for 100 epochs. Compare accuracy.
