"""
STEP 9 — Optimizer race                                   (class notes: Session 87-DNN §5)
-------------------------------------------------------------------------------------
Same network, same data, same starting weights — only the optimizer changes.
Eight contenders: SGD, Momentum, Nesterov, AdaGrad, RMSProp, Adam, Nadam, AdamW.
Prerequisite: all optimizers in nn/optimizers.py.
"""
import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "utils").is_dir())
sys.path.insert(0, str(ROOT))

import numpy as np
import nn
from utils.data import spiral
from utils.plot import curves

X, y = spiral(n_per_class=150)
EPOCHS = 40


def fresh_model():
    return nn.Sequential(nn.Dense(2, 64, seed=0), nn.ReLU(), nn.Dense(64, 64, seed=1), nn.ReLU(),
                         nn.Dense(64, 3, init="glorot", seed=2))


optimizers = {
    "SGD":      nn.SGD(lr=0.05),
    "Momentum": nn.Momentum(lr=0.05, beta=0.9),
    "Nesterov": nn.Nesterov(lr=0.05, beta=0.9),
    "AdaGrad":  nn.AdaGrad(lr=0.05),
    "RMSProp":  nn.RMSProp(lr=0.005),
    "Adam":     nn.Adam(lr=0.005),
    "Nadam":    nn.Nadam(lr=0.005),
    "AdamW":    nn.AdamW(lr=0.005, weight_decay=0.01),
}
losses = {}
for name, opt in optimizers.items():
    model = fresh_model()
    h = model.fit(X, y, nn.SoftmaxCrossEntropy(), opt, epochs=EPOCHS, batch_size=32, verbose=False)
    losses[name] = h["loss"]
    print(f"{name:9s} final loss {h['loss'][-1]:.3f}   accuracy {model.accuracy(X, y):.2f}")

# A single quadratic bowl: every optimizer must get close to the minimum at w = [3, -2]
for name, opt in [("SGD", nn.SGD(0.05)), ("Momentum", nn.Momentum(0.05)), ("Nesterov", nn.Nesterov(0.05)),
                  ("AdaGrad", nn.AdaGrad(0.5)), ("RMSProp", nn.RMSProp(0.01)), ("Adam", nn.Adam(0.01)),
                  ("Nadam", nn.Nadam(0.01)), ("AdamW", nn.AdamW(0.01, weight_decay=1e-4))]:
    layer = nn.layers.Layer(); layer.params["w"] = np.zeros(2)
    for _ in range(2000):
        layer.grads["w"] = 2 * (layer.params["w"] - np.array([3.0, -2.0]))
        opt.step([layer])
    assert np.allclose(layer.params["w"], [3, -2], atol=0.05), f"{name} didn't reach the minimum: {layer.params['w']}"

assert losses["Adam"][-1] < losses["SGD"][-1], "Adam should beat plain SGD here"
print("Step 9 passed")
curves(losses, title="training loss by optimizer")
# THINK: AdamW shrinks every weight a little each step. Why does that act like L2 regularisation,
#        and why is "decoupled" better with Adam? (In Keras: keras.optimizers.AdamW / Nadam.)
# THINK: Adam stores 2 extra numbers per weight. When would you still pick plain SGD? (class: memory)
