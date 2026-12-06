"""
STEP 6 — A hidden layer solves XOR                        (class notes: Session 86 §1)
-------------------------------------------------------------------------------------
Step 5 showed one neuron is stuck at 50% on XOR. Add ONE hidden layer and it's easy:
the hidden layer invents new features (e.g. "x1 OR x2" and "x1 AND x2") that ARE separable.
"""
import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "utils").is_dir())
sys.path.insert(0, str(ROOT))

import numpy as np
import nn
from utils.data import xor

X, y = xor()

#>> TODO: build Sequential(Dense(2, 4), Tanh(), Dense(4, 2)) and fit it with SoftmaxCrossEntropy + SGD(lr=0.5), 500 epochs, batch_size=4
model = nn.Sequential(nn.Dense(2, 4, init="glorot", seed=1), nn.Tanh(), nn.Dense(4, 2, init="glorot", seed=2))
model.fit(X, y, nn.SoftmaxCrossEntropy(), nn.SGD(lr=0.5), epochs=500, batch_size=4, verbose=False)
#<<

acc = model.accuracy(X, y)
print("predictions:", model.predict(X).argmax(axis=1), " true:", y)
assert acc == 1.0, f"accuracy {acc:.0%}: try another seed, more epochs or a higher lr"
print("Step 6 passed: XOR solved with one hidden layer")

hidden = model.layers[1].forward(model.layers[0].forward(X, False), False)
print("hidden features for the 4 inputs:\n", hidden.round(2))
# THINK: look at the hidden features. Can you draw a straight line separating rows 1,2 from rows 0,3?
# TRY: remove the Tanh() layer. Why does accuracy drop back to ~50%? (Session 86 §1: layers collapse)
