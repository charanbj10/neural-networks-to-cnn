"""
STEP 7 — Deep vs wide                                     (class notes: Session 85 §3)
-------------------------------------------------------------------------------------
Claim from class: adding layers improves accuracy per parameter more than widening a layer.
"Common practice: keep the same number of neurons in every hidden layer, vary only the depth."
Test it yourself on the spiral data.
"""
import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "utils").is_dir())
sys.path.insert(0, str(ROOT))

import numpy as np
import nn
from utils.data import spiral, train_val_split
from utils.plot import decision_boundary

X, y = spiral(n_per_class=200)
X_tr, y_tr, X_val, y_val = train_val_split(X, y, 0.2)


def mlp(n_in, hidden, n_out, seed=0):
    """hidden: list like [64] or [16, 16, 16]. Dense + ReLU per hidden layer, plain Dense output."""
    #>> TODO: build the layer list in a loop (He init for ReLU) and return nn.Sequential(*layers)
    layers, prev = [], n_in
    for i, h in enumerate(hidden):
        layers += [nn.Dense(prev, h, init="he", seed=seed + i), nn.ReLU()]
        prev = h
    layers.append(nn.Dense(prev, n_out, init="glorot", seed=seed + 99))
    return nn.Sequential(*layers)
    #<<


epochs = 60 if "QUICK" in __import__("os").environ else 200
results = {}
for hidden in [[2], [64], [256], [16, 16], [16, 16, 16], [32, 32, 32]]:
    model = mlp(2, hidden, 3)
    model.fit(X_tr, y_tr, nn.SoftmaxCrossEntropy(), nn.Adam(0.01), epochs=epochs, batch_size=32, verbose=False)
    results[str(hidden)] = (model.count_params(), model.accuracy(X_val, y_val), model)
    print(f"hidden={str(hidden):14s} params={model.count_params():6d}  val_acc={results[str(hidden)][1]:.2f}")

assert mlp(2, [16, 16], 3).count_params() == (2 * 16 + 16) + (16 * 16 + 16) + (16 * 3 + 3)
assert results["[32, 32, 32]"][1] > 0.9, "a 3x32 ReLU network should fit the spiral"
assert results["[2]"][1] < 0.8, "2 hidden neurons shouldn't be enough"
print("Step 7 passed")
decision_boundary(lambda P: results["[32, 32, 32]"][2].predict(P).argmax(1), X, y, title="3 x 32 ReLU")
# THINK: compare [256] with [16, 16, 16]. Which has more parameters? Which generalises better?
# Write the answer in notes/part2.md — this is the "deep beats wide" idea from Session 85.
