"""
Gradient checks for every layer in nn/ (fully written — just run it).
Rule: a layer's backward() must pass here BEFORE you train with it.
    python part2_mlp_from_scratch/check_nn.py
"""
import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "utils").is_dir())
sys.path.insert(0, str(ROOT))

import numpy as np
from utils.grad_check import numerical_grad, rel_error
import nn

rng = np.random.default_rng(0)
failures = []


def check(name, layer, x, tol=1e-6):
    """Loss = sum(out * R) for a fixed random R, so dLoss/dout = R."""
    out = layer.forward(x, training=True)
    R = rng.normal(size=out.shape)
    dx = layer.backward(R)
    f = lambda: np.sum(layer.forward(x, training=True) * R)
    errs = {"x": rel_error(dx, numerical_grad(f, x))}
    for k, p in layer.params.items():
        errs[k] = rel_error(layer.grads[k], numerical_grad(f, p))
    worst = max(errs.values())
    status = "ok " if worst < tol else "BAD"
    print(f"{status} {name:10s} " + "  ".join(f"d{k}: {v:.1e}" for k, v in errs.items()))
    if worst >= tol:
        failures.append(name)


x = rng.normal(size=(4, 5))
check("Dense", nn.Dense(5, 3, seed=0), x.copy())
check("ReLU", nn.ReLU(), x.copy())
check("LeakyReLU", nn.LeakyReLU(), x.copy())
check("Sigmoid", nn.Sigmoid(), x.copy())
check("Tanh", nn.Tanh(), x.copy())
check("BatchNorm", nn.BatchNorm(5), x.copy(), tol=1e-5)

d = nn.Dropout(0.5, seed=0)                       # fix the mask so the check is deterministic
d.forward(x, training=True); mask = d.mask
d.forward = lambda inp, training=True: inp * mask
check("Dropout", d, x.copy())

for loss, Z, y in [(nn.SoftmaxCrossEntropy(), rng.normal(size=(4, 3)), np.array([0, 2, 1, 2])),
                   (nn.MSE(), rng.normal(size=(4, 2)), rng.normal(size=(4, 2)))]:
    loss.forward(Z, y)
    err = rel_error(loss.backward(), numerical_grad(lambda: loss.forward(Z, y), Z))
    name = type(loss).__name__
    print(f"{'ok ' if err < 1e-6 else 'BAD'} {name:10s} dZ: {err:.1e}")
    if err >= 1e-6:
        failures.append(name)

assert not failures, f"fix backward() in: {failures}"
print("All gradient checks passed")
