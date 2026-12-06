"""
STEP 25 (OPTIONAL deep dive) — A CNN in pure NumPy, with your own backprop
-------------------------------------------------------------------------------------
Plug nn_cnn/ (Conv2D, MaxPool2D, Flatten) into your Part 2 framework and train on MNIST digits.
First pass the gradient checks below, then train. Slow-ish (NumPy on CPU), so a 6,000-image subset.
    Conv(1->8) ReLU MaxPool -> Conv(8->16) ReLU MaxPool -> Flatten (7*7*16 = 784) -> Dense(10)
"""
import os, sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "utils").is_dir())
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "part2_mlp_from_scratch"))
import numpy as np
import nn
from nn_cnn import Conv2D, MaxPool2D, Flatten
from utils.data import mnist, quick
from utils.grad_check import numerical_grad, rel_error

rng = np.random.default_rng(0)
for name, layer, x in [("Conv2D same", Conv2D(2, 3, seed=0), rng.normal(size=(2, 5, 5, 2))),
                       ("Conv2D stride 2", Conv2D(2, 3, stride=2, padding="valid", seed=0), rng.normal(size=(2, 7, 7, 2))),
                       ("MaxPool2D", MaxPool2D(), rng.normal(size=(2, 4, 4, 3))),
                       ("Flatten", Flatten(), rng.normal(size=(2, 3, 3, 2)))]:
    out = layer.forward(x); R = rng.normal(size=out.shape); dx = layer.backward(R)
    f = lambda: np.sum(layer.forward(x) * R)
    errs = [rel_error(dx, numerical_grad(f, x))] + [rel_error(layer.grads[k], numerical_grad(f, p)) for k, p in layer.params.items()]
    print(f"gradient check {name:16s} worst rel error {max(errs):.1e}")
    assert max(errs) < 1e-6, f"{name} backward is wrong"

X_tr, y_tr, X_te, y_te = mnist(flatten=False, n_train=2000 if quick() else 6000)
model = nn.Sequential(
    Conv2D(1, 8, seed=0), nn.ReLU(), MaxPool2D(),
    Conv2D(8, 16, seed=1), nn.ReLU(), MaxPool2D(),
    Flatten(), nn.Dense(7 * 7 * 16, 10, init="glorot", seed=2),
)
print("parameters:", model.count_params())
model.fit(X_tr, y_tr, nn.SoftmaxCrossEntropy(), nn.Adam(2e-3), epochs=2 if quick() else 4, batch_size=32)
acc = model.accuracy(X_te[:1000], y_te[:1000])
print(f"test accuracy {acc:.3f}")
assert acc > (0.85 if quick() else 0.95)
print("Step 25 passed — a CNN with every gradient written by you")
