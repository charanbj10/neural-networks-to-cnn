"""
STEP 10 — Your framework on real images: Fashion-MNIST    (class notes: Session 87-DNN §3)
-------------------------------------------------------------------------------------
60,000 grayscale 28x28 clothing images, 10 classes. Flatten each to 784 numbers.
Class table: logistic regression 83-85%, dense network 87-89%, simple CNN ~92%.
Your NumPy MLP should land in the dense-network range. Part 4 beats it with a CNN.

Output layer rule (Session 86 §2): multi-class -> one neuron per class + softmax
(here softmax lives inside SoftmaxCrossEntropy, like from_logits=True).
"""
import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "utils").is_dir())
sys.path.insert(0, str(ROOT))

import numpy as np
import nn
from utils.data import fashion_mnist, train_val_split, quick, FASHION_CLASSES
from utils.plot import curves

X_train, y_train, X_test, y_test = fashion_mnist(flatten=True)
X_tr, y_tr, X_val, y_val = train_val_split(X_train, y_train, 0.1)
print("train", X_tr.shape, "val", X_val.shape, "test", X_test.shape)

#>> TODO: 784 -> 256 -> 128 -> 10 with ReLU, Dropout(0.2) after each hidden ReLU; fit with Adam(1e-3), batch 64
model = nn.Sequential(
    nn.Dense(784, 256, seed=0), nn.ReLU(), nn.Dropout(0.2, seed=0),
    nn.Dense(256, 128, seed=1), nn.ReLU(), nn.Dropout(0.2, seed=1),
    nn.Dense(128, 10, init="glorot", seed=2),
)
history = model.fit(X_tr, y_tr, nn.SoftmaxCrossEntropy(), nn.Adam(1e-3),
                    epochs=3 if quick() else 15, batch_size=64, X_val=X_val, y_val=y_val)
#<<

test_acc = model.accuracy(X_test, y_test)
print(f"test accuracy: {test_acc:.3f}   parameters: {model.count_params():,}")
assert test_acc > (0.75 if quick() else 0.87), "aim for the 87-89% range from class"
print("Step 10 passed")

pred = model.predict(X_test).argmax(1)
confusion = np.zeros((10, 10), dtype=int)
np.add.at(confusion, (y_test, pred), 1)
np.fill_diagonal(confusion, 0)
i, j = np.unravel_index(confusion.argmax(), confusion.shape)
print(f"most common mistake: {FASHION_CLASSES[i]} predicted as {FASHION_CLASSES[j]} ({confusion[i, j]} times)")
curves({"train loss": history["loss"]}, title="Fashion-MNIST MLP")
# THINK: class said the CNN mixes up coat vs shirt. Which pair does your MLP confuse?
