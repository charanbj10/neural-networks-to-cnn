"""
STEP 22 — The Fashion-MNIST CNN from class                (class notes: Session 87-DNN §3)
-------------------------------------------------------------------------------------
    Input 28x28x1 -> Conv(32) -> MaxPool -> Conv(64) -> MaxPool -> Conv(128) -> Flatten (6,272)
    -> Dense -> Dense(10, softmax)
Through a CNN the image gets SMALLER in height/width and THICKER in depth (Session 87-DNN §2).
In class: training accuracy rose to ~96% but validation loss started rising after epoch 2-4
(overfitting), and the most common confusion was coat vs shirt. Reproduce both.
Class table: dense network 87-89%, simple CNN ~92%.
"""
import os, sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "utils").is_dir())
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import keras
from keras import layers
from utils.data import fashion_mnist, quick, FASHION_CLASSES
from utils.plot import keras_history

MODEL_PATH = Path(__file__).with_name("fashion_cnn.keras")


def build_cnn():
    #>> TODO: the architecture in the docstring (3x3 kernels, ReLU, padding="same"; Dense(64, relu) before the output)
    return keras.Sequential([
        keras.Input((28, 28, 1)),
        layers.Conv2D(32, 3, activation="relu", padding="same"),
        layers.MaxPooling2D(2),
        layers.Conv2D(64, 3, activation="relu", padding="same"),
        layers.MaxPooling2D(2),
        layers.Conv2D(128, 3, activation="relu", padding="same"),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ])
    #<<


def confusion_matrix(y_true, y_pred, n=10):
    #>> TODO: m[true, pred] += 1 for every example (np.add.at)
    m = np.zeros((n, n), dtype=int)
    np.add.at(m, (y_true, y_pred), 1)
    return m
    #<<


if __name__ == "__main__":
    X_tr, y_tr, X_te, y_te = fashion_mnist(flatten=False)
    keras.utils.set_random_seed(0)
    model = build_cnn()
    model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    history = model.fit(X_tr, y_tr, epochs=3 if quick() else 12, batch_size=64, validation_split=0.1, verbose=2)

    val_loss = history.history["val_loss"]
    print(f"validation loss was lowest after epoch {int(np.argmin(val_loss)) + 1} — later epochs overfit")
    acc = model.evaluate(X_te, y_te, verbose=0)[1]
    print(f"test accuracy {acc:.3f}  (class: simple CNN ~92%)")
    assert acc > (0.80 if quick() else 0.90)

    cm = confusion_matrix(y_te, model.predict(X_te, verbose=0).argmax(1))
    assert cm.sum() == len(y_te)
    off = cm.copy(); np.fill_diagonal(off, 0)
    pairs = sorted(((off[i, j] + off[j, i], FASHION_CLASSES[i], FASHION_CLASSES[j])
                    for i in range(10) for j in range(i + 1, 10)), reverse=True)[:3]
    for n, a, b in pairs:
        print(f"confused {a} <-> {b}: {n} times")
    model.save(MODEL_PATH)
    print(f"saved {MODEL_PATH.name} (used by step 24)")
    print("Step 22 passed")
    keras_history(history, "Fashion-MNIST CNN")
