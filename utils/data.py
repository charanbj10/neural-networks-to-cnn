"""Dataset helpers (fully implemented — you don't need to edit this file)."""
import os
from pathlib import Path
import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def quick() -> bool:
    """True when check.py runs the files: use less data / fewer epochs so checks finish fast."""
    return os.environ.get("QUICK") == "1"


def xor():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
    y = np.array([0, 1, 1, 0])
    return X, y


def blobs(n=200, seed=0):
    """Two Gaussian clouds: linearly separable, 2 classes."""
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(-1, 1, (n // 2, 2)), rng.normal(1, 1, (n // 2, 2))])
    y = np.r_[np.zeros(n // 2, dtype=int), np.ones(n // 2, dtype=int)]
    return X, y


def spiral(n_per_class=100, n_classes=3, seed=0):
    """Interleaved spirals: NOT linearly separable, needs hidden layers."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for c in range(n_classes):
        r = np.linspace(0.0, 1, n_per_class)
        t = np.linspace(c * 4, (c + 1) * 4, n_per_class) + rng.normal(0, 0.2, n_per_class)
        X.append(np.c_[r * np.sin(t), r * np.cos(t)])
        y.append(np.full(n_per_class, c))
    return np.vstack(X), np.concatenate(y)


FASHION_CLASSES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
                   "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def _keras_images(name, flatten, n_train=None):
    import keras
    loader = getattr(keras.datasets, name)
    (X_tr, y_tr), (X_te, y_te) = loader.load_data()       # cached in ~/.keras/datasets
    X_tr = X_tr.astype(np.float32) / 255.0
    X_te = X_te.astype(np.float32) / 255.0
    if n_train is None and quick():
        n_train = 5000
    if n_train is not None:
        X_tr, y_tr = X_tr[:n_train], y_tr[:n_train]
        X_te, y_te = X_te[: max(1000, n_train // 5)], y_te[: max(1000, n_train // 5)]
    if flatten:
        X_tr, X_te = X_tr.reshape(len(X_tr), -1), X_te.reshape(len(X_te), -1)
    else:                                                   # (N, 28, 28, 1): channels-last like Keras
        X_tr, X_te = X_tr[..., None], X_te[..., None]
    return X_tr, y_tr.astype(int), X_te, y_te.astype(int)


def fashion_mnist(flatten=True, n_train=None):
    """(X_train, y_train, X_test, y_test), pixels scaled to [0, 1].
    Shapes: (N, 784) if flatten else (N, 28, 28, 1). 60,000 train / 10,000 test."""
    return _keras_images("fashion_mnist", flatten, n_train)


def mnist(flatten=True, n_train=None):
    return _keras_images("mnist", flatten, n_train)


def train_val_split(X, y, val_frac=0.1, seed=0):
    idx = np.random.default_rng(seed).permutation(len(X))
    n_val = int(len(X) * val_frac)
    return X[idx[n_val:]], y[idx[n_val:]], X[idx[:n_val]], y[idx[:n_val]]


def one_hot(y, n_classes):
    out = np.zeros((len(y), n_classes))
    out[np.arange(len(y)), y] = 1
    return out


def sample_photo():
    """A real RGB photo as a uint8 array of shape (H, W, 3), shipped with matplotlib."""
    import matplotlib.cbook as cbook
    import matplotlib.image as mpimg
    with cbook.get_sample_data("grace_hopper.jpg") as f:
        return mpimg.imread(f, format="jpg").copy()
