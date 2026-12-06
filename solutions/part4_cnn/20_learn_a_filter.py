"""
STEP 20 — Let gradient descent find the kernel            (class notes: Session 87-CNN §5, Session 87-DNN §1)
-------------------------------------------------------------------------------------
Thought experiment from class: give a model original photos as X and their edge-detected versions
as Y. Training should discover the edge kernel by itself. Let's do exactly that, in NumPy.

    prediction = convolve(X, K)           K starts RANDOM
    loss       = mean((prediction − Y)^2)
    dL/dK[a,b] = Σ over output positions (i,j) of  dL/dout[i,j] · X[i+a, j+b]
               = convolve(X, dL/dout)     ← the kernel's gradient is itself a convolution!
"""
import os, sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "utils").is_dir())
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import importlib
import numpy as np
from utils.data import sample_photo

convolve = importlib.import_module("18_convolution_by_hand").convolve


def kernel_grad(image, dout):
    """Gradient of the loss w.r.t. a (kh, kw) kernel, given dL/dout of shape (H−kh+1, W−kw+1)."""
    #>> TODO: one line — see the last formula in the docstring
    return convolve(image, dout)
    #<<


if __name__ == "__main__":
    photo = sample_photo().mean(axis=2)[::8, ::8]                 # small grayscale photo
    photo = (photo - photo.mean()) / photo.std()                  # standardise: GD converges much faster
    true_K = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=float)
    Y = convolve(photo, true_K)

    rng = np.random.default_rng(0)
    K = rng.normal(0, 0.1, (3, 3))
    lr = 0.05
    #>> TODO: 300 steps: pred = convolve(photo, K); dout = 2*(pred − Y)/pred.size; K -= lr * kernel_grad(photo, dout). Print the loss every 50 steps.
    for step in range(301):
        pred = convolve(photo, K)
        loss = np.mean((pred - Y) ** 2)
        dout = 2 * (pred - Y) / pred.size
        K -= lr * kernel_grad(photo, dout)
        if step % 50 == 0:
            print(f"step {step:3d}  loss {loss:.6f}")
    #<<
    print("learned kernel:\n", K.round(2))
    assert np.allclose(K, true_K, atol=0.3), "gradient descent should rediscover the edge kernel"
    print("Step 20 passed — gradient descent invented the edge filter")
    # THINK (Session 87-DNN §1): in a real CNN, Y is the class label, not an edge image.
    #        Nobody tells the kernels what to detect. "This one finds edges" is explained afterwards.
