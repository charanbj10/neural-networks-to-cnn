"""
STEP 19 — Hand-made filters                               (class notes: Session 87-CNN §4)
-------------------------------------------------------------------------------------
Fill in the 3x3 kernels, apply them to a photo with YOUR convolve() (per channel), and check
against tf.nn.depthwise_conv2d, which applies the same kernel to each RGB channel.

    identity  1 in the centre, 0 elsewhere           -> unchanged
    box blur  every weight 1/9                       -> blurred
    gaussian  [[1,2,1],[2,4,2],[1,2,1]] / 16         -> softer, natural blur
    sharpen   [[0,-1,0],[-1,5,-1],[0,-1,0]]           -> edges crisper
    edges     [[-1,-1,-1],[-1,8,-1],[-1,-1,-1]]       -> only outlines remain (weights sum to 0)
"""
import os, sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "utils").is_dir())
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import importlib
import numpy as np
import tensorflow as tf
from utils.data import sample_photo
from utils.plot import show_images

convolve = importlib.import_module("18_convolution_by_hand").convolve

#>> TODO: fill the five kernels from the table above as 3x3 float arrays
KERNELS = {
    "identity": np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=float),
    "box blur": np.ones((3, 3)) / 9,
    "gaussian": np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=float) / 16,
    "sharpen": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=float),
    "edges": np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=float),
}
#<<


def apply_mine(img, kernel):
    """img: (H, W, 3) floats -> (H, W, 3), same padding, your convolve on each channel."""
    return np.stack([convolve(img[..., c], kernel, padding="same") for c in range(3)], axis=-1)


def apply_tf(img, kernel):
    #>> TODO: reshape kernel to (3, 3, 1, 1), tile to (3, 3, 3, 1), tf.nn.depthwise_conv2d(img[None], k, strides=[1,1,1,1], padding="SAME")[0]
    k = np.tile(kernel.reshape(3, 3, 1, 1), (1, 1, 3, 1))
    return tf.nn.depthwise_conv2d(img[None], k, strides=[1, 1, 1, 1], padding="SAME")[0].numpy()
    #<<


if __name__ == "__main__":
    img = sample_photo()[::4, ::4].astype(np.float64) / 255     # shrink 4x so the loops are fast
    assert np.isclose(KERNELS["edges"].sum(), 0) and np.isclose(KERNELS["box blur"].sum(), 1)
    results = {}
    for name, k in KERNELS.items():
        mine = apply_mine(img, k)
        assert np.allclose(mine, apply_tf(img, k)), f"{name}: your result differs from TensorFlow"
        results[name] = np.clip(mine if name != "edges" else np.abs(mine) * 3, 0, 1)
    assert np.allclose(results["identity"], img)
    print("Step 19 passed — all five filters match TensorFlow")
    show_images(results)
    # TRY: a vertical-edge kernel [[1,0,-1]]*3 and a horizontal one (its transpose). What does each find?
