"""
STEP 18 — Convolution by hand                             (class notes: Session 86 §5, Session 87-CNN §3)
-------------------------------------------------------------------------------------
Slide a small kernel over the image. At each position multiply the overlapping values
ELEMENT-WISE and ADD them up (not matrix multiplication!) -> one output pixel.
The same kernel weights are used everywhere (weight sharing).

  output size = (n + 2·pad − k) // stride + 1          6x6 image, 3x3 kernel, valid -> 4x4
  padding "valid" = no zeros (output shrinks)   "same" = pad (k−1)//2 zeros so stride 1 keeps the size
  colour: kernel is (k, k, 3) -> multiply-and-add each channel, add all three + ONE bias
  a conv layer with F kernels -> F output channels (20 kernels give 20 channels)
"""
import os, sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "utils").is_dir())
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np


def output_size(n, k, stride=1, pad=0):
    #>> TODO: the output-size formula from the docstring
    return (n + 2 * pad - k) // stride + 1
    #<<


def convolve(image, kernel, stride=1, padding="valid"):
    """image: (H, W), kernel: (kh, kw) -> 2-D output. Write it with two for-loops."""
    kh, kw = kernel.shape
    if padding == "same":
        image = np.pad(image, (((kh - 1) // 2, kh // 2), ((kw - 1) // 2, kw // 2)))
    #>> TODO: out = zeros(out_h, out_w); out[i, j] = sum(image[i*s : i*s+kh, j*s : j*s+kw] * kernel)
    out_h = (image.shape[0] - kh) // stride + 1
    out_w = (image.shape[1] - kw) // stride + 1
    out = np.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            r, c = i * stride, j * stride
            out[i, j] = np.sum(image[r:r + kh, c:c + kw] * kernel)
    return out
    #<<


def convolve_rgb(image, kernel, bias=0.0, stride=1):
    """image: (H, W, C), kernel: (kh, kw, C) -> 2-D map: sum of per-channel convolutions + bias."""
    #>> TODO: use convolve() on each channel and add them up
    return sum(convolve(image[:, :, c], kernel[:, :, c], stride) for c in range(image.shape[2])) + bias
    #<<


def conv_layer(image, kernels, biases, stride=1):
    """image: (H, W, C), kernels: (kh, kw, C, F), biases: (F,) -> (H', W', F). One map per kernel."""
    #>> TODO: np.stack([convolve_rgb(...) for f in range(F)], axis=-1)
    return np.stack([convolve_rgb(image, kernels[..., f], biases[f], stride)
                     for f in range(kernels.shape[-1])], axis=-1)
    #<<


if __name__ == "__main__":
    img = np.arange(36, dtype=float).reshape(6, 6)
    k = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=float)
    assert output_size(6, 3) == 4 and output_size(28, 3, pad=1) == 28 and output_size(224, 3, 2, 1) == 112
    out = convolve(img, k)
    assert out.shape == (4, 4) and np.allclose(out, -6), "each window: (left col − right col) summed = −6"
    assert convolve(img, k, padding="same").shape == (6, 6)
    assert convolve(img, k, stride=2).shape == (2, 2)
    assert convolve(np.ones((4, 4)), np.ones((2, 2))).shape == (3, 3)   # Session 86 example

    # Compare with TensorFlow (which also slides without flipping the kernel)
    import tensorflow as tf
    rng = np.random.default_rng(0)
    x = rng.normal(size=(7, 7, 3)); K = rng.normal(size=(3, 3, 3, 4)); b = rng.normal(size=4)
    tf_out = tf.nn.conv2d(x[None], K, strides=1, padding="VALID")[0].numpy() + b
    assert np.allclose(conv_layer(x, K, b), tf_out), "conv_layer disagrees with tf.nn.conv2d"
    tf_out2 = tf.nn.conv2d(x[None], K, strides=2, padding="VALID")[0].numpy() + b
    assert np.allclose(conv_layer(x, K, b, stride=2), tf_out2)
    print("Step 18 passed — your convolution matches tf.nn.conv2d")
    print("parameters in one 3x3 RGB kernel: 3*3*3 + 1 bias =", 3 * 3 * 3 + 1)
