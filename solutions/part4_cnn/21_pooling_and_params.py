"""
STEP 21 — Pooling and counting parameters                 (class notes: Session 86 §6, Session 87-DNN §3)
-------------------------------------------------------------------------------------
Pooling shrinks maps and has NO weights:
    max pooling 2x2      keep the largest value of each 2x2 window  (28x28 -> 14x14)
    average pooling      keep the mean
    global average pool  average each whole map into ONE number: (7, 7, 1280) -> (1280,)
Parameters of a conv layer = (kh · kw · in_channels + 1) · filters        (the +1 is the bias)
Parameters of a Dense layer = (inputs + 1) · units
Check the numbers from class against Keras.

Memory and compute (CNN Study Guide, Module 8) — the slide's example: a conv layer with 200 maps
of 150x100, 5x5 kernels, on an RGB input (stride 1, same padding):
    parameters      = (5·5·3 + 1) · 200                  = 15,200          (tiny!)
    multiplications = 200·150·100 outputs · (5·5·3) each = 225 million     (huge)
    output memory   = 200·150·100 values · 32 bits       ≈ 11.4 MB per image
Training must KEEP every layer's output for backprop, so memory grows with depth × batch size.
Inference only needs about two layers at a time: the current input and output.
"""
import os, sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "utils").is_dir())
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import keras
from keras import layers


def max_pool(x, size=2):
    """x: (H, W, C), H and W divisible by size -> (H/size, W/size, C)"""
    H, W, C = x.shape
    #>> TODO: reshape to (H//size, size, W//size, size, C) and take max over axes (1, 3)
    return x.reshape(H // size, size, W // size, size, C).max(axis=(1, 3))
    #<<


def avg_pool(x, size=2):
    H, W, C = x.shape
    #>> TODO
    return x.reshape(H // size, size, W // size, size, C).mean(axis=(1, 3))
    #<<


def global_avg_pool(x):
    #>> TODO: (H, W, C) -> (C,)
    return x.mean(axis=(0, 1))
    #<<


def conv_params(kh, kw, c_in, filters, bias=True):
    #>> TODO
    return (kh * kw * c_in + (1 if bias else 0)) * filters
    #<<


def conv_multiplications(h_out, w_out, filters, kh, kw, c_in):
    """Multiplications for one image: every output value needs kh·kw·c_in of them."""
    #>> TODO
    return h_out * w_out * filters * kh * kw * c_in
    #<<


def activation_megabytes(h, w, filters, bits=32):
    """Memory for one layer's output for one image, in MB (1 MB = 1024·1024 bytes)."""
    #>> TODO: values × bits / 8 bytes, then / 1024²
    return h * w * filters * bits / 8 / 1024 ** 2
    #<<


def dense_params(n_in, units):
    #>> TODO
    return (n_in + 1) * units
    #<<


if __name__ == "__main__":
    x = np.arange(16, dtype=float).reshape(4, 4, 1)
    assert max_pool(x)[..., 0].tolist() == [[5, 7], [13, 15]]
    assert avg_pool(x)[..., 0].tolist() == [[2.5, 4.5], [10.5, 12.5]]
    assert global_avg_pool(np.ones((7, 7, 1280))).shape == (1280,)

    # Numbers from class
    assert conv_params(3, 3, 3, 1) == 28            # one RGB kernel + bias (Session 86 §5)
    assert conv_params(3, 3, 3, 32, bias=False) == 864   # MobileNetV2 first conv (Session 86 §6)
    assert dense_params(1280, 5) == 6405            # the flower head (Session 86 §6)

    # Memory and compute: the Module 8 slide
    assert conv_params(5, 5, 3, 200) == 15_200
    assert conv_multiplications(150, 100, 200, 5, 5, 3) == 225_000_000
    mb = activation_megabytes(150, 100, 200)
    assert abs(mb - 11.4) < 0.05, mb
    print(f"one 5x5 conv layer: 15,200 params, 225M multiplications, {mb:.1f} MB of output per image")
    print(f"  ...for a training batch of 100 images that output alone is {100 * mb / 1024:.1f} GB")

    # The Fashion-MNIST CNN from Session 87-DNN §3 — predict every shape and count, then compare
    model = keras.Sequential([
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
    model.summary()
    #>> TODO: write your predicted parameter count per layer (use conv_params / dense_params; pooling and flatten = 0)
    predicted = [conv_params(3, 3, 1, 32), 0, conv_params(3, 3, 32, 64), 0, conv_params(3, 3, 64, 128), 0,
                 dense_params(7 * 7 * 128, 64), dense_params(64, 10)]
    #<<
    assert predicted == [l.count_params() for l in model.layers], "compare your counts with model.summary()"
    assert model.layers[5].output.shape[-1] == 6272
    print("Step 21 passed — you can read model.summary() by hand")
    # THINK: Module 8 — why does training need far more memory than inference for the same model?
    # THINK: which layer holds most of the parameters? Why does GlobalAveragePooling instead of
    #        Flatten make MobileNet's head so small?
