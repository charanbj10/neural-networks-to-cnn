"""
STEP 30 (OPTIONAL) — Other convolutions: Conv1D and transposed convolution   (CNN Study Guide, Module 14)
-------------------------------------------------------------------------------------
Conv1D: the same slide-multiply-add, along ONE axis. Input (timesteps, channels), kernel (k, channels).
        Good for time series, audio and text: a kernel of size 5 looks at 5 neighbouring timesteps.

Conv2DTranspose ("deconvolution", Session 86 §5): runs convolution in reverse to ENLARGE a map.
        output size = (n − 1)·stride + k − 2·pad;  with padding="same": n · stride
        7x7 -> 14x14 -> 28x28 with two stride-2 layers. Used in image generation, segmentation
        (U-Net) and autoencoders: encoder shrinks the image, decoder grows it back.

Object detection, briefly: a classifier says WHAT; a detector also says WHERE, with bounding boxes
(x, y, width, height) + a class + a confidence. SSD and YOLO are fully convolutional: the last
feature map is a grid, and each cell predicts a few boxes relative to fixed "anchor" shapes, all in
one forward pass. Overlapping boxes for the same object are merged with non-max suppression
(keep the most confident box, drop others whose overlap (IoU) with it is high).
"""
import os, sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "utils").is_dir())
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import keras
from keras import layers
from utils.data import fashion_mnist, quick
from utils.plot import image_grid


def make_waves(n=2000, length=100, seed=0):
    """Toy time series: class 0 = noisy sine wave, class 1 = noisy square wave. Returns X (n, length, 1), y (n,)."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, length)
    freq = rng.uniform(2, 6, n)[:, None]
    phase = rng.uniform(0, 2 * np.pi, n)[:, None]
    y = rng.integers(0, 2, n)
    sine = np.sin(2 * np.pi * freq * t + phase)
    X = np.where(y[:, None] == 0, sine, np.sign(sine)) + rng.normal(0, 0.3, (n, length))
    return X[..., None].astype("float32"), y


def conv1d_classifier(length=100):
    #>> TODO: Input((length, 1)) -> Conv1D(16, 5, relu) -> MaxPooling1D(2) -> Conv1D(32, 5, relu) -> GlobalAveragePooling1D -> Dense(1, sigmoid)
    return keras.Sequential([
        keras.Input((length, 1)),
        layers.Conv1D(16, 5, activation="relu"), layers.MaxPooling1D(2),
        layers.Conv1D(32, 5, activation="relu"),
        layers.GlobalAveragePooling1D(),
        layers.Dense(1, activation="sigmoid"),
    ])
    #<<


def transposed_output_size(n, k, stride, pad=0):
    #>> TODO: formula from the docstring
    return (n - 1) * stride + k - 2 * pad
    #<<


def autoencoder():
    """28x28x1 -> encoder (two stride-2 convs) -> 7x7x32 -> decoder (two stride-2 Conv2DTranspose) -> 28x28x1"""
    inputs = keras.Input((28, 28, 1))
    x = layers.Conv2D(16, 3, strides=2, padding="same", activation="relu")(inputs)    # 14x14x16
    code = layers.Conv2D(32, 3, strides=2, padding="same", activation="relu")(x)      # 7x7x32
    #>> TODO: Conv2DTranspose(16, 3, strides=2, same, relu) -> Conv2DTranspose(1, 3, strides=2, same, sigmoid)
    x = layers.Conv2DTranspose(16, 3, strides=2, padding="same", activation="relu")(code)   # 14x14x16
    outputs = layers.Conv2DTranspose(1, 3, strides=2, padding="same", activation="sigmoid")(x)  # 28x28x1
    #<<
    return keras.Model(inputs, outputs)


if __name__ == "__main__":
    # 1. Conv1D on a time series
    X, y = make_waves()
    keras.utils.set_random_seed(0)
    clf = conv1d_classifier()
    clf.compile("adam", "binary_crossentropy", metrics=["accuracy"])
    clf.fit(X[:1600], y[:1600], epochs=5 if quick() else 15, batch_size=32, verbose=0)
    acc = clf.evaluate(X[1600:], y[1600:], verbose=0)[1]
    print(f"Conv1D sine vs square: test accuracy {acc:.3f}")
    assert acc > 0.9
    assert clf.layers[0].kernel.shape == (5, 1, 16), "a Conv1D kernel is (k, channels_in, filters)"

    # 2. Transposed convolution: 7x7 -> 28x28
    assert transposed_output_size(7, 3, 2, pad=1) == 13 and transposed_output_size(7, 2, 2) == 14
    ae = autoencoder()
    assert ae.layers[2].output.shape[1:] == (7, 7, 32) and ae.output.shape[1:] == (28, 28, 1)
    X_tr, _, X_te, _ = fashion_mnist(flatten=False)
    ae.compile("adam", "mse")
    ae.fit(X_tr, X_tr, epochs=2 if quick() else 10, batch_size=128, verbose=0)
    mse = ae.evaluate(X_te, X_te, verbose=0)
    baseline = float(np.mean((X_te - X_tr.mean(axis=0)) ** 2))       # "predict the average image"
    print(f"autoencoder reconstruction MSE {mse:.4f}   vs average-image baseline {baseline:.4f}")
    assert mse < baseline / 2
    print("Step 30 passed")
    recon = ae.predict(X_te[:8], verbose=0)
    image_grid(np.concatenate([X_te[:8], recon]), n=16)              # top: originals, bottom: rebuilt from 7x7x32
    # THINK: the 7x7x32 code has 1,568 numbers vs 784 pixels — not a compression. Shrink it to
    #        7x7x4 and look at the reconstructions again.
