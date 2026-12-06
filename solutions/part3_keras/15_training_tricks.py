"""
STEP 15 — Training deep networks: the fixes, measured      (class notes: Session 85 §5–§6)
-------------------------------------------------------------------------------------
A 12-hidden-layer network on Fashion-MNIST, trained 4 ways:
    1. sigmoid + glorot              (the "before 2010" setup — vanishing gradients)
    2. relu    + he_normal
    3. selu    + lecun_normal        ("SELU if you have compute")
    4. relu    + he_normal + BatchNormalization (after Dense, before the activation)
Plus gradient clipping: optimizer = keras.optimizers.Adam(clipnorm=1.0) clips the NORM.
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

DEPTH, WIDTH = 12, 100        # "keep the same number of neurons in every hidden layer"


def deep_mlp(activation, initializer, batchnorm=False):
    model = keras.Sequential([keras.Input((784,))])
    #>> TODO: DEPTH times add Dense(WIDTH, kernel_initializer=initializer) then (BatchNormalization if batchnorm) then Activation(activation); finish with Dense(10)
    for _ in range(DEPTH):
        model.add(layers.Dense(WIDTH, kernel_initializer=initializer, use_bias=not batchnorm))
        if batchnorm:
            model.add(layers.BatchNormalization())
        model.add(layers.Activation(activation))
    model.add(layers.Dense(10))
    #<<
    return model


if __name__ == "__main__":
    X_tr, y_tr, X_te, y_te = fashion_mnist(flatten=True, n_train=10_000 if quick() else None)
    setups = {
        "sigmoid + glorot":     ("sigmoid", "glorot_uniform", False),
        "relu + he":            ("relu", "he_normal", False),
        "selu + lecun":         ("selu", "lecun_normal", False),
        "relu + he + batchnorm": ("relu", "he_normal", True),
    }
    results = {}
    for name, (act, init, bn) in setups.items():
        keras.utils.set_random_seed(0)
        model = deep_mlp(act, init, bn)
        model.compile(keras.optimizers.SGD(learning_rate=0.01, clipnorm=1.0),
                      keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
        model.fit(X_tr, y_tr, epochs=3 if quick() else 10, batch_size=64, verbose=0)
        results[name] = model.evaluate(X_te, y_te, verbose=0)[1]
        print(f"{name:24s} test accuracy {results[name]:.3f}")

    assert deep_mlp("relu", "he_normal").count_params() == 784 * 100 + 100 + 11 * (100 * 100 + 100) + 1010
    assert results["relu + he"] > results["sigmoid + glorot"] + 0.1, "plain SGD + deep sigmoid should barely learn"
    print("Step 15 passed")
    # THINK: why does BatchNormalization make the Dense bias unnecessary (use_bias=False)?
    #        (Hint: BN subtracts the mean, then adds its own learnable shift β.)
