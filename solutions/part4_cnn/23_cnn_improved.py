"""
STEP 23 — Improving the CNN                               (class notes: Session 87-DNN §3, §7, §8)
-------------------------------------------------------------------------------------
The class's improved model added four things. Add them and compare with step 22:
    1. data augmentation   RandomRotation(0.05) + RandomTranslation(0.1, 0.1)  (active only in training)
    2. BatchNormalization  after each Conv2D, before the ReLU
    3. Dropout             before the Dense layers
    4. ReduceLROnPlateau   lower the learning rate when val_loss stalls (+ EarlyStopping)
"""
import os, sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "utils").is_dir())
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import keras
from keras import layers, callbacks
from utils.data import fashion_mnist, quick


def conv_bn_relu(filters):
    # momentum=0.9: the running mean/var (used at prediction time) warm up faster than the default 0.99
    #>> TODO: return a list: [Conv2D(filters, 3, padding="same", use_bias=False), BatchNormalization(momentum=0.9), Activation("relu")]
    return [layers.Conv2D(filters, 3, padding="same", use_bias=False),
            layers.BatchNormalization(momentum=0.9), layers.Activation("relu")]
    #<<


def build_improved():
    #>> TODO: Input, RandomRotation, RandomTranslation, conv_bn_relu(32)x2, MaxPool, conv_bn_relu(64)x2, MaxPool, conv_bn_relu(128), GlobalAveragePooling2D, Dropout(0.3), Dense(10, softmax)
    return keras.Sequential([
        keras.Input((28, 28, 1)),
        layers.RandomRotation(0.05),
        layers.RandomTranslation(0.1, 0.1),
        *conv_bn_relu(32), *conv_bn_relu(32), layers.MaxPooling2D(2),
        *conv_bn_relu(64), *conv_bn_relu(64), layers.MaxPooling2D(2),
        *conv_bn_relu(128),
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.3),
        layers.Dense(10, activation="softmax"),
    ])
    #<<


if __name__ == "__main__":
    X_tr, y_tr, X_te, y_te = fashion_mnist(flatten=False)
    keras.utils.set_random_seed(0)
    model = build_improved()
    model.summary()
    model.compile(keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
    cbs = [callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1),
           callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)]
    model.fit(X_tr, y_tr, epochs=3 if quick() else 40, batch_size=64, validation_split=0.1,
              callbacks=cbs, verbose=2)
    acc = model.evaluate(X_te, y_te, verbose=0)[1]
    print(f"test accuracy {acc:.3f}  (step 22 got ~0.91; class: advanced CNNs 93%+)")
    assert acc > (0.60 if quick() else 0.92)
    print("Step 23 passed")
    # THINK: the augmentation layers do nothing in model.predict(). Why is that the right behaviour?
