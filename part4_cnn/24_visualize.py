"""
STEP 24 — Look inside the CNN                             (class notes: Session 87-DNN §1, §3)
-------------------------------------------------------------------------------------
"First conv layer outputs are recognisable; deeper ones are not." See it yourself:
    1. the 32 learned 3x3 kernels of the first conv layer
    2. the feature maps each conv layer produces for one test image
    3. the test images the model gets wrong
Uses fashion_cnn.keras saved by step 22 (trains a quick one if it's missing).
"""
import os, sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "utils").is_dir())
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import keras
from utils.data import fashion_mnist, FASHION_CLASSES
from utils.plot import image_grid

MODEL_PATH = Path(__file__).with_name("fashion_cnn.keras")


def feature_maps(model, image):
    """Returns a list with the output of every Conv2D layer for ONE image of shape (28, 28, 1)."""
    conv_layers = [l for l in model.layers if isinstance(l, keras.layers.Conv2D)]
    # TODO: probe = keras.Model(model.inputs, [l.output for l in conv_layers]); return [m[0] for m in probe(image[None])]
    raise NotImplementedError("TODO: probe = keras.Model(model.inputs, [l.output for l in conv_layers]); return [m[0] for m in probe(image[None])]")


if __name__ == "__main__":
    X_tr, y_tr, X_te, y_te = fashion_mnist(flatten=False)
    if MODEL_PATH.exists():
        model = keras.models.load_model(MODEL_PATH)
    else:
        import importlib
        model = importlib.import_module("22_fashion_mnist_cnn").build_cnn()
        model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
        model.fit(X_tr[:5000], y_tr[:5000], epochs=2, verbose=0)

    kernels = model.layers[0].get_weights()[0]               # (3, 3, 1, 32)
    image_grid([kernels[..., 0, i] for i in range(32)], n=32, cmap="viridis")

    maps = feature_maps(model, X_te[0])
    assert [m.shape for m in maps] == [(28, 28, 32), (14, 14, 64), (7, 7, 128)]
    for m in maps:
        image_grid([m[..., i] for i in range(16)], n=16, cmap="viridis")

    pred = model.predict(X_te, verbose=0).argmax(1)
    wrong = np.where(pred != y_te)[0][:16]
    image_grid(X_te[wrong], [f"{FASHION_CLASSES[pred[i]]}\n(true {FASHION_CLASSES[y_te[i]]})" for i in wrong])
    print("Step 24 passed")
