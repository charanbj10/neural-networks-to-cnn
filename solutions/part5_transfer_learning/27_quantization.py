"""
STEP 27 — Smaller models: quantization                    (class notes: Session 87-DNN §6)
-------------------------------------------------------------------------------------
Store weights with fewer bits: 32-bit float -> 8-bit or 4-bit integers (binarization = 1 bit).
Symmetric quantization of a weight tensor w with b bits:
    levels = 2^(b−1) − 1                     (127 for 8 bits, 7 for 4 bits)
    scale  = max(|w|) / levels
    q      = round(w / scale)  as integers in [−levels, levels]
    w_back = q · scale                        ("dequantize" to run the model)
Class point: "you must retrain after quantizing" — fine-tune briefly, then quantize again.
"""
import os, sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "utils").is_dir())
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import keras
from utils.data import fashion_mnist, quick


def quantize(w, bits):
    """Returns (q integers as int8, scale)."""
    #>> TODO: formulas in the docstring
    levels = 2 ** (bits - 1) - 1
    scale = np.abs(w).max() / levels
    q = np.clip(np.round(w / scale), -levels, levels).astype(np.int8)
    return q, scale
    #<<


def dequantize(q, scale):
    #>> TODO
    return q.astype(np.float32) * scale
    #<<


def binarize(w):
    """1 bit per weight: sign(w) times the mean |w| (keeps the overall size of the weights)."""
    #>> TODO
    return np.where(w >= 0, 1.0, -1.0).astype(np.float32) * np.abs(w).mean()
    #<<


def quantized_copy(model, fn):
    """Clone the model and replace every kernel (not biases) with fn(kernel)."""
    clone = keras.models.clone_model(model)
    clone.set_weights([fn(w) if w.ndim > 1 else w for w in model.get_weights()])
    clone.compile("adam", keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
    return clone


if __name__ == "__main__":
    w = np.array([-1.0, -0.5, 0.0, 0.25, 1.0], dtype=np.float32)
    q, s = quantize(w, 8)
    assert q.dtype == np.int8 and q.tolist() == [-127, -64, 0, 32, 127]
    assert np.abs(dequantize(q, s) - w).max() <= s / 2 + 1e-7

    X_tr, y_tr, X_te, y_te = fashion_mnist(flatten=True)
    keras.utils.set_random_seed(0)
    model = keras.Sequential([keras.Input((784,)), keras.layers.Dense(256, activation="relu"),
                              keras.layers.Dense(128, activation="relu"), keras.layers.Dense(10)])
    model.compile("adam", keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
    model.fit(X_tr, y_tr, epochs=2 if quick() else 8, batch_size=64, verbose=0)

    n = model.count_params()
    print(f"{'version':16s} {'size':>9s}  test acc")
    base_acc = model.evaluate(X_te, y_te, verbose=0)[1]
    print(f"{'float32':16s} {n * 4 / 1024:7.0f}KB  {base_acc:.3f}")
    accs = {}
    for name, bits, fn in [("int8", 8, lambda k: dequantize(*quantize(k, 8))),
                           ("int4", 4, lambda k: dequantize(*quantize(k, 4))),
                           ("int2", 2, lambda k: dequantize(*quantize(k, 2))),
                           ("binary (1 bit)", 1, binarize)]:
        accs[name] = quantized_copy(model, fn).evaluate(X_te, y_te, verbose=0)[1]
        print(f"{name:16s} {n * bits / 8 / 1024:7.0f}KB  {accs[name]:.3f}")
    assert abs(accs["int8"] - base_acc) < 0.01, "8-bit should lose almost nothing"

    # "Retrain after quantizing": start from the 2-bit weights, fine-tune 1 epoch, quantize again
    q2 = quantized_copy(model, lambda k: dequantize(*quantize(k, 2)))
    q2.fit(X_tr, y_tr, epochs=1, batch_size=64, verbose=0)
    retrained = quantized_copy(q2, lambda k: dequantize(*quantize(k, 2))).evaluate(X_te, y_te, verbose=0)[1]
    print(f"int2 after retraining: {retrained:.3f}  (was {accs['int2']:.3f})")
    print("Step 27 passed")
    # THINK: 64-bit -> 16-bit is 4x smaller (4 GB -> 1 GB). Why do LLMs like Llama ship 4-bit versions?
