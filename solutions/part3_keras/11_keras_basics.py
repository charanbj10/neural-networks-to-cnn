"""
STEP 11 — Keras: Sequential vs Functional API             (class notes: Session 85 §2, Session 86 §2)
-------------------------------------------------------------------------------------
Everything you built in Part 2 exists in Keras:
    your nn.Dense          -> keras.layers.Dense          your nn.Sequential.fit -> model.fit
    your SoftmaxCrossEntropy -> SparseCategoricalCrossentropy(from_logits=True)
"Sequential" just means layers stacked in order — nothing to do with sequence data.
The Functional API wires layers like a graph: branches, several inputs or outputs.

Output layer rules (Session 86 §2):
    regression          -> one neuron per value, NO activation, loss "mse"
    binary              -> 1 neuron, sigmoid, loss "binary_crossentropy"
    multi-label binary  -> one neuron per label, sigmoid, loss "binary_crossentropy"
    multi-class         -> one neuron per class, softmax, loss "sparse_categorical_crossentropy"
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


def sequential_mlp():
    #>> TODO: keras.Sequential([Input((784,)), Dense(256, relu), Dense(128, relu), Dense(10)])  — logits out
    return keras.Sequential([
        keras.Input((784,)),
        layers.Dense(256, activation="relu", kernel_initializer="he_normal"),
        layers.Dense(128, activation="relu", kernel_initializer="he_normal"),
        layers.Dense(10),
    ])
    #<<


def functional_mlp():
    """The same network written with the Functional API."""
    #>> TODO: inputs = keras.Input((784,)); x = Dense(...)(inputs); ...; return keras.Model(inputs, outputs)
    inputs = keras.Input((784,))
    x = layers.Dense(256, activation="relu", kernel_initializer="he_normal")(inputs)
    x = layers.Dense(128, activation="relu", kernel_initializer="he_normal")(x)
    outputs = layers.Dense(10)(x)
    return keras.Model(inputs, outputs)
    #<<


def output_head(problem, n):
    """Return (activation, loss) for the output layer. problem in
    {"regression", "binary", "multilabel", "multiclass"}; n = number of outputs."""
    #>> TODO: use the table in the docstring at the top
    return {"regression": (None, "mse"),
            "binary": ("sigmoid", "binary_crossentropy"),
            "multilabel": ("sigmoid", "binary_crossentropy"),
            "multiclass": ("softmax", "sparse_categorical_crossentropy")}[problem]
    #<<


def two_headed_model():
    """Functional API with TWO outputs from one photo-like input of 64 features (Session 86 §2:
    'mixed problems are built with the functional API'): age (regression) and glasses? (binary)."""
    inputs = keras.Input((64,))
    x = layers.Dense(32, activation="relu")(inputs)
    #>> TODO: two Dense outputs named "age" and "glasses" using output_head(); return keras.Model(inputs, [age, glasses])
    age = layers.Dense(1, activation=output_head("regression", 1)[0], name="age")(x)
    glasses = layers.Dense(1, activation=output_head("binary", 1)[0], name="glasses")(x)
    return keras.Model(inputs, [age, glasses])
    #<<


if __name__ == "__main__":
    a, b = sequential_mlp(), functional_mlp()
    assert a.count_params() == b.count_params() == 784 * 256 + 256 + 256 * 128 + 128 + 128 * 10 + 10
    assert output_head("multiclass", 10) == ("softmax", "sparse_categorical_crossentropy")
    assert output_head("regression", 1)[0] is None
    m = two_headed_model()
    assert [o.shape[-1] for o in m.outputs] == [1, 1]
    a.summary()

    X_tr, y_tr, X_te, y_te = fashion_mnist(flatten=True)
    a.compile(optimizer="adam", metrics=["accuracy"],
              loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    a.fit(X_tr, y_tr, epochs=2 if quick() else 10, batch_size=64, validation_split=0.1, verbose=2)
    acc = a.evaluate(X_te, y_te, verbose=0)[1]
    print(f"test accuracy {acc:.3f}  (compare with your NumPy MLP from step 10)")
    assert acc > (0.75 if quick() else 0.87)

    logits = a.predict(X_te[:1], verbose=0)
    print("raw outputs (logits) — can be negative:", logits.round(1))
    print("softmax -> probabilities:", keras.ops.softmax(logits).numpy().round(3))
    print("Step 11 passed")
    # THINK: Session 86 §6 — why were the flower predictions negative? What does from_logits=True do?
