"""
STEP 13 — Write your own Keras layer                      (class notes: Session 85 §1–§2)
-------------------------------------------------------------------------------------
A custom layer has four methods:
    __init__    when you create it          store settings (units, activation)
    build       once the input shape is known   create weights with self.add_weight
    call        every forward pass          inputs @ W + b, then the activation
    get_config  when saving the model       return the settings so it can be reloaded

Then Sandeep's challenge: "invent your own layers, for example y = a·x^b + c, then train and
compare test results. If something works which does not exist, give it your name."
"""
import os, sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "utils").is_dir())
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import keras
from keras import layers, ops
from utils.data import fashion_mnist, quick


@keras.saving.register_keras_serializable()
class MyDense(layers.Layer):
    def __init__(self, units, activation=None, **kwargs):
        super().__init__(**kwargs)
        #>> TODO: store units and keras.activations.get(activation)
        self.units = units
        self.activation = keras.activations.get(activation)
        #<<

    def build(self, input_shape):
        #>> TODO: self.w = self.add_weight(shape=(input_shape[-1], units), initializer="he_normal"); self.b = zeros of (units,)
        self.w = self.add_weight(shape=(input_shape[-1], self.units), initializer="he_normal", name="kernel")
        self.b = self.add_weight(shape=(self.units,), initializer="zeros", name="bias")
        #<<

    def call(self, inputs):
        #>> TODO
        return self.activation(ops.matmul(inputs, self.w) + self.b)
        #<<

    def get_config(self):
        #>> TODO: {**super().get_config(), "units": ..., "activation": keras.activations.serialize(...)}
        return {**super().get_config(), "units": self.units,
                "activation": keras.activations.serialize(self.activation)}
        #<<


@keras.saving.register_keras_serializable()
class PowerLayer(layers.Layer):
    """Element-wise  y = a·|x|^b + c  with one learnable a, b, c per feature. Your invention!"""

    def build(self, input_shape):
        n = input_shape[-1]
        #>> TODO: three weights of shape (n,): a starts at 1, b at 1, c at 0
        self.a = self.add_weight(shape=(n,), initializer="ones", name="a")
        self.b = self.add_weight(shape=(n,), initializer="ones", name="b")
        self.c = self.add_weight(shape=(n,), initializer="zeros", name="c")
        #<<

    def call(self, x):
        #>> TODO: a * (|x| + 1e-6) ** b + c
        return self.a * ops.power(ops.abs(x) + 1e-6, self.b) + self.c
        #<<


def build(hidden_layer):
    return keras.Sequential([keras.Input((784,)), MyDense(128, activation="relu"), hidden_layer, keras.layers.Dense(10)])


if __name__ == "__main__":
    layer = MyDense(5, activation="relu")
    out = layer(np.ones((2, 3), dtype="float32"))
    assert out.shape == (2, 5) and len(layer.trainable_weights) == 2
    assert MyDense.from_config(layer.get_config()).units == 5

    X_tr, y_tr, X_te, y_te = fashion_mnist(flatten=True)
    results = {}
    for name, hidden in [("MyDense", MyDense(64, activation="relu")), ("PowerLayer", PowerLayer())]:
        model = build(hidden)
        model.compile("adam", keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
        model.fit(X_tr, y_tr, epochs=2 if quick() else 8, batch_size=64, verbose=0)
        results[name] = model.evaluate(X_te, y_te, verbose=0)[1]
        print(f"{name:10s} test accuracy {results[name]:.3f}")

    path = Path(__file__).with_name("my_model.keras")
    model.save(path)                                   # works only because get_config / registration exist
    reloaded = keras.models.load_model(path)
    assert np.allclose(reloaded.predict(X_te[:5], verbose=0), model.predict(X_te[:5], verbose=0), atol=1e-5)
    path.unlink()
    print("Step 13 passed — saved and reloaded a model with your custom layers")
    # THINK: did PowerLayer beat a normal Dense layer? Try y = a·sin(b·x) + c. Note results in notes/part3.md.
