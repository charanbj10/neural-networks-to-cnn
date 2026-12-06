"""
STEP 14 — Write Adam as a Keras optimizer                 (class notes: Session 85 §2, Session 87-DNN §5)
-------------------------------------------------------------------------------------
Subclass keras.optimizers.Optimizer:
    build(variables)                     create per-weight state (momentum m and velocity v)
    update_step(gradient, variable, lr)  apply one update to ONE variable
Plain gradient descent is literally   self.assign_sub(variable, lr * gradient).
You already wrote Adam in NumPy (part2 nn/optimizers.py) — this is the same maths in Keras ops.
"""
import os, sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "utils").is_dir())
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import keras
from keras import ops
from utils.data import fashion_mnist, quick


class MySGD(keras.optimizers.Optimizer):
    def update_step(self, gradient, variable, learning_rate):
        #>> TODO: one line with self.assign_sub
        self.assign_sub(variable, ops.cast(learning_rate, variable.dtype) * gradient)
        #<<


class MyAdam(keras.optimizers.Optimizer):
    def __init__(self, learning_rate=0.001, beta_1=0.9, beta_2=0.999, epsilon=1e-7, **kwargs):
        super().__init__(learning_rate=learning_rate, **kwargs)
        self.beta_1, self.beta_2, self.epsilon = beta_1, beta_2, epsilon

    def build(self, variables):
        if self.built:
            return
        super().build(variables)
        #>> TODO: self.m = [self.add_variable_from_reference(v, "m") for v in variables]; same for self.v
        self.m = [self.add_variable_from_reference(v, "m") for v in variables]
        self.v = [self.add_variable_from_reference(v, "v") for v in variables]
        #<<

    def update_step(self, gradient, variable, learning_rate):
        i = self._get_variable_index(variable)
        m, v = self.m[i], self.v[i]
        lr = ops.cast(learning_rate, variable.dtype)
        t = ops.cast(self.iterations + 1, variable.dtype)
        #>> TODO: m = b1*m + (1-b1)*g ; v = b2*v + (1-b2)*g² (self.assign); bias-correct with t; self.assign_sub(variable, ...)
        self.assign(m, self.beta_1 * m + (1 - self.beta_1) * gradient)
        self.assign(v, self.beta_2 * v + (1 - self.beta_2) * ops.square(gradient))
        m_hat = m / (1 - ops.power(self.beta_1, t))
        v_hat = v / (1 - ops.power(self.beta_2, t))
        self.assign_sub(variable, lr * m_hat / (ops.sqrt(v_hat) + self.epsilon))
        #<<


def train(optimizer, X, y, epochs):
    keras.utils.set_random_seed(0)
    model = keras.Sequential([keras.Input((784,)), keras.layers.Dense(64, activation="relu"), keras.layers.Dense(10)])
    model.compile(optimizer, keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
    h = model.fit(X, y, epochs=epochs, batch_size=128, verbose=0, shuffle=False)
    return model, h.history["loss"]


if __name__ == "__main__":
    X_tr, y_tr, X_te, y_te = fashion_mnist(flatten=True, n_train=3000)
    _, keras_loss = train(keras.optimizers.Adam(1e-3), X_tr, y_tr, 3)
    _, my_loss = train(MyAdam(1e-3), X_tr, y_tr, 3)
    _, sgd_loss = train(MySGD(learning_rate=0.1), X_tr, y_tr, 3)
    print("keras Adam:", np.round(keras_loss, 4))
    print("your  Adam:", np.round(my_loss, 4))
    print("your  SGD :", np.round(sgd_loss, 4))
    # Keras folds the bias correction into the learning rate, so epsilon sits in a slightly
    # different place: expect agreement to ~0.1-1%, not to the last digit.
    assert np.allclose(keras_loss, my_loss, rtol=1e-2), "your Adam should match Keras' Adam closely"
    assert sgd_loss[-1] < sgd_loss[0]
    print("Step 14 passed")
    # CHALLENGE (Sandeep's 2020 blog idea): average the gradient with the previous one whenever
    # the sign flips. Does it help? Even a failed experiment teaches you how optimizers work.
