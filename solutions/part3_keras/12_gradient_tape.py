"""
STEP 12 — tf.GradientTape: autograd + your own training loop    (class notes: Session 85 §2)
-------------------------------------------------------------------------------------
GradientTape records the forward pass and gives you gradients of the loss w.r.t. any variable.
That's what model.fit() uses internally. Two exercises:
  A) Redo step 5 (logistic regression) with tf.Variables and check the tape's gradient equals
     YOUR hand-derived formula  dL/dw = X.T @ (p − y) / N.
  B) Write the training loop model.fit() hides from you.
"""
import os, sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "utils").is_dir())
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import tensorflow as tf
import keras
from utils.data import blobs, fashion_mnist, quick

# ---------- A) gradients: tape vs your formula ----------
X, y = blobs()
X = X.astype(np.float32); y = y.astype(np.float32)
w = tf.Variable(np.random.randn(2).astype(np.float32))
b = tf.Variable(0.1)

#>> TODO: inside "with tf.GradientTape() as tape:" compute p = sigmoid(X @ w + b) and the BCE loss; then dw, db = tape.gradient(loss, [w, b])
with tf.GradientTape() as tape:
    p = tf.sigmoid(tf.linalg.matvec(X, w) + b)
    loss = -tf.reduce_mean(y * tf.math.log(p) + (1 - y) * tf.math.log(1 - p))
dw, db = tape.gradient(loss, [w, b])
#<<

p_np = 1 / (1 + np.exp(-(X @ w.numpy() + b.numpy())))
my_dw = X.T @ (p_np - y) / len(y)
assert np.allclose(dw.numpy(), my_dw, atol=1e-5), "the tape and your formula disagree"
print("A) tape gradient == hand-derived gradient:", dw.numpy().round(4), my_dw.round(4))

# ---------- B) a custom training loop ----------
X_tr, y_tr, X_te, y_te = fashion_mnist(flatten=True)
model = keras.Sequential([keras.Input((784,)), keras.layers.Dense(128, activation="relu"), keras.layers.Dense(10)])
loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
optimizer = keras.optimizers.Adam(1e-3)
dataset = tf.data.Dataset.from_tensor_slices((X_tr, y_tr)).shuffle(10_000).batch(64)


@tf.function            # compiles the step into a graph: same result, much faster
def train_step(xb, yb):
    #>> TODO: tape -> logits = model(xb, training=True), loss; grads = tape.gradient(loss, model.trainable_variables); optimizer.apply(grads, model.trainable_variables); return loss
    with tf.GradientTape() as tape:
        logits = model(xb, training=True)
        loss = loss_fn(yb, logits)
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply(grads, model.trainable_variables)
    return loss
    #<<


for epoch in range(2 if quick() else 5):
    losses = [float(train_step(xb, yb)) for xb, yb in dataset]
    acc = float(np.mean(np.argmax(model(X_te), axis=1) == y_te))
    print(f"B) epoch {epoch + 1}: loss {np.mean(losses):.4f}  test acc {acc:.3f}")
assert acc > (0.75 if quick() else 0.85)
print("Step 12 passed")
# TRY: add gradient clipping inside train_step: grads, _ = tf.clip_by_global_norm(grads, 1.0)
