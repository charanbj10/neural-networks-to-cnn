"""
STEP 29 (OPTIONAL) — Self-supervised pre-training          (class notes: Session 87-DNN §4)
-------------------------------------------------------------------------------------
Labelled data is scarce; unlabelled data is cheap. So first train on a task whose labels come FREE,
then fine-tune on the real task with the few labels you have (that's how GPT was built:
next-word prediction first, Q&A data second).

Pretext task here: rotate every unlabelled image by 0, 90, 180 or 270 degrees and train the network
to predict the rotation (4 classes). To answer, it has to learn what sleeves, soles and collars look
like — exactly the features the real task needs.

    1. pre-train: encoder + Dense(4) on rotated, UNLABELLED images
    2. fine-tune: same encoder + new Dense(10) on only 500 LABELLED images
       (the usual transfer recipe: train only the new head first, then unfreeze everything with
        a small learning rate so the pre-trained features are adjusted, not overwritten)
    3. baseline:  identical network and recipe, but starting from random weights
Expect a few points of gain with 500 labels; the gain shrinks as you add labels.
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

N_LABELS = 500


def make_rotation_task(X, seed=0):
    """X: (N, 28, 28, 1) -> (X_rot, y_rot): each image once at a random rotation k in {0,1,2,3}
    (k quarter-turns, np.rot90 on axes (1, 2)); y_rot = k."""
    rng = np.random.default_rng(seed)
    k = rng.integers(0, 4, len(X))
    #>> TODO: X_rot = copy of X; for each r in 0..3 rotate the images where k == r by r quarter-turns
    X_rot = X.copy()
    for r in range(4):
        X_rot[k == r] = np.rot90(X[k == r], r, axes=(1, 2))
    #<<
    return X_rot, k


def encoder():
    """Shared feature extractor: (28, 28, 1) -> 128 features."""
    #>> TODO: Sequential: Input, Conv(32,3,relu,same), MaxPool, Conv(64,3,relu,same), MaxPool, Conv(128,3,relu,same), GlobalAveragePooling2D
    return keras.Sequential([
        keras.Input((28, 28, 1)),
        layers.Conv2D(32, 3, activation="relu", padding="same"), layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu", padding="same"), layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation="relu", padding="same"),
        layers.GlobalAveragePooling2D(),
    ], name="encoder")
    #<<


def classifier(enc, n_classes):
    return keras.Sequential([enc, layers.Dense(n_classes, activation="softmax")])


def train_on_few_labels(enc, X, y, X_te, y_te, head_epochs=10, tune_epochs=20):
    """Phase 1: encoder frozen, train the new Dense(10) head. Phase 2: unfreeze, Adam(3e-4)."""
    model = classifier(enc, 10)
    #>> TODO: enc.trainable = False; compile Adam(1e-3); fit head_epochs. Then enc.trainable = True; recompile Adam(3e-4); fit tune_epochs. (batch_size 32, verbose 0)
    enc.trainable = False
    model.compile(keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(X, y, epochs=head_epochs, batch_size=32, verbose=0)
    enc.trainable = True
    model.compile(keras.optimizers.Adam(3e-4), "sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(X, y, epochs=tune_epochs, batch_size=32, verbose=0)
    #<<
    return model.evaluate(X_te, y_te, verbose=0)[1]


if __name__ == "__main__":
    X_tr, y_tr, X_te, y_te = fashion_mnist(flatten=False, n_train=20_000 if quick() else None)
    X_unlabelled = X_tr[N_LABELS:]                         # we pretend these have no labels
    X_few, y_few = X_tr[:N_LABELS], y_tr[:N_LABELS]

    X_rot, y_rot = make_rotation_task(X_unlabelled[:4])
    assert np.array_equal(X_rot[y_rot == 0], X_unlabelled[:4][y_rot == 0])
    i = int(np.argmax(y_rot == 1)) if (y_rot == 1).any() else None
    if i is not None:
        assert np.array_equal(X_rot[i], np.rot90(X_unlabelled[i], 1, axes=(0, 1)))

    # 1. pre-train on the free labels
    keras.utils.set_random_seed(0)
    enc = encoder()
    X_rot, y_rot = make_rotation_task(X_unlabelled)
    #>> TODO: pretext = classifier(enc, 4); compile (adam, sparse CE, accuracy); fit on (X_rot, y_rot), validation_split=0.1
    pretext = classifier(enc, 4)
    pretext.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    h = pretext.fit(X_rot, y_rot, epochs=4 if quick() else 8, batch_size=128, validation_split=0.1, verbose=2)
    #<<
    print(f"rotation accuracy {h.history['val_accuracy'][-1]:.3f}  (chance = 0.25)")

    # 2. fine-tune vs 3. from scratch, both on 500 labels
    keras.utils.set_random_seed(1)
    acc_pre = train_on_few_labels(enc, X_few, y_few, X_te, y_te)
    keras.utils.set_random_seed(1)
    acc_scratch = train_on_few_labels(encoder(), X_few, y_few, X_te, y_te)
    print(f"with {N_LABELS} labels:  from scratch {acc_scratch:.3f}   pre-trained {acc_pre:.3f}")
    assert h.history["val_accuracy"][-1] > 0.6, "the encoder should learn to predict rotations"
    assert acc_pre > acc_scratch + 0.02, "pre-training on free labels should help when labels are scarce"
    print("Step 29 passed")
    # TRY: skip phase 1 and fine-tune everything at Adam(1e-3) from the start. What happens to the gain?
    # TRY: N_LABELS = 5000. Does the gap between pre-trained and scratch shrink? Why?
