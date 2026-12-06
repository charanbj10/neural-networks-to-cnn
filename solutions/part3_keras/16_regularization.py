"""
STEP 16 — Fighting overfitting                            (class notes: Session 87-DNN §7–§8)
-------------------------------------------------------------------------------------
Train a big network on only 2,000 images so it overfits, then add one fix at a time:
    a) Dropout(0.3) after each hidden layer        (training only, never at prediction time)
    b) L2 weight penalty: kernel_regularizer=keras.regularizers.l2(1e-4)
    c) EarlyStopping(patience=5, restore_best_weights=True)   ("stretch pants": slightly too big + early stop)
    d) ReduceLROnPlateau(factor=0.5, patience=3)   (lower the learning rate when progress stalls)
Measure the train−validation accuracy GAP: overfitting = a big gap.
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

EPOCHS = 15 if quick() else 60


def big_mlp(dropout=0.0, l2=0.0):
    reg = keras.regularizers.l2(l2) if l2 else None
    model = keras.Sequential([keras.Input((784,))])
    #>> TODO: 3 x [Dense(512, relu, he_normal, kernel_regularizer=reg) (+ Dropout(dropout) if dropout)] then Dense(10)
    for _ in range(3):
        model.add(layers.Dense(512, activation="relu", kernel_initializer="he_normal", kernel_regularizer=reg))
        if dropout:
            model.add(layers.Dropout(dropout))
    model.add(layers.Dense(10))
    #<<
    model.compile("adam", keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
    return model


def run(name, model, cbs=()):
    keras.utils.set_random_seed(0)
    h = model.fit(X_tr, y_tr, validation_data=(X_val, y_val), epochs=EPOCHS, batch_size=64,
                  callbacks=list(cbs), verbose=0)
    train_acc = model.evaluate(X_tr, y_tr, verbose=0)[1]
    val_acc = model.evaluate(X_val, y_val, verbose=0)[1]
    print(f"{name:22s} epochs {len(h.history['loss']):3d}  train {train_acc:.3f}  val {val_acc:.3f}  gap {train_acc - val_acc:+.3f}")
    return train_acc - val_acc, val_acc


if __name__ == "__main__":
    X_all, y_all, X_te, y_te = fashion_mnist(flatten=True, n_train=12_000)
    X_tr, y_tr = X_all[:2000], y_all[:2000]
    X_val, y_val = X_all[2000:7000], y_all[2000:7000]

    gaps = {}
    gaps["baseline"] = run("baseline", big_mlp())
    gaps["dropout"] = run("a) dropout 0.3", big_mlp(dropout=0.3))
    gaps["l2"] = run("b) L2 1e-4", big_mlp(l2=1e-4))
    #>> TODO: c) early stopping on val_loss (patience 5, restore best) and d) ReduceLROnPlateau, each on a fresh big_mlp()
    gaps["early"] = run("c) early stopping", big_mlp(),
                        [callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)])
    gaps["plateau"] = run("d) reduce LR on plateau", big_mlp(),
                          [callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3)])
    #<<
    assert gaps["baseline"][0] > 0.08, "the baseline should overfit (train >> val)"
    assert gaps["dropout"][0] < gaps["baseline"][0], "dropout should shrink the gap"
    print("Step 16 passed")
    # THINK: which fix gave the best VALIDATION accuracy (not the smallest gap)? Are those the same?
