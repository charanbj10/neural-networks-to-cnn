"""
STEP 16 — Fighting overfitting                            (class notes: Session 87-DNN §7–§8)
-------------------------------------------------------------------------------------
Train a big network on only 2,000 images so it overfits, then add one fix at a time:
    a) Dropout(0.3) after each hidden layer        (training only, never at prediction time)
    b) L2 weight penalty: kernel_regularizer=keras.regularizers.l2(1e-4)
    c) EarlyStopping(patience=5, restore_best_weights=True)   ("stretch pants": slightly too big + early stop)
    d) ReduceLROnPlateau(factor=0.5, patience=3)   (lower the learning rate when progress stalls)
    e) L1 penalty: keras.regularizers.l1(1e-4) pushes many weights to EXACTLY ~0 (sparsity, which
       Session 87-DNN §6 uses to shrink models) — count the near-zero weights
    f) max-norm: kernel_constraint=keras.constraints.MaxNorm(2.0) caps each neuron's weight vector
Measure the train−validation accuracy GAP: overfitting = a big gap.

Part 2 of this step — imbalanced classes (Session 86 §3): when one class is rare, accuracy lies.
    stratified split  -> train and validation keep the same class proportions
    class_weight      -> errors on the rare class cost more in the loss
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


def big_mlp(dropout=0.0, l2=0.0, l1=0.0, max_norm=None):
    reg = keras.regularizers.l2(l2) if l2 else (keras.regularizers.l1(l1) if l1 else None)
    constraint = keras.constraints.MaxNorm(max_norm) if max_norm else None
    model = keras.Sequential([keras.Input((784,))])
    #>> TODO: 3 x [Dense(512, relu, he_normal, kernel_regularizer=reg, kernel_constraint=constraint) (+ Dropout(dropout) if dropout)] then Dense(10)
    for _ in range(3):
        model.add(layers.Dense(512, activation="relu", kernel_initializer="he_normal",
                               kernel_regularizer=reg, kernel_constraint=constraint))
        if dropout:
            model.add(layers.Dropout(dropout))
    model.add(layers.Dense(10))
    #<<
    model.compile("adam", keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
    return model


def near_zero_fraction(model, tol=1e-3):
    """Share of Dense kernel weights with |w| < tol."""
    #>> TODO: concatenate every 2-D weight (kernels) flattened, return mean(|w| < tol)
    w = np.concatenate([v.ravel() for v in model.get_weights() if v.ndim == 2])
    return float(np.mean(np.abs(w) < tol))
    #<<


def stratified_split(y, val_frac=0.2, seed=0):
    """Return (train_idx, val_idx) so every class keeps the same share in both parts."""
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    #>> TODO: for each class c: shuffle np.where(y == c)[0], put the first val_frac of them in val, the rest in train
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        n_val = int(round(len(idx) * val_frac))
        val_idx.extend(idx[:n_val]); train_idx.extend(idx[n_val:])
    #<<
    return np.array(train_idx), np.array(val_idx)


def balanced_class_weight(y):
    """{class: weight} with weight = N / (n_classes · count(class)) — rare classes weigh more."""
    #>> TODO
    classes, counts = np.unique(y, return_counts=True)
    return {int(c): len(y) / (len(classes) * n) for c, n in zip(classes, counts)}
    #<<


def recall(model, X, y, cls):
    pred = model.predict(X, verbose=0).argmax(1)
    return float((pred[y == cls] == cls).mean())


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
    baseline_model, l1_model = big_mlp(), big_mlp(l1=1e-4)
    gaps["l1"] = run("e) L1 1e-4", l1_model)
    run("   (baseline again)", baseline_model)
    gaps["maxnorm"] = run("f) max-norm 2.0", big_mlp(max_norm=2.0))
    z_base, z_l1 = near_zero_fraction(baseline_model), near_zero_fraction(l1_model)
    print(f"near-zero weights (|w| < 1e-3): baseline {z_base:.1%}   L1 {z_l1:.1%}  <- prunable")

    assert gaps["baseline"][0] > 0.05, "the baseline should overfit (train >> val)"
    assert gaps["dropout"][0] < gaps["baseline"][0], "dropout should shrink the gap"
    assert z_l1 > 3 * z_base, "L1 should push many more weights to ~0 than no penalty"

    # ---------- imbalanced data: 'Shirt' (class 6) becomes rare ----------
    RARE = 6
    keep = (y_all != RARE) | (np.arange(len(y_all)) % 20 == 0)       # keep only 5% of shirts
    X_imb, y_imb = X_all[keep], y_all[keep]
    tr, va = stratified_split(y_imb, 0.2)
    share = lambda idx: np.mean(y_imb[idx] == RARE)
    print(f"shirt share: train {share(tr):.2%}  val {share(va):.2%}  (stratified -> equal)")
    assert abs(share(tr) - share(va)) < 0.002 and len(set(tr) & set(va)) == 0
    weights = balanced_class_weight(y_imb[tr])
    assert weights[RARE] > 5 * weights[0], "the rare class should get a much larger weight"

    recalls = {}
    for name, cw in [("no class_weight", None), ("class_weight", weights)]:
        keras.utils.set_random_seed(0)
        m = big_mlp(dropout=0.3)
        m.fit(X_imb[tr], y_imb[tr], epochs=EPOCHS // 2, batch_size=64, class_weight=cw, verbose=0)
        recalls[name] = recall(m, X_te, y_te, RARE)
        print(f"{name:16s} test accuracy {m.evaluate(X_te, y_te, verbose=0)[1]:.3f}   shirt recall {recalls[name]:.2f}")
    assert recalls["class_weight"] > recalls["no class_weight"], "class_weight should find more shirts"
    print("Step 16 passed")
    # THINK: which fix gave the best VALIDATION accuracy (not the smallest gap)? Are those the same?
    # THINK: class_weight raised shirt recall. What did it cost on the other classes, and when is
    #        that trade worth it? (Session 86: cancer vs non-cancer patients)
