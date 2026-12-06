"""
STEP 3 — Loss functions                                   (class notes: Session 86 §1, §2, §6)
-------------------------------------------------------------------------------------
  MSE                  = mean((y_hat − y)^2)                  regression, no output activation
  Binary cross-entropy = −mean(y·log p + (1−y)·log(1−p))      binary / multi-label, sigmoid output
  Categorical CE       = −mean(log p[correct class])          multi-class, softmax output

Logits (Session 86 §6): a Dense layer with no activation outputs raw scores ("logits"), which can
be negative. Keras' SparseCategoricalCrossentropy(from_logits=True) applies softmax INSIDE the loss.
You'll write that version too — it's what Keras does under the hood.

Key fact for backprop (Part 2):   d(CE ∘ softmax)/dZ = (P − Y_onehot) / N
"""
import numpy as np


def mse(y_hat, y):
    #>> TODO
    return np.mean((y_hat - y) ** 2)
    #<<


def binary_cross_entropy(p, y):
    p = np.clip(p, 1e-12, 1 - 1e-12)          # log(0) = -inf, so keep p away from 0 and 1
    #>> TODO
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    #<<


def cross_entropy(P, y):
    """P: (N, C) probabilities, y: (N,) integer labels (that's what 'sparse' means in Keras)."""
    #>> TODO: pick P[np.arange(N), y], take -log, average
    N = len(y)
    return -np.mean(np.log(np.clip(P[np.arange(N), y], 1e-12, 1)))
    #<<


def cross_entropy_from_logits(Z, y):
    """Z: (N, C) raw scores. Same answer as cross_entropy(softmax(Z), y) but never overflows:
    log softmax(Z)_i = Z_i − max(Z) − log Σ_j e^(Z_j − max(Z))"""
    #>> TODO: compute log-probabilities with the formula above, then average −logp[correct]
    Zs = Z - Z.max(axis=1, keepdims=True)
    logp = Zs - np.log(np.exp(Zs).sum(axis=1, keepdims=True))
    return -np.mean(logp[np.arange(len(y)), y])
    #<<


if __name__ == "__main__":
    assert np.isclose(mse(np.array([1., 2.]), np.array([1., 4.])), 2.0)
    assert np.isclose(binary_cross_entropy(np.array([0.5]), np.array([1])), np.log(2))
    P = np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
    assert np.isclose(cross_entropy(P, np.array([0, 2])), -(np.log(0.7) + np.log(0.8)) / 2)

    Z = np.array([[2.0, -1.0, 0.5], [1000.0, 0.0, -1000.0]])
    y = np.array([0, 0])
    E = np.exp(Z[:1] - Z[:1].max()); P0 = E / E.sum()
    assert np.isfinite(cross_entropy_from_logits(Z, y)), "overflow: use the max trick"
    assert np.isclose(cross_entropy_from_logits(Z[:1], y[:1]), -np.log(P0[0, 0]))
    print("Step 3 passed")

    # Compare: the true class gets p = 0.01 (confident and WRONG)
    print(f"MSE  loss: {mse(np.array([0.01]), np.array([1.0])):.3f}")
    print(f"BCE  loss: {binary_cross_entropy(np.array([0.01]), np.array([1])):.3f}")
    # THINK: which loss punishes confident mistakes harder? Why is that good for classification?
