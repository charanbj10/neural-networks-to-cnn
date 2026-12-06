"""
STEP 1 — A single neuron                                  (class notes: Session 86 §1)
-------------------------------------------------------------------------------------
Linear regression IS one neuron:   z = w1·x1 + w2·x2 + ... + b      (b is the w0 from class)
For a whole batch at once:         Z = X @ w + b      X: (N, n_features)  w: (n_features,)  Z: (N,)

Goal: compute it with a Python loop, then vectorised with NumPy, and see they match.
Run:  python part1_foundations/01_neuron.py
"""
import numpy as np


def neuron_loop(x, w, b):
    """x, w: (n_features,), b: scalar -> scalar"""
    # TODO: total = b, then add x[i] * w[i] for every i with a for-loop
    raise NotImplementedError("TODO: total = b, then add x[i] * w[i] for every i with a for-loop")


def neuron_vectorised(X, w, b):
    """X: (N, n_features) -> (N,)"""
    # TODO: one line using the @ operator
    raise NotImplementedError("TODO: one line using the @ operator")


if __name__ == "__main__":
    x = np.array([1.0, 2.0, 3.0]); w = np.array([0.2, -0.5, 0.1]); b = 0.4
    assert np.isclose(neuron_loop(x, w, b), -0.1), "0.2 - 1.0 + 0.3 + 0.4 should be -0.1"
    X = np.random.randn(5, 3)
    assert neuron_vectorised(X, w, b).shape == (5,)
    assert np.allclose(neuron_vectorised(X, w, b), [neuron_loop(r, w, b) for r in X])
    print("Step 1 passed")
    # THINK: in 2-D the points where w·x + b = 0 form a line.
    #        What does changing w do to that line? What does changing b do?
