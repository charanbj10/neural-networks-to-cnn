"""
STEP 4 — Gradient descent                                 (class notes: Session 86 §1, Session 87-DNN §7)
-------------------------------------------------------------------------------------
Update rule:   θ ← θ − η · dL/dθ          (η = learning rate)

Part A: minimise f(x) = (x − 3)^2 starting from x = 0.        f'(x) = 2(x − 3)
Part B: fit y = 2x + 1 + noise with y_hat = w·x + b and MSE.
        dL/dw = 2·mean((y_hat − y)·x)        dL/db = 2·mean(y_hat − y)
"""
import numpy as np


def minimise_quadratic(lr=0.1, steps=50):
    x = 0.0
    #>> TODO: repeat `steps` times: x = x - lr * f'(x). Return x.
    for _ in range(steps):
        x -= lr * 2 * (x - 3)
    return x
    #<<


def linear_regression(X, y, lr=0.1, epochs=200):
    """Returns w, b and the list of MSE values, one per epoch."""
    w, b, history = 0.0, 0.0, []
    #>> TODO: each epoch: forward (y_hat), loss, the two gradients, update w and b, append loss
    for _ in range(epochs):
        y_hat = w * X + b
        history.append(np.mean((y_hat - y) ** 2))
        dw = 2 * np.mean((y_hat - y) * X)
        db = 2 * np.mean(y_hat - y)
        w -= lr * dw
        b -= lr * db
    return w, b, history
    #<<


if __name__ == "__main__":
    assert abs(minimise_quadratic() - 3) < 1e-3
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, 100); y = 2 * X + 1 + rng.normal(0, 0.1, 100)
    w, b, hist = linear_regression(X, y)
    assert abs(w - 2) < 0.1 and abs(b - 1) < 0.1, (w, b)
    assert hist[-1] < hist[0]
    print(f"Step 4 passed: w={w:.3f}, b={b:.3f}")

    # Session 87-DNN §7 — learning rate: too low, just right, too high
    for lr in [0.001, 0.1, 0.9, 1.1]:
        print(f"lr={lr:<5}  x after 50 steps = {minimise_quadratic(lr):.4g}")
    # THINK: at lr=1.1 x explodes. At lr=0.9 it overshoots back and forth but still converges. Why?
    #        (Hint: each step multiplies the distance to 3 by (1 − 2·lr).)
