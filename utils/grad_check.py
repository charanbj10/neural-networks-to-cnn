"""Numerical gradient checking — fully implemented. Use it to verify every backward()."""
import numpy as np


def numerical_grad(f, x, eps=1e-5):
    """Central-difference gradient of scalar function f() w.r.t. array x (x is modified in place
    and restored). f takes no arguments: it must read x from the enclosing scope."""
    grad = np.zeros_like(x, dtype=np.float64)
    it = np.nditer(x, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        i = it.multi_index
        old = x[i]
        x[i] = old + eps; fp = f()
        x[i] = old - eps; fm = f()
        x[i] = old
        grad[i] = (fp - fm) / (2 * eps)
        it.iternext()
    return grad


def rel_error(a, b):
    """Relative error: < 1e-6 great, < 1e-4 usually fine, > 1e-2 means a bug."""
    return float(np.max(np.abs(a - b) / np.maximum(1e-8, np.abs(a) + np.abs(b))))
