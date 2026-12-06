"""
STEP 2 — Activation functions and their slopes            (class notes: Session 85 §4–§6)
-------------------------------------------------------------------------------------
Without a non-linearity, stacked layers collapse into ONE linear regression (Session 86 §1).

  sigmoid(z) = 1 / (1 + e^-z)                   sigmoid'(z) = s·(1 − s)      ← peaks at 0.25!
  tanh(z)                                       tanh'(z)    = 1 − tanh(z)^2
  relu(z)    = max(0, z)                        relu'(z)    = 1 if z > 0 else 0
  leaky_relu = z if z > 0 else α·z              slope α for negatives (α = 0.01)
  elu        = z if z > 0 else α·(e^z − 1)      smooth for negatives (α = 1)
  selu       = λ·elu(z, α)   with λ ≈ 1.0507, α ≈ 1.6733   (self-normalising)
  softmax(z)_i = e^{z_i} / Σ_j e^{z_j}          rows sum to 1. Subtract max(z) first or e^1000 = inf!
"""
import numpy as np

SELU_ALPHA, SELU_LAMBDA = 1.6732632423543772, 1.0507009873554805


def sigmoid(z):
    # TODO: 1 / (1 + e^-z)
    raise NotImplementedError("TODO: 1 / (1 + e^-z)")


def sigmoid_grad(z):
    # TODO: s * (1 - s) where s = sigmoid(z)
    raise NotImplementedError("TODO: s * (1 - s) where s = sigmoid(z)")


def tanh(z):
    return np.tanh(z)


def tanh_grad(z):
    # TODO: 1 - tanh(z)^2
    raise NotImplementedError("TODO: 1 - tanh(z)^2")


def relu(z):
    # TODO: np.maximum
    raise NotImplementedError("TODO: np.maximum")


def relu_grad(z):
    # TODO: 1.0 where z > 0, else 0.0
    raise NotImplementedError("TODO: 1.0 where z > 0, else 0.0")


def leaky_relu(z, alpha=0.01):
    # TODO: np.where(z > 0, ..., ...)
    raise NotImplementedError("TODO: np.where(z > 0, ..., ...)")


def leaky_relu_grad(z, alpha=0.01):
    # TODO
    raise NotImplementedError("TODO")


def elu(z, alpha=1.0):
    # TODO
    raise NotImplementedError("TODO")


def elu_grad(z, alpha=1.0):
    # TODO: derivative of alpha·(e^z − 1) is alpha·e^z
    raise NotImplementedError("TODO: derivative of alpha·(e^z − 1) is alpha·e^z")


def selu(z):
    return SELU_LAMBDA * elu(z, SELU_ALPHA)


def selu_grad(z):
    return SELU_LAMBDA * elu_grad(z, SELU_ALPHA)


def softmax(Z):
    """Z: (N, C) -> (N, C), each row sums to 1. Numerically stable."""
    # TODO: subtract the row max (keepdims=True), exponentiate, divide by the row sum
    raise NotImplementedError("TODO: subtract the row max (keepdims=True), exponentiate, divide by the row sum")


if __name__ == "__main__":
    z = np.linspace(-5, 5, 11); z = z[z != 0]; eps = 1e-6        # relu has no slope at exactly 0
    pairs = [(sigmoid, sigmoid_grad), (tanh, tanh_grad), (relu, relu_grad),
             (leaky_relu, leaky_relu_grad), (elu, elu_grad), (selu, selu_grad)]
    for f, g in pairs:
        numeric = (f(z + eps) - f(z - eps)) / (2 * eps)
        assert np.allclose(numeric, g(z), atol=1e-5), f"{g.__name__} disagrees with the numerical slope"
    s = softmax(np.array([[1000.0, 1001.0, 1002.0], [1.0, 2.0, 3.0]]))
    assert np.all(np.isfinite(s)), "softmax overflowed: subtract the max first"
    assert np.allclose(s.sum(axis=1), 1) and np.allclose(s[0], s[1]), "softmax is shift-invariant"

    # Session 85 §4: sigmoid is softmax over the two values [0, x]
    x = 1.7
    assert np.isclose(softmax(np.array([[0.0, x]]))[0, 1], sigmoid(x))

    # Session 85 §5: the largest slope sigmoid ever has is 0.25
    zz = np.linspace(-10, 10, 10001)
    print(f"max sigmoid'(z) = {sigmoid_grad(zz).max():.4f}")
    print(f"0.25 multiplied through 10 layers = {0.25 ** 10:.2e}   ← vanishing gradients")
    print("Step 2 passed")
    # EXERCISE: plot each function and its derivative with matplotlib (6 small subplots).
    # THINK: why is ReLU's slope (exactly 1 for z > 0) good news for a 50-layer network?
