"""
Layers with weights.                                      (class notes: Session 85 §6, Session 87-DNN §8)

Every layer follows the same contract:
    forward(x, training)  -> output             (remember what backward will need, in self.cache)
    backward(dout)        -> dx                 (dout = dLoss/dOutput; also fill self.grads)
    self.params / self.grads : dicts with the same keys, e.g. {"W": ..., "b": ...}
"""
import numpy as np


class Layer:
    def __init__(self):
        self.params, self.grads = {}, {}

    def forward(self, x, training=True):
        raise NotImplementedError

    def backward(self, dout):
        raise NotImplementedError


class Dense(Layer):
    """out = x @ W + b      x: (N, n_in)  W: (n_in, n_out)  b: (n_out,)  out: (N, n_out)

    Initialisation (Session 85 §6) — pick the std of the random weights from fan_in / fan_out:
        "glorot" (Xavier) for sigmoid/tanh/softmax:  std = sqrt(2 / (fan_in + fan_out))
        "he"              for ReLU family:           std = sqrt(2 / fan_in)
        "lecun"           for SELU:                  std = sqrt(1 / fan_in)
        "small"           the naive way:             std = 0.01
    """

    def __init__(self, n_in, n_out, init="he", seed=None):
        super().__init__()
        rng = np.random.default_rng(seed)
        #>> TODO: compute std from `init` (see the table above), then W ~ normal(0, std), b = zeros
        std = {"glorot": np.sqrt(2 / (n_in + n_out)),
               "he": np.sqrt(2 / n_in),
               "lecun": np.sqrt(1 / n_in),
               "small": 0.01}[init]
        self.params["W"] = rng.normal(0, std, (n_in, n_out))
        self.params["b"] = np.zeros(n_out)
        #<<

    def forward(self, x, training=True):
        self.cache = x
        #>> TODO: x @ W + b
        return x @ self.params["W"] + self.params["b"]
        #<<

    def backward(self, dout):
        x = self.cache
        #>> TODO: grads["W"] = x.T @ dout, grads["b"] = dout summed over the batch, return dout @ W.T
        self.grads["W"] = x.T @ dout
        self.grads["b"] = dout.sum(axis=0)
        return dout @ self.params["W"].T
        #<<


class Dropout(Layer):
    """Session 87-DNN §8: during training switch off a random share `rate` of neurons, a different
    set every pass. "Inverted dropout": scale the survivors by 1/(1-rate) so the expected value is
    unchanged, which means at prediction time (training=False) the layer does NOTHING."""

    def __init__(self, rate=0.2, seed=None):
        super().__init__()
        self.rate, self.rng = rate, np.random.default_rng(seed)

    def forward(self, x, training=True):
        if not training or self.rate == 0:
            self.mask = None
            return x
        #>> TODO: mask = (random uniform >= rate) / (1 - rate); store it in self.mask; return x * mask
        self.mask = (self.rng.random(x.shape) >= self.rate) / (1 - self.rate)
        return x * self.mask
        #<<

    def backward(self, dout):
        #>> TODO: gradient flows only through the neurons that were kept
        return dout if self.mask is None else dout * self.mask
        #<<


class BatchNorm(Layer):
    """Session 85 §6 — normalise each feature over the batch, then learnable scale γ and shift β:
        mu = mean(x, axis=0)      var = var(x, axis=0)
        x_hat = (x - mu) / sqrt(var + eps)
        out = gamma * x_hat + beta
    Running averages of mu and var are kept during training and used at prediction time.
    Place it after Dense and before the activation, like in class."""

    def __init__(self, n, momentum=0.9, eps=1e-5):
        super().__init__()
        self.params = {"gamma": np.ones(n), "beta": np.zeros(n)}
        self.running_mean, self.running_var = np.zeros(n), np.ones(n)
        self.momentum, self.eps = momentum, eps

    def forward(self, x, training=True):
        g, b = self.params["gamma"], self.params["beta"]
        if not training:
            #>> TODO: normalise with running_mean / running_var instead of batch statistics
            return g * (x - self.running_mean) / np.sqrt(self.running_var + self.eps) + b
            #<<
        #>> TODO: batch mean/var, x_hat, update running averages (m*old + (1-m)*new), cache, return out
        mu, var = x.mean(axis=0), x.var(axis=0)
        x_hat = (x - mu) / np.sqrt(var + self.eps)
        self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * mu
        self.running_var = self.momentum * self.running_var + (1 - self.momentum) * var
        self.cache = (x_hat, var)
        return g * x_hat + b
        #<<

    def backward(self, dout):
        x_hat, var = self.cache
        N = len(dout)
        #>> TODO: dgamma = sum(dout*x_hat), dbeta = sum(dout); dx = gamma/(N*std) * (N*dxh - sum(dxh) - x_hat*sum(dxh*x_hat)) with dxh = dout*gamma
        self.grads["gamma"] = (dout * x_hat).sum(axis=0)
        self.grads["beta"] = dout.sum(axis=0)
        dxh = dout * self.params["gamma"]
        std = np.sqrt(var + self.eps)
        return (N * dxh - dxh.sum(axis=0) - x_hat * (dxh * x_hat).sum(axis=0)) / (N * std)
        #<<
