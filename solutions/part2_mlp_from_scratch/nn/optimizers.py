"""
Optimizers.                                              (class notes: Session 87-DNN §5)
step(layers) updates every param of every layer in place, using layer.grads.
Per-parameter memory (momentum, squared-gradient averages) lives in self.state[key].

  SGD       w -= lr·g
  Momentum  m = β·m + lr·g;  w -= m                                 (rolling ball, β ≈ 0.9)
  Nesterov  m = β·m + lr·g(w − β·m) — gradient "a step ahead". Common equivalent form, using the
            gradient we already have:  m = β·m + lr·g;  w -= β·m + lr·g
  AdaGrad   s += g²;  w -= lr·g / (sqrt(s) + eps)                   (per-weight step sizes)
  RMSProp   s = ρ·s + (1−ρ)·g²;  w -= lr·g / (sqrt(s) + eps)        (old history fades out)
  Adam      m = β1·m + (1−β1)·g;  v = β2·v + (1−β2)·g²
            m̂ = m/(1−β1^t);  v̂ = v/(1−β2^t)        ← "correction for the first steps"
            w -= lr·m̂ / (sqrt(v̂) + eps)
  Nadam     Adam + Nesterov: look ahead with the momentum term
            w -= lr·(β1·m̂ + (1−β1)·g/(1−β1^t)) / (sqrt(v̂) + eps)
  AdamW     Adam + DECOUPLED weight decay (used for transformers/LLMs): shrink the weights directly
            w -= lr·(m̂ / (sqrt(v̂) + eps) + wd·w)     instead of adding an L2 term to the gradient
"""
import numpy as np


class Optimizer:
    def __init__(self, lr):
        self.lr, self.state, self.t = lr, {}, 0

    def step(self, layers):
        self.t += 1
        for li, layer in enumerate(layers):
            for name, p in layer.params.items():
                self.update(p, layer.grads[name], (li, name))

    def update(self, p, g, key):
        raise NotImplementedError


class SGD(Optimizer):
    def update(self, p, g, key):
        #>> TODO: in place! use p -= ..., not p = p - ...
        p -= self.lr * g
        #<<


class Momentum(Optimizer):
    def __init__(self, lr=0.01, beta=0.9):
        super().__init__(lr); self.beta = beta

    def update(self, p, g, key):
        m = self.state.setdefault(key, np.zeros_like(p))
        #>> TODO: m = beta*m + lr*g (in place: m *= ...; m += ...), then p -= m
        m *= self.beta
        m += self.lr * g
        p -= m
        #<<


class Nesterov(Optimizer):
    def __init__(self, lr=0.01, beta=0.9):
        super().__init__(lr); self.beta = beta

    def update(self, p, g, key):
        m = self.state.setdefault(key, np.zeros_like(p))
        #>> TODO: m = beta*m + lr*g, then p -= beta*m + lr*g
        m *= self.beta
        m += self.lr * g
        p -= self.beta * m + self.lr * g
        #<<


class AdaGrad(Optimizer):
    def __init__(self, lr=0.1, eps=1e-8):
        super().__init__(lr); self.eps = eps

    def update(self, p, g, key):
        s = self.state.setdefault(key, np.zeros_like(p))
        #>> TODO
        s += g * g
        p -= self.lr * g / (np.sqrt(s) + self.eps)
        #<<


class RMSProp(Optimizer):
    def __init__(self, lr=0.001, rho=0.9, eps=1e-8):
        super().__init__(lr); self.rho, self.eps = rho, eps

    def update(self, p, g, key):
        s = self.state.setdefault(key, np.zeros_like(p))
        #>> TODO
        s *= self.rho
        s += (1 - self.rho) * g * g
        p -= self.lr * g / (np.sqrt(s) + self.eps)
        #<<


class Adam(Optimizer):
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        super().__init__(lr); self.b1, self.b2, self.eps = beta1, beta2, eps

    def update(self, p, g, key):
        m, v = self.state.setdefault(key, (np.zeros_like(p), np.zeros_like(p)))
        #>> TODO: update m and v in place, bias-correct with self.t, update p
        m *= self.b1; m += (1 - self.b1) * g
        v *= self.b2; v += (1 - self.b2) * g * g
        m_hat = m / (1 - self.b1 ** self.t)
        v_hat = v / (1 - self.b2 ** self.t)
        p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
        #<<


class Nadam(Adam):
    def update(self, p, g, key):
        m, v = self.state.setdefault(key, (np.zeros_like(p), np.zeros_like(p)))
        #>> TODO: same m, v and v̂ as Adam; replace m̂ by the Nesterov look-ahead from the docstring
        m *= self.b1; m += (1 - self.b1) * g
        v *= self.b2; v += (1 - self.b2) * g * g
        m_hat = m / (1 - self.b1 ** self.t)
        v_hat = v / (1 - self.b2 ** self.t)
        m_bar = self.b1 * m_hat + (1 - self.b1) * g / (1 - self.b1 ** self.t)
        p -= self.lr * m_bar / (np.sqrt(v_hat) + self.eps)
        #<<


class AdamW(Adam):
    def __init__(self, lr=0.001, weight_decay=0.01, **kwargs):
        super().__init__(lr, **kwargs); self.wd = weight_decay

    def update(self, p, g, key):
        m, v = self.state.setdefault(key, (np.zeros_like(p), np.zeros_like(p)))
        #>> TODO: Adam's update plus lr·wd·p (the decay does NOT go through m and v)
        m *= self.b1; m += (1 - self.b1) * g
        v *= self.b2; v += (1 - self.b2) * g * g
        m_hat = m / (1 - self.b1 ** self.t)
        v_hat = v / (1 - self.b2 ** self.t)
        p -= self.lr * (m_hat / (np.sqrt(v_hat) + self.eps) + self.wd * p)
        #<<
