"""
Conv2D forward and backward, vectorised over the batch.   (OPTIONAL deep dive)

Trick: instead of looping over output pixels, loop over the kh·kw kernel OFFSETS.
For offset (i, j) the input slice under that kernel weight, for every output position at once, is
    xs = xp[:, i : i + s·Ho : s, j : j + s·Wo : s, :]          shape (N, Ho, Wo, C)
and it contributes   xs @ W[i, j]   (C, F) to the output.
Backward reverses each step:
    dW[i, j] += xs  contracted with dout over (N, Ho, Wo)      -> (C, F)
    dxp[slice] += dout @ W[i, j].T                             -> (N, Ho, Wo, C)
"""
import numpy as np
from nn.layers import Layer


class Conv2D(Layer):
    def __init__(self, c_in, filters, k=3, stride=1, padding="same", seed=None):
        super().__init__()
        rng = np.random.default_rng(seed)
        self.k, self.stride = k, stride
        self.pad = (k - 1) // 2 if padding == "same" else 0
        self.params["W"] = rng.normal(0, np.sqrt(2 / (k * k * c_in)), (k, k, c_in, filters))   # He init
        self.params["b"] = np.zeros(filters)

    def forward(self, x, training=True):
        p, s, k = self.pad, self.stride, self.k
        xp = np.pad(x, ((0, 0), (p, p), (p, p), (0, 0)))
        N, H, W, C = xp.shape
        Ho, Wo = (H - k) // s + 1, (W - k) // s + 1
        self.cache = (x.shape, xp, Ho, Wo)
        out = np.zeros((N, Ho, Wo, self.params["W"].shape[-1]))
        #>> TODO: for each offset (i, j): out += xs @ W[i, j]; finally add b
        for i in range(k):
            for j in range(k):
                xs = xp[:, i:i + s * Ho:s, j:j + s * Wo:s, :]
                out += xs @ self.params["W"][i, j]
        return out + self.params["b"]
        #<<

    def backward(self, dout):
        x_shape, xp, Ho, Wo = self.cache
        p, s, k = self.pad, self.stride, self.k
        dW = np.zeros_like(self.params["W"])
        dxp = np.zeros_like(xp)
        #>> TODO: for each offset: dW[i, j] = einsum("nhwc,nhwf->cf", xs, dout); dxp[slice] += dout @ W[i, j].T. Then db, and crop dxp back to x_shape
        for i in range(k):
            for j in range(k):
                xs = xp[:, i:i + s * Ho:s, j:j + s * Wo:s, :]
                dW[i, j] = np.einsum("nhwc,nhwf->cf", xs, dout)
                dxp[:, i:i + s * Ho:s, j:j + s * Wo:s, :] += dout @ self.params["W"][i, j].T
        self.grads["W"] = dW
        self.grads["b"] = dout.sum(axis=(0, 1, 2))
        return dxp[:, p:p + x_shape[1], p:p + x_shape[2], :]
        #<<
