"""Sequential: chains layers and runs the training loop — your own model.fit()."""
import numpy as np


class Sequential:
    def __init__(self, *layers):
        self.layers = list(layers)

    def forward(self, x, training=True):
        #>> TODO: feed x through every layer in order
        for layer in self.layers:
            x = layer.forward(x, training)
        return x
        #<<

    def backward(self, dout):
        #>> TODO: feed the gradient through every layer in REVERSE order (that's backprop)
        for layer in reversed(self.layers):
            dout = layer.backward(dout)
        return dout
        #<<

    def predict(self, X, batch_size=1024):
        out = [self.forward(X[i:i + batch_size], training=False) for i in range(0, len(X), batch_size)]
        return np.concatenate(out)

    def accuracy(self, X, y):
        return float((self.predict(X).argmax(axis=1) == y).mean())

    def count_params(self):
        return sum(p.size for layer in self.layers for p in layer.params.values())

    def fit(self, X, y, loss, optimizer, epochs=10, batch_size=32, X_val=None, y_val=None,
            seed=0, verbose=True, clip_norm=None):
        """Mini-batch gradient descent. Returns history {"loss": [...], "val_acc": [...]}.
        Weights carry over from batch to batch (Session 86 §3) — we never reset them."""
        rng = np.random.default_rng(seed)
        history = {"loss": [], "val_acc": []}
        for epoch in range(epochs):
            idx = rng.permutation(len(X))                 # shuffle every epoch
            losses = []
            for start in range(0, len(X), batch_size):
                b = idx[start:start + batch_size]
                #>> TODO: forward on X[b], loss.forward, backward(loss.backward()), optimizer.step(self.layers)
                out = self.forward(X[b], training=True)
                losses.append(loss.forward(out, y[b]))
                self.backward(loss.backward())
                if clip_norm is not None:
                    self.clip_gradients(clip_norm)
                optimizer.step(self.layers)
                #<<
            history["loss"].append(float(np.mean(losses)))
            if X_val is not None:
                history["val_acc"].append(self.accuracy(X_val, y_val))
            if verbose:
                extra = f"  val_acc {history['val_acc'][-1]:.3f}" if X_val is not None else ""
                print(f"epoch {epoch + 1:3d}  loss {history['loss'][-1]:.4f}{extra}")
        return history

    def clip_gradients(self, max_norm):
        """Session 85 §6: clip the LENGTH of the whole gradient vector, keeping its direction."""
        grads = [g for layer in self.layers for g in layer.grads.values()]
        #>> TODO: total norm = sqrt(sum of all g²); if > max_norm, multiply every g by max_norm/norm
        norm = np.sqrt(sum(float((g ** 2).sum()) for g in grads))
        if norm > max_norm:
            for g in grads:
                g *= max_norm / norm
        #<<
