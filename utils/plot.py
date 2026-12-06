"""Plotting helpers. Under check.py (MPLBACKEND=Agg) plt.show() does nothing."""
import numpy as np
import matplotlib.pyplot as plt


def curves(histories: dict, ylabel="loss", title=""):
    """histories: {"label": [values per epoch], ...}"""
    for label, h in histories.items():
        plt.plot(h, label=label)
    plt.xlabel("epoch"); plt.ylabel(ylabel); plt.title(title); plt.legend(); plt.show()


def keras_history(history, title=""):
    """Train vs validation loss and accuracy from model.fit(...)."""
    h = history.history
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(h["loss"], label="train"); ax[0].plot(h.get("val_loss", []), label="val")
    ax[0].set_title("loss"); ax[0].legend()
    if "accuracy" in h:
        ax[1].plot(h["accuracy"], label="train"); ax[1].plot(h.get("val_accuracy", []), label="val")
        ax[1].set_title("accuracy"); ax[1].legend()
    fig.suptitle(title); plt.show()


def decision_boundary(predict_fn, X, y, h=0.02, title=""):
    """predict_fn: (N, 2) array -> (N,) class ids."""
    x0, x1 = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y0, y1 = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x0, x1, h), np.arange(y0, y1, h))
    Z = predict_fn(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    plt.contourf(xx, yy, Z, alpha=0.3)
    plt.scatter(X[:, 0], X[:, 1], c=y, edgecolors="k", s=15)
    plt.title(title); plt.show()


def image_grid(images, titles=None, n=16, cmap="gray"):
    cols = int(np.ceil(np.sqrt(min(n, len(images)))))
    plt.figure(figsize=(1.6 * cols, 1.6 * cols))
    for i in range(min(n, len(images))):
        plt.subplot(cols, cols, i + 1)
        plt.imshow(np.squeeze(images[i]), cmap=cmap); plt.axis("off")
        if titles is not None:
            plt.title(str(titles[i]), fontsize=8)
    plt.tight_layout(); plt.show()


def show_images(images: dict, cmap=None):
    """images: {"title": array}. Shown side by side."""
    plt.figure(figsize=(3.2 * len(images), 3.2))
    for i, (t, img) in enumerate(images.items()):
        plt.subplot(1, len(images), i + 1)
        plt.imshow(img, cmap=cmap if img.ndim == 2 else None); plt.title(t); plt.axis("off")
    plt.tight_layout(); plt.show()
