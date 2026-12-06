"""
STEP 17 — An image is a grid of numbers                   (class notes: Session 87-CNN §1–§2)
-------------------------------------------------------------------------------------
A colour image is a NumPy array of shape (rows, columns, 3): height, width, red/green/blue.
Every value is 0..255 — think of each pixel as THREE BULBS and each number as a bulb's brightness.
    axis 0 = rows      axis 1 = columns      axis 2 = colour channel
Pass your own photo:  python part4_cnn/17_images_as_arrays.py path/to/photo.jpg
"""
import os, sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "utils").is_dir())
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import matplotlib.pyplot as plt
from utils.data import sample_photo
from utils.plot import show_images


def load(path=None):
    return plt.imread(path)[..., :3] if path else sample_photo()


def make_rgb_pixels():
    """A 2x3 image built by hand. Row 0: red, green, blue. Row 1: yellow, white, grey."""
    # TODO: np.array([[[255,0,0], ...], [...]], dtype=np.uint8) — yellow = red + green
    raise NotImplementedError("TODO: np.array([[[255,0,0], ...], [...]], dtype=np.uint8) — yellow = red + green")


def channel(img, c):
    """One channel (0 red, 1 green, 2 blue) -> 2-D intensity map."""
    # TODO: img[:, :, c]
    raise NotImplementedError("TODO: img[:, :, c]")


def to_grayscale(img):
    """Average of the three bulbs. (H, W, 3) -> (H, W)"""
    # TODO: np.mean over axis 2
    raise NotImplementedError("TODO: np.mean over axis 2")


def keep_only_red(img):
    # TODO: copy, then set the green and blue channels to 0
    raise NotImplementedError("TODO: copy, then set the green and blue channels to 0")


def tint(img, factors=(1.1, 0.9, 0.5)):
    """Multiply each channel by a factor. Without clipping, values > 255 wrap around and show as odd
    spots (try it!). Return uint8, clipped to 0..255."""
    # TODO: float multiply by np.array(factors), np.clip to 0..255, astype uint8
    raise NotImplementedError("TODO: float multiply by np.array(factors), np.clip to 0..255, astype uint8")


if __name__ == "__main__":
    img = load(sys.argv[1] if len(sys.argv) > 1 else None)
    print("shape:", img.shape, " dtype:", img.dtype, " first pixel (R, G, B):", img[0, 0])

    px = make_rgb_pixels()
    assert px.shape == (2, 3, 3) and list(px[1, 0]) == [255, 255, 0]
    assert channel(img, 0).shape == img.shape[:2]
    g = to_grayscale(img)
    assert g.shape == img.shape[:2] and np.isclose(g[0, 0], img[0, 0].mean())
    r = keep_only_red(img)
    assert r[..., 1:].max() == 0 and np.array_equal(r[..., 0], img[..., 0])
    t = tint(np.full((1, 1, 3), 250, dtype=np.uint8))
    assert list(t[0, 0]) == [255, 225, 125], "250*1.1 must clip to 255"
    print("Step 17 passed")

    show_images({"by hand": px, "red channel": channel(img, 0), "grayscale": g,
                 "only red": r, "tinted": tint(img)}, cmap="gray")
    # THINK: why does plt.imshow(channel) look colourful without cmap="gray"?
