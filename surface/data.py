"""Simulated close-up images of a brushed film, with and without defects."""
import cv2
import numpy as np

SIZE = 128                              # pixels per side
KINDS = ("scratch", "stain", "bubble", "pinhole")


def texture(rng):
    """Brushed grain along x, slow shading, and a light level that differs between parts."""
    fine = cv2.GaussianBlur(rng.normal(0, 1, (SIZE, SIZE)), (0, 0), sigmaX=9, sigmaY=0.7)
    broad = cv2.GaussianBlur(rng.normal(0, 1, (SIZE, SIZE)), (0, 0), 24)
    img = rng.uniform(115, 145) + 7 * fine / fine.std() + 5 * broad / broad.std()
    return img + rng.normal(0, 2, img.shape)


def add_defect(img, kind, rng, strength):
    """Return the image with one defect and its mask. strength is the contrast in grey levels."""
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(float)
    x, y = rng.uniform(24, SIZE - 24, 2)
    if kind == "scratch":               # thin line, never along the grain
        a, half = np.radians(rng.uniform(25, 155)), rng.uniform(10, 26)
        along = (xx - x) * np.cos(a) + (yy - y) * np.sin(a)
        across = -(xx - x) * np.sin(a) + (yy - y) * np.cos(a)
        shape = np.exp(-(across / 0.9) ** 2) * (np.abs(along) < half)
        delta = strength * rng.choice([-1, 1]) * shape
    elif kind == "stain":               # large, soft, low contrast
        r = np.hypot((xx - x) / rng.uniform(8, 15), (yy - y) / rng.uniform(8, 15))
        shape = 1 / (1 + np.exp((r - 1) * 6))
        delta = -0.6 * strength * shape
    elif kind == "bubble":              # ring, bright on one side and dark on the other
        radius, a = rng.uniform(5, 10), rng.uniform(0, 2 * np.pi)
        r = np.hypot(xx - x, yy - y)
        shape = np.exp(-((r - radius) / 1.5) ** 2)
        delta = strength * shape * np.cos(np.arctan2(yy - y, xx - x) - a)
    elif kind == "pinhole":             # small bright dot
        shape = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * rng.uniform(1.2, 2.0) ** 2))
        delta = 1.6 * strength * shape
    else:
        raise ValueError(f"unknown defect {kind!r}")
    return img + delta, np.abs(shape) > 0.3


def sample(rng, kind=None, strength=(14, 34)):
    img, mask = texture(rng), np.zeros((SIZE, SIZE), bool)
    if kind is not None:
        img, mask = add_defect(img, kind, rng, rng.uniform(*strength))
    return np.clip(np.rint(img), 0, 255).astype(np.uint8), mask


def batch(rng, n, kinds=None):
    """n images. kinds=None gives good ones; otherwise the kinds take turns."""
    pairs = [sample(rng, None if kinds is None else kinds[i % len(kinds)]) for i in range(n)]
    return np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
