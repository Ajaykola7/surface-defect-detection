import numpy as np


def auroc(good, bad):
    """Chance that a random bad part scores higher than a random good one. 0.5 is guessing."""
    good, bad = np.sort(good), np.asarray(bad)
    below = np.searchsorted(good, bad, "left") + np.searchsorted(good, bad, "right")
    return float(below.mean() / (2 * len(good)))


def threshold(good_scores, false_reject_rate):
    """Score limit that rejects this share of good parts. Use good parts kept aside for this, not test parts."""
    return float(np.quantile(good_scores, 1 - false_reject_rate))


def hit(heat, mask, grow=6):
    """True if the hottest pixel is on the defect, within `grow` pixels."""
    y, x = np.unravel_index(np.argmax(heat), heat.shape)
    ys, xs = np.nonzero(mask)
    return bool(np.hypot(ys - y, xs - x).min() <= grow)
