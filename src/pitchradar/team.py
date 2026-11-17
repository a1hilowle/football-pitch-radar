"""Team assignment from jersey colour.

Crop each player's torso, drop grass-coloured pixels, take the mean colour in
CIE Lab, then cluster into two teams with k-means. Samples far from both
cluster centres (referees, sometimes goalkeepers) are labelled -1.
"""
from __future__ import annotations

import cv2
import numpy as np
from sklearn.cluster import KMeans


def torso_crop(
    frame: np.ndarray,
    xyxy,
    top: float = 0.15,
    bottom: float = 0.55,
    left: float = 0.2,
    right: float = 0.8,
) -> np.ndarray:
    """Upper-body region of a person box (where the jersey is)."""
    x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
    x1, y1 = max(x1, 0), max(y1, 0)
    x2, y2 = min(x2, frame.shape[1]), min(y2, frame.shape[0])
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return np.empty((0, 0, 3), np.uint8)
    return frame[y1 + int(top * h) : y1 + int(bottom * h), x1 + int(left * w) : x1 + int(right * w)]


def jersey_feature(crop: np.ndarray, min_side: int = 4) -> np.ndarray | None:
    """Mean Lab colour of non-grass pixels in a crop, or None if too small."""
    if crop.ndim != 3 or min(crop.shape[:2]) < min_side:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    grass = (hsv[..., 0] >= 35) & (hsv[..., 0] <= 85) & (hsv[..., 1] > 60)
    keep = ~grass
    if keep.mean() < 0.1:  # almost all green: use everything
        keep = np.ones_like(keep)
    return lab[keep].astype(np.float32).mean(axis=0)


class TeamClassifier:
    """Two-cluster jersey classifier with an outlier label (-1)."""

    def __init__(self, outlier_sigma: float = 2.5, min_threshold: float = 15.0, seed: int = 0):
        self.outlier_sigma = outlier_sigma
        self.min_threshold = min_threshold
        self.seed = seed
        self.km: KMeans | None = None
        self.threshold = np.inf

    def fit(self, feats: np.ndarray) -> "TeamClassifier":
        feats = np.asarray(feats, dtype=np.float32)
        self.km = KMeans(n_clusters=2, n_init=10, random_state=self.seed).fit(feats)
        d = self.km.transform(feats).min(axis=1)
        self.threshold = max(float(d.mean() + self.outlier_sigma * d.std()), self.min_threshold)
        return self

    def predict(self, feats: np.ndarray) -> np.ndarray:
        if self.km is None:
            raise RuntimeError("TeamClassifier is not fitted")
        feats = np.asarray(feats, dtype=np.float32).reshape(-1, 3)
        dists = self.km.transform(feats)
        labels = dists.argmin(axis=1)
        labels[dists.min(axis=1) > self.threshold] = -1
        return labels
