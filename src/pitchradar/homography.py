"""Image -> pitch homography estimation, validation and temporal smoothing.

Pipeline: pitch-keypoint detector gives image points that correspond to named
pitch landmarks (see pitch.landmarks). We fit a homography with RANSAC, check
that it is plausible, and smooth it over time. Players' feet are then projected
through the smoothed homography to pitch coordinates in metres.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class HomographyResult:
    H_img2pitch: np.ndarray | None
    n_points: int
    n_inliers: int
    reproj_px: float | None  # mean reprojection error (pixels) over inliers


def project_points(H: np.ndarray, pts) -> np.ndarray:
    """Apply a 3x3 homography to (N,2) points."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    if len(pts) == 0:
        return np.empty((0, 2))
    return cv2.perspectiveTransform(pts, np.asarray(H, dtype=np.float64)).reshape(-1, 2)


def reprojection_error_px(H_img2pitch: np.ndarray, img_pts, pitch_pts) -> float:
    """Mean pixel distance between observed image points and the pitch points
    projected back into the image."""
    H_p2i = np.linalg.inv(H_img2pitch)
    proj = project_points(H_p2i, pitch_pts)
    img_pts = np.asarray(img_pts, dtype=np.float64).reshape(-1, 2)
    return float(np.linalg.norm(proj - img_pts, axis=1).mean())


def estimate_homography(
    img_pts, pitch_pts, ransac_px: float = 8.0, min_points: int = 4
) -> HomographyResult:
    """Fit H (image -> pitch metres) from point correspondences with RANSAC.

    The fit is done pitch -> image so that the RANSAC threshold is in pixels,
    then inverted.
    """
    img_pts = np.asarray(img_pts, dtype=np.float32).reshape(-1, 2)
    pitch_pts = np.asarray(pitch_pts, dtype=np.float32).reshape(-1, 2)
    n = len(img_pts)
    if n < max(4, min_points):
        return HomographyResult(None, n, 0, None)
    H_p2i, mask = cv2.findHomography(pitch_pts, img_pts, cv2.RANSAC, ransac_px)
    if H_p2i is None or mask is None:
        return HomographyResult(None, n, 0, None)
    try:
        H_i2p = np.linalg.inv(H_p2i)
    except np.linalg.LinAlgError:
        return HomographyResult(None, n, 0, None)
    inl = mask.ravel().astype(bool)
    if inl.sum() < 4:
        return HomographyResult(None, n, int(inl.sum()), None)
    err = reprojection_error_px(H_i2p, img_pts[inl], pitch_pts[inl])
    return HomographyResult(H_i2p, n, int(inl.sum()), err)


def _anchors(w: int, h: int) -> np.ndarray:
    """Four image points in the lower half of the frame (where the pitch is)."""
    return np.float32(
        [[0.1 * w, 0.95 * h], [0.9 * w, 0.95 * h], [0.9 * w, 0.6 * h], [0.1 * w, 0.6 * h]]
    )


def is_plausible(
    H_img2pitch: np.ndarray | None,
    frame_w: int,
    frame_h: int,
    x_range: tuple[float, float] = (-30.0, 135.0),
    y_range: tuple[float, float] = (-20.0, 88.0),
    max_cond: float = 1e8,
) -> bool:
    """Reject degenerate homographies.

    We only test image points in the lower half of the frame; the upper part of
    a broadcast frame can contain stands or sky that has no valid pitch mapping.
    """
    if H_img2pitch is None or not np.all(np.isfinite(H_img2pitch)):
        return False
    if np.linalg.cond(H_img2pitch) > max_cond:
        return False
    a = _anchors(frame_w, frame_h)
    h = np.hstack([a, np.ones((4, 1), np.float32)]) @ np.asarray(H_img2pitch).T
    if np.any(np.abs(h[:, 2]) < 1e-9) or not (np.all(h[:, 2] > 0) or np.all(h[:, 2] < 0)):
        return False
    p = h[:, :2] / h[:, 2:3]
    return bool(
        np.all((p[:, 0] > x_range[0]) & (p[:, 0] < x_range[1]))
        and np.all((p[:, 1] > y_range[0]) & (p[:, 1] < y_range[1]))
    )


class HomographySmoother:
    """Temporal smoothing of the image->pitch homography.

    The homography is represented by where four fixed image anchors land on the
    pitch (8 numbers). We exponentially smooth those and rebuild H from the four
    correspondences. This is better behaved than averaging matrix entries.

    alpha=1.0 disables smoothing (each valid frame replaces the state).
    If a frame has no valid homography the last one is held for up to max_hold
    frames (max_hold=0 disables holding). These are the knobs for the homography
    ablation experiment.
    """

    def __init__(self, frame_w: int, frame_h: int, alpha: float = 0.3, max_hold: int = 15):
        self.w, self.h = frame_w, frame_h
        self.alpha = float(alpha)
        self.max_hold = int(max_hold)
        self._anchors = _anchors(frame_w, frame_h)
        self._state: np.ndarray | None = None
        self._missed = 0

    def update(self, H_img2pitch: np.ndarray | None) -> np.ndarray | None:
        if H_img2pitch is not None and is_plausible(H_img2pitch, self.w, self.h):
            proj = project_points(H_img2pitch, self._anchors)
            if self._state is None:
                self._state = proj
            else:
                self._state = self.alpha * proj + (1.0 - self.alpha) * self._state
            self._missed = 0
        else:
            self._missed += 1
            if self._missed > self.max_hold:
                self._state = None
        if self._state is None:
            return None
        return cv2.getPerspectiveTransform(self._anchors, self._state.astype(np.float32)).astype(
            np.float64
        )
