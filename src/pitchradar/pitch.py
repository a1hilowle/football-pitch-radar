"""Soccer pitch template (metres) and radar-view drawing.

Coordinate convention: x runs along the pitch length (0..105), y across the
width (0..68). The origin is the top-left corner of the radar view, with y
pointing down, to match image coordinates. Dimensions follow the common
105 x 68 m pitch and the standard Laws of the Game markings.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
PEN_AREA_DEPTH = 16.5
PEN_AREA_WIDTH = 40.32
GOAL_AREA_DEPTH = 5.5
GOAL_AREA_WIDTH = 18.32
PEN_SPOT_DIST = 11.0
CENTRE_CIRCLE_R = 9.15


def landmarks() -> dict[str, tuple[float, float]]:
    """Named pitch landmarks in metres.

    The keypoint model you train/download has its own landmark order. Map its
    keypoint indices to these names in configs/default.yaml
    (pitch_keypoints.keypoint_to_landmark).
    """
    L, W, R = PITCH_LENGTH, PITCH_WIDTH, CENTRE_CIRCLE_R
    my = W / 2
    pts: dict[str, tuple[float, float]] = {
        "corner_tl": (0.0, 0.0),
        "corner_bl": (0.0, W),
        "corner_tr": (L, 0.0),
        "corner_br": (L, W),
        "halfway_top": (L / 2, 0.0),
        "halfway_bottom": (L / 2, W),
        "centre": (L / 2, my),
        "centre_circle_top": (L / 2, my - R),
        "centre_circle_bottom": (L / 2, my + R),
        "centre_circle_left": (L / 2 - R, my),
        "centre_circle_right": (L / 2 + R, my),
    }
    arc_dy = math.sqrt(R**2 - (PEN_AREA_DEPTH - PEN_SPOT_DIST) ** 2)
    for side, sign, x0 in (("l", 1.0, 0.0), ("r", -1.0, L)):
        pa_x = x0 + sign * PEN_AREA_DEPTH
        ga_x = x0 + sign * GOAL_AREA_DEPTH
        pa_y1, pa_y2 = my - PEN_AREA_WIDTH / 2, my + PEN_AREA_WIDTH / 2
        ga_y1, ga_y2 = my - GOAL_AREA_WIDTH / 2, my + GOAL_AREA_WIDTH / 2
        pts[f"{side}_pa_top_goalline"] = (x0, pa_y1)
        pts[f"{side}_pa_top_front"] = (pa_x, pa_y1)
        pts[f"{side}_pa_bottom_front"] = (pa_x, pa_y2)
        pts[f"{side}_pa_bottom_goalline"] = (x0, pa_y2)
        pts[f"{side}_ga_top_goalline"] = (x0, ga_y1)
        pts[f"{side}_ga_top_front"] = (ga_x, ga_y1)
        pts[f"{side}_ga_bottom_front"] = (ga_x, ga_y2)
        pts[f"{side}_ga_bottom_goalline"] = (x0, ga_y2)
        pts[f"{side}_pen_spot"] = (x0 + sign * PEN_SPOT_DIST, my)
        pts[f"{side}_arc_top"] = (pa_x, my - arc_dy)
        pts[f"{side}_arc_bottom"] = (pa_x, my + arc_dy)
    return pts


LANDMARK_NAMES = list(landmarks().keys())


def landmark_array(names: list[str]) -> np.ndarray:
    lm = landmarks()
    return np.array([lm[n] for n in names], dtype=np.float32)


def pitch_to_px(pts_m, scale: float = 8.0, margin: int = 24) -> np.ndarray:
    """Convert pitch coordinates (metres) to radar-image pixels."""
    pts = np.asarray(pts_m, dtype=np.float32).reshape(-1, 2)
    return pts * scale + margin


def pitch_image_size(scale: float = 8.0, margin: int = 24) -> tuple[int, int]:
    """(width, height) in pixels of the radar image."""
    return (
        int(PITCH_LENGTH * scale + 2 * margin),
        int(PITCH_WIDTH * scale + 2 * margin),
    )


def draw_pitch(scale: float = 8.0, margin: int = 24) -> np.ndarray:
    """Return a BGR image of an empty pitch (the radar background)."""
    w, h = pitch_image_size(scale, margin)
    img = np.full((h, w, 3), (60, 130, 60), np.uint8)
    white, t = (255, 255, 255), 2
    L, W, R = PITCH_LENGTH, PITCH_WIDTH, CENTRE_CIRCLE_R
    my = W / 2

    def P(x: float, y: float) -> tuple[int, int]:
        px, py = pitch_to_px([(x, y)], scale, margin)[0]
        return int(round(px)), int(round(py))

    cv2.rectangle(img, P(0, 0), P(L, W), white, t)
    cv2.line(img, P(L / 2, 0), P(L / 2, W), white, t)
    cv2.circle(img, P(L / 2, my), int(round(R * scale)), white, t)
    cv2.circle(img, P(L / 2, my), 3, white, -1)
    theta = math.degrees(math.acos((PEN_AREA_DEPTH - PEN_SPOT_DIST) / R))
    for x0, sign in ((0.0, 1.0), (L, -1.0)):
        cv2.rectangle(
            img,
            P(x0, my - PEN_AREA_WIDTH / 2),
            P(x0 + sign * PEN_AREA_DEPTH, my + PEN_AREA_WIDTH / 2),
            white,
            t,
        )
        cv2.rectangle(
            img,
            P(x0, my - GOAL_AREA_WIDTH / 2),
            P(x0 + sign * GOAL_AREA_DEPTH, my + GOAL_AREA_WIDTH / 2),
            white,
            t,
        )
        spot = P(x0 + sign * PEN_SPOT_DIST, my)
        cv2.circle(img, spot, 3, white, -1)
        start, end = (-theta, theta) if sign > 0 else (180 - theta, 180 + theta)
        r_px = int(round(R * scale))
        cv2.ellipse(img, spot, (r_px, r_px), 0, start, end, white, t)
    return img


def draw_points(
    img: np.ndarray,
    pts_m,
    colors_bgr,
    ids=None,
    scale: float = 8.0,
    margin: int = 24,
    radius: int = 6,
) -> None:
    """Draw projected positions on a radar image in place."""
    pts_px = pitch_to_px(pts_m, scale, margin)
    for i, (x, y) in enumerate(pts_px):
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        c = tuple(int(v) for v in colors_bgr[i])
        cv2.circle(img, (int(x), int(y)), radius, c, -1)
        cv2.circle(img, (int(x), int(y)), radius, (0, 0, 0), 1)
        if ids is not None:
            cv2.putText(
                img,
                str(int(ids[i])),
                (int(x) + 6, int(y) - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
