"""Detection + tracking wrapper around Ultralytics YOLO.

Ultralytics is imported lazily so the geometry/evaluation code and the tests
work without it. NOTE: Ultralytics is AGPL-3.0 licensed. That is fine for a
course project, but read the licence before reusing this code in a product.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np


@dataclass
class FrameDetections:
    frame_idx: int
    frame: np.ndarray  # BGR
    xyxy: np.ndarray  # (N, 4)
    conf: np.ndarray  # (N,)
    cls: np.ndarray  # (N,) int
    track_id: np.ndarray  # (N,) int, -1 when untracked


def foot_points(xyxy: np.ndarray) -> np.ndarray:
    """Bottom-centre of each box: the point where a person touches the pitch."""
    xyxy = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4)
    return np.stack([(xyxy[:, 0] + xyxy[:, 2]) / 2.0, xyxy[:, 3]], axis=1)


def iter_tracked_frames(
    video_path: str,
    weights: str,
    tracker: str = "bytetrack.yaml",
    imgsz: int = 1280,
    conf: float = 0.25,
    device=0,
    classes: list[int] | None = None,
) -> Iterator[FrameDetections]:
    """Yield per-frame detections with persistent track IDs.

    tracker: "bytetrack.yaml", "botsort.yaml", or a path to a custom tracker
    YAML (copy Ultralytics' botsort.yaml and enable ReID there if your installed
    version supports it).
    """
    from ultralytics import YOLO

    model = YOLO(weights)
    stream = model.track(
        source=str(video_path),
        stream=True,
        persist=True,
        tracker=tracker,
        imgsz=imgsz,
        conf=conf,
        device=device,
        classes=classes,
        verbose=False,
    )
    for i, r in enumerate(stream):
        b = r.boxes
        xyxy = b.xyxy.cpu().numpy()
        conf_arr = b.conf.cpu().numpy()
        cls = b.cls.cpu().numpy().astype(int)
        ids = b.id.cpu().numpy().astype(int) if b.id is not None else np.full(len(xyxy), -1)
        yield FrameDetections(i, r.orig_img, xyxy, conf_arr, cls, ids)
