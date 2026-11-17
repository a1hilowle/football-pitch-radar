"""Tracking evaluation (IDF1, MOTA, ID switches, ...) from MOTChallenge files.

MOTChallenge text format, one row per box:
    frame, id, x, y, w, h, conf, class, visibility   (frames are 1-based)

motmetrics gives IDF1/MOTA/IDSW. The official SportsMOT benchmark also reports
HOTA; for a final HOTA number use TrackEval
(https://github.com/JonathonLuiten/TrackEval) on the same files and cite it.
"""
from __future__ import annotations

from pathlib import Path

import motmetrics as mm
import numpy as np

METRICS = [
    "idf1",
    "idp",
    "idr",
    "recall",
    "precision",
    "mota",
    "motp",
    "num_switches",
    "num_misses",
    "num_false_positives",
    "num_fragmentations",
    "mostly_tracked",
    "mostly_lost",
    "num_objects",
]


def load_mot(path: str | Path) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """frame -> (ids (N,), boxes xywh (N,4))."""
    data = np.loadtxt(str(path), delimiter=",", ndmin=2)
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if data.size == 0:
        return out
    for f in np.unique(data[:, 0]).astype(int):
        rows = data[data[:, 0] == f]
        out[int(f)] = (rows[:, 1].astype(int), rows[:, 2:6].astype(float))
    return out


def write_mot(path: str | Path, rows: list[tuple]) -> None:
    """rows: (frame_1based, id, x, y, w, h, conf)."""
    with open(path, "w") as fh:
        for f, i, x, y, w, h, c in rows:
            fh.write(f"{int(f)},{int(i)},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{c:.3f},-1,-1\n")


def accumulate(gt_path, pred_path, iou_thresh: float = 0.5) -> mm.MOTAccumulator:
    gt, pred = load_mot(gt_path), load_mot(pred_path)
    acc = mm.MOTAccumulator(auto_id=True)
    empty = (np.empty(0, dtype=int), np.empty((0, 4)))
    for f in range(1, max(list(gt) + list(pred) + [0]) + 1):
        g_ids, g_boxes = gt.get(f, empty)
        p_ids, p_boxes = pred.get(f, empty)
        dists = mm.distances.iou_matrix(g_boxes, p_boxes, max_iou=1.0 - iou_thresh)
        acc.update(g_ids, p_ids, dists)
    return acc


def evaluate(gt_path, pred_path, iou_thresh: float = 0.5) -> dict[str, float]:
    acc = accumulate(gt_path, pred_path, iou_thresh)
    summary = mm.metrics.create().compute(acc, metrics=METRICS, name="seq")
    return {k: float(v) for k, v in summary.iloc[0].items()}


def evaluate_many(
    pairs: dict[str, tuple[str, str]], iou_thresh: float = 0.5
):
    """pairs: name -> (gt_path, pred_path). Returns a DataFrame with an OVERALL row."""
    accs, names = [], []
    for name, (g, p) in pairs.items():
        accs.append(accumulate(g, p, iou_thresh))
        names.append(name)
    return mm.metrics.create().compute_many(
        accs, metrics=METRICS, names=names, generate_overall=True
    )
