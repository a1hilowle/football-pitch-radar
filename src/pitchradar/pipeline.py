"""End-to-end pipeline: video -> tracks, teams, pitch coordinates, radar video.

Outputs written to out_dir:
  tracks.csv   frame, track_id, class, team, x_m, y_m, x1, y1, x2, y2
  frames.csv   per-frame homography diagnostics (for the homography experiment)
  mot.txt      MOTChallenge-format boxes of person classes (for tracking eval)
  preview.mp4  annotated frame next to the radar view

STATUS: the geometry, team and evaluation parts are unit-tested on synthetic
data. This module needs real model weights (detector + pitch-keypoint model)
and has NOT yet been run end to end. Expect to debug it on first use.
"""
from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from .detect_track import iter_tracked_frames
from .eval_mot import write_mot
from .homography import HomographySmoother, estimate_homography, project_points
from .pitch import PITCH_LENGTH, PITCH_WIDTH, draw_pitch, draw_points, landmarks
from .team import TeamClassifier, jersey_feature, torso_crop

TEAM_COLORS = {0: (0, 0, 255), 1: (255, 0, 0), -1: (0, 255, 255), -2: (200, 200, 200)}
RADAR_SCALE, RADAR_MARGIN = 8.0, 24
PREVIEW_H = 540


def keypoint_correspondences(kp_result, idx_to_landmark: dict[int, str], conf_thr: float):
    """Image points and matching pitch points from one pose-model result."""
    empty = np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
    kp = kp_result.keypoints
    if kp is None or kp.xy is None or len(kp.xy) == 0:
        return empty
    xy = kp.xy[0].cpu().numpy()
    conf = kp.conf[0].cpu().numpy() if kp.conf is not None else np.ones(len(xy))
    lm = landmarks()
    img_pts, pitch_pts = [], []
    for i, (p, c) in enumerate(zip(xy, conf)):
        name = idx_to_landmark.get(i)
        if name is None or c < conf_thr:
            continue
        img_pts.append(p)
        pitch_pts.append(lm[name])
    if not img_pts:
        return empty
    return np.array(img_pts, np.float32), np.array(pitch_pts, np.float32)


def _combine(ann: np.ndarray, radar: np.ndarray) -> np.ndarray:
    def fit(img):
        s = PREVIEW_H / img.shape[0]
        return cv2.resize(img, (int(img.shape[1] * s), PREVIEW_H))

    return np.hstack([fit(ann), fit(radar)])


def run(video_path: str, cfg: dict, out_dir: str, max_frames: int | None = None) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    d, t, k, hc, tc = cfg["detector"], cfg["tracker"], cfg["pitch_keypoints"], cfg["homography"], cfg["team"]

    names = {int(i): n for i, n in d["class_names"].items()}
    name_to_id = {n: i for i, n in names.items()}
    person_ids = {name_to_id[n] for n in ("player", "goalkeeper", "referee") if n in name_to_id}
    player_id, ball_id = name_to_id.get("player"), name_to_id.get("ball")

    kp_model = None
    if k.get("weights"):
        from ultralytics import YOLO

        kp_model = YOLO(k["weights"])
    idx_to_landmark = {int(i): n for i, n in (k.get("keypoint_to_landmark") or {}).items()}

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.release()

    team_clf = TeamClassifier(outlier_sigma=tc["outlier_sigma"])
    fitted, pending = False, []  # pending: (row dict, feature)
    smoother, writer = None, None
    rows, frame_rows, mot_rows = [], [], []

    for fd in iter_tracked_frames(
        video_path,
        d["weights"],
        tracker=t["config"],
        imgsz=d["imgsz"],
        conf=d["conf"],
        device=d["device"],
        classes=d.get("track_classes"),
    ):
        if max_frames is not None and fd.frame_idx >= max_frames:
            break
        fh, fw = fd.frame.shape[:2]
        if smoother is None:
            smoother = HomographySmoother(fw, fh, hc["smooth_alpha"], hc["max_hold"])

        # --- pitch registration ---
        H_raw, n_kp, n_inl, err = None, 0, 0, None
        if kp_model is not None:
            r = kp_model.predict(fd.frame, conf=k["conf"], device=d["device"], verbose=False)[0]
            ip, pp = keypoint_correspondences(r, idx_to_landmark, k["conf"])
            res = estimate_homography(ip, pp, hc["ransac_px"], k["min_points"])
            H_raw, n_kp, n_inl, err = res.H_img2pitch, res.n_points, res.n_inliers, res.reproj_px
        H = smoother.update(H_raw)
        frame_rows.append(
            dict(frame=fd.frame_idx + 1, n_kp=n_kp, n_inliers=n_inl,
                 reproj_px=err if err is not None else "", raw_ok=int(H_raw is not None),
                 used_ok=int(H is not None))
        )

        # --- people ---
        ann = fd.frame.copy()
        radar = draw_pitch(RADAR_SCALE, RADAR_MARGIN)
        radar_pts, radar_cols, radar_ids = [], [], []
        for j in range(len(fd.xyxy)):
            c, tid = int(fd.cls[j]), int(fd.track_id[j])
            x1, y1, x2, y2 = fd.xyxy[j]
            if c in person_ids and tid >= 0:
                mot_rows.append((fd.frame_idx + 1, tid, x1, y1, x2 - x1, y2 - y1, fd.conf[j]))
                pos = (np.nan, np.nan)
                if H is not None:
                    pos = tuple(project_points(H, [[(x1 + x2) / 2, y2]])[0])
                row = dict(frame=fd.frame_idx + 1, track_id=tid, cls=names[c], team=-2,
                           x_m=pos[0], y_m=pos[1], x1=x1, y1=y1, x2=x2, y2=y2)
                if c == player_id:
                    feat = jersey_feature(torso_crop(fd.frame, fd.xyxy[j]))
                    if feat is not None:
                        if fitted:
                            row["team"] = int(team_clf.predict(feat[None])[0])
                        else:
                            pending.append((row, feat))
                rows.append(row)
                col = TEAM_COLORS.get(row["team"], TEAM_COLORS[-2])
                cv2.rectangle(ann, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
                cv2.putText(ann, str(tid), (int(x1), int(y1) - 4), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, col, 1, cv2.LINE_AA)
                if np.isfinite(pos[0]) and -5 < pos[0] < PITCH_LENGTH + 5 and -5 < pos[1] < PITCH_WIDTH + 5:
                    radar_pts.append(pos)
                    radar_cols.append(col)
                    radar_ids.append(tid)
            elif ball_id is not None and c == ball_id:
                cv2.circle(ann, (int((x1 + x2) / 2), int((y1 + y2) / 2)), 6, (255, 255, 255), 2)
        if radar_pts:
            draw_points(radar, radar_pts, radar_cols, radar_ids, RADAR_SCALE, RADAR_MARGIN)

        # --- fit team clusters once enough crops have been seen ---
        if not fitted and fd.frame_idx + 1 >= tc["fit_frames"] and len(pending) >= 10:
            team_clf.fit(np.stack([f for _, f in pending]))
            labels = team_clf.predict(np.stack([f for _, f in pending]))
            for (r_, _), lab in zip(pending, labels):
                r_["team"] = int(lab)
            pending.clear()
            fitted = True

        frame = _combine(ann, radar)
        if writer is None:
            writer = cv2.VideoWriter(str(out / "preview.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                     fps, (frame.shape[1], frame.shape[0]))
        writer.write(frame)

    if writer is not None:
        writer.release()

    def dump(name, data):
        if not data:
            return
        with open(out / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)

    dump("tracks.csv", rows)
    dump("frames.csv", frame_rows)
    write_mot(out / "mot.txt", mot_rows)

    n = max(len(frame_rows), 1)
    return {
        "frames": len(frame_rows),
        "homography_valid_pct": 100.0 * sum(r["used_ok"] for r in frame_rows) / n,
        "team_model_fitted": fitted,
    }
