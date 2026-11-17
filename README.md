# Pitch Radar: single-camera football tracking with a bird's-eye view

Course project for CPS 843 Computer Vision (Toronto Metropolitan University).

**Question.** Broadcast soccer video is a moving, zooming perspective view. Can we recover where every player is on the pitch, in metres, from one camera, and how do the choices in each stage (detector, tracker, ReID, homography smoothing) affect identity consistency and position accuracy?

```
video frame
  -> 1. detect players / goalkeepers / referees / ball       (YOLO, fine-tuned)
  -> 2. track across frames, keep identities                  (ByteTrack / BoT-SORT)
  -> 3. assign teams from jersey colour                       (Lab colour + k-means)
  -> 4. detect pitch keypoints -> RANSAC homography -> smooth (OpenCV)
  -> 5. project each player's feet onto a 105 x 68 m pitch    (homography)
  -> 6. radar view + tracks.csv + MOT file for evaluation
```

## Quickstart (Google Colab, recommended)
1. Zip this folder and put `football-pitch-radar.zip` in `MyDrive/football-pitch-radar/` (or push to GitHub).
2. Open `notebooks/colab_quickstart.ipynb` in Colab, pick a GPU runtime, run the cells.
3. See `docs/SETUP.md` for details and for the local-GPU notes.

Unit tests (no GPU or model weights needed): `pip install -r requirements.txt && pytest -q`

## Layout
| Path | What |
|---|---|
| `src/pitchradar/pitch.py` | 105 x 68 m pitch template, named landmarks, radar drawing |
| `src/pitchradar/homography.py` | RANSAC homography, plausibility check, temporal smoother |
| `src/pitchradar/team.py` | jersey-colour team assignment with referee/outlier label |
| `src/pitchradar/detect_track.py` | Ultralytics YOLO detection + tracking wrapper |
| `src/pitchradar/eval_mot.py` | IDF1 / MOTA / ID-switch evaluation (MOTChallenge files) |
| `src/pitchradar/pipeline.py` | end-to-end pipeline and outputs |
| `scripts/` | `check_gpu.py`, `download_sportsmot.py`, `run_pipeline.py`, `eval_tracking.py` |
| `configs/default.yaml` | all pipeline settings; copy per experiment |
| `docs/` | `PLAN.md` (timeline, roles), `EXPERIMENTS.md`, `REPORT_OUTLINE.md`, `SETUP.md` |

## Status (honest)
| Part | State |
|---|---|
| Pitch template, homography, smoother, team clustering | written; 12 unit tests on synthetic data pass |
| MOT evaluation (`eval_mot.py`) | written with 3 unit tests that have **not been run yet** (needs `motmetrics`); run `pytest -q` in Colab first |
| Detection/tracking wrapper, `pipeline.py` | written, **not yet run with real weights**; expect small fixes on first use |
| Datasets, fine-tuned weights, pitch-keypoint model, `keypoint_to_landmark` mapping | **to do** (needs your chosen datasets) |
| HOTA | not in `eval_mot.py`; compute with TrackEval for the final tables |

## Licences and credit (needed for the report)
- Ultralytics YOLO is AGPL-3.0. Fine for coursework; check before any commercial reuse.
- Cite every dataset and tool you use: SportsMOT, your Roboflow datasets (their pages give BibTeX), ByteTrack, BoT-SORT, TrackEval, Roboflow `sports` (if you use its code), Ultralytics.
- Do not commit datasets, weights or API keys. `.gitignore` already excludes them.

## Team
Roles are declared in `docs/PLAN.md` and must be repeated in the report's Conclusion.
