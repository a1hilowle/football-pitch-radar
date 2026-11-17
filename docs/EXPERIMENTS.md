# Experiments

Research question: **how do the choices in each pipeline stage affect identity consistency and the accuracy of projected pitch positions on broadcast soccer video?**

Keep every run reproducible: one config per run in `configs/`, fixed seeds, the git commit hash and dataset versions in the table.

| ID | Owner | Question | Variants | Metrics | Data |
|---|---|---|---|---|---|
| E0 | both | Does the pipeline run end to end? | baseline config on 1 clip | runs, FPS | any wide-shot clip |
| E1 | A | Detector size vs accuracy and speed | small vs medium YOLO variant (Ultralytics current release) | mAP50, mAP50-95, per-class AP (ball is the hard one), FPS | Roboflow detection set, held-out split |
| E2 | A | Does the tracker or ReID matter? | ByteTrack; BoT-SORT without ReID; BoT-SORT with ReID (if your Ultralytics version supports it) | IDF1, MOTA, ID switches (HOTA via TrackEval) | SportsMOT football val sequences |
| E3 | A (stretch) | Does sliced/tiled inference help the ball? | full frame vs tiled inference | ball recall at fixed precision, FPS | ball-labelled images |
| E4 | B | How much do RANSAC, smoothing and holding help? | no smoothing (`smooth_alpha: 1.0`, `max_hold: 0`); smoothing only; smoothing + hold; vary `ransac_px` and `min_points` | reprojection error (px), % frames with a valid homography, projected-position jitter on stationary points | held-out keypoint-annotated frames; wide-shot clips |
| E5 | A | How accurate is team assignment? | Lab vs HSV features; with/without grass masking | accuracy on ~200 hand-labelled player crops, referee/goalkeeper outlier rate | crops from your clips |
| E6 | B | Are projected positions plausible end to end? | full pipeline, best config | % projected feet inside the pitch; penalty-box size consistency; measured pitch-line distances; runtime. Positional error in metres only if ground truth is available (SoccerNet) | wide-shot clips |

## Reporting rules
- Every table: mean over sequences, state the number of sequences/frames, and the config.
- Every number in the report must be reproducible from a script in the repo.
- Include qualitative figures: a success, a typical failure, and a homography failure.
- Honest negative results are fine. A clear explanation of why something failed scores better than an unexplained claim.

## Ground truth caveat
SportsMOT has tracking boxes but no pitch coordinates and no ball. The Roboflow sets have boxes/keypoints but no tracks. Only SoccerNet's game-state data (NDA-gated) would give true pitch positions. Without it, E4/E6 use reprojection error and plausibility checks, and the report should say so.
