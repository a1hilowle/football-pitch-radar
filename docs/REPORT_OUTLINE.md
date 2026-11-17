# Report outline (IEEE double column, 4 to 6 pages excluding references)

Rubric (20 pts): Abstract+Intro 4, Technical methodology 6, Experiments+analysis 6, Completeness+professionalism 4.

| Section | Pages | Must contain | Rubric |
|---|---|---|---|
| Title, authors, affiliation | - | project title, both names, TMU | 4 |
| Abstract | 0.2 | problem, approach, main numbers, **code link at the end** | 4 |
| 1. Introduction | 0.8 | why pitch-space tracking matters; related work with citations (detection, MOT, sports tracking, pitch registration); your approach; 3 bullet contributions | 4 |
| 2. Technical Approach | 1.5 | pipeline diagram; detector; tracking (Kalman + association, ReID); team assignment; pitch registration (RANSAC homography, equations, smoothing); projection of feet | 6 |
| 3. Experiments and Analysis | 2.0 | datasets and splits; implementation details (weights, imgsz, thresholds, hardware: Colab GPU); metrics; tables for E1-E6; qualitative figures; discussion of failures | 6 |
| 4. Conclusion | 0.4 | findings, limitations, future work; **member roles** | 4 |
| References | extra | IEEE style, every dataset/tool/paper used | 4 |

## Figures and tables to plan for
1. Pipeline diagram (Fig. 1).
2. Qualitative result: annotated frame next to radar view.
3. Homography: success vs failure frames, reprojection error plot over time.
4. Tracking table (E2) and detector table (E1).
5. Homography ablation table (E4).
6. Failure-case montage.

All figures: high resolution, inline, cross-referenced in the text, with captions that stand alone.

## Equations worth writing out
- Homography: x' ~ H x, with H estimated from point correspondences (DLT + RANSAC).
- Feet projection: p_pitch = H * [u, v_bottom, 1]^T, then normalise.
- Smoothing: exponential average of the anchor projections.
- Tracking association cost (IoU / appearance) and the Kalman prediction step.
- Metrics: IDF1, MOTA, HOTA definitions (cite the papers).

## References to find and verify before citing
Check every entry yourself before it goes in the report.
- ByteTrack (Zhang et al., ECCV 2022); BoT-SORT (Aharon et al., 2022).
- SportsMOT (Cui et al., ICCV 2023); the SoccerNet papers if you use it.
- HOTA (Luiten et al., IJCV 2021) and TrackEval; CLEAR MOT (Bernardin and Stiefelhagen, 2008); IDF1 (Ristani et al., 2016).
- Hartley and Zisserman, Multiple View Geometry (homography, DLT).
- Ultralytics YOLO, Roboflow datasets and Roboflow `sports` (if used), with their licences.

## Integrity checklist
- Own words throughout; Turnitin checks text and structure.
- Third-party code is cited and acknowledged in the text, not only in the README.
- The code link works while logged out.
- Roles of both members are stated.
