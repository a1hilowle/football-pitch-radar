# Plan, roles and timeline

Deadline: **Monday Dec 14, 11:59 PM** (D2L: PDF report + shared code link). 4 to 6 pages in IEEE double-column format, excluding references. Started Tue Nov 17.

## Scope
Core pipeline and its experiments only: detection, tracking, team assignment, pitch homography, projection, radar view. No tactics module, no event spotting, no multi-match analysis. If everything finishes early, the only stretch goals are the ball experiment (E3) and a nicer demo video.

## Roles (declare in the report's Conclusion)
| | Student A | Student B |
|---|---|---|
| Owns | detection, tracking, team assignment | pitch keypoints, homography, projection, radar |
| Experiments | E1, E2, E3, E5 | E4, E6 |
| Report sections | Detection/tracking/team parts of Technical Approach and Experiments | Homography/projection parts of Technical Approach and Experiments |
| Shared | evaluation scripts, figures, Introduction/Related Work, Abstract, repo README, demo video | |

Fill in names: A = ______, B = ______

## Milestones
| Dates | Goal | Done when |
|---|---|---|
| Nov 17-21 | Setup and baselines | Colab runs for both; `check_gpu.py` and `pytest` pass; datasets chosen and downloaded; baseline YOLO runs on a clip; SportsMOT football sequences load; NDA for SoccerNet submitted (optional backup) |
| Nov 22-28 | Core pipeline working | Fine-tuned detector; ByteTrack output evaluated on SportsMOT (E1/E2 baselines); pitch-keypoint model trained and `keypoint_to_landmark` filled in; first radar view on a wide-shot clip |
| Nov 29-Dec 5 | Experiments | E1-E6 run; result tables and figures drafted; failure examples collected |
| Dec 6-11 | Writing | Full draft in IEEE template; pipeline diagram; figures with captions; README and code cleaned; demo video exported |
| Dec 12-13 | Buffer | Page count, references, code link, Turnitin-safe wording, both members read the whole report |
| Dec 14 | Submit early in the day | PDF uploaded to D2L, code link opens in a private/incognito window |

Start writing Introduction and Related Work in the first week; they don't depend on results.

## Risks and fallbacks
| Risk | Fallback |
|---|---|
| Colab GPU unavailable or disconnects | train on Drive with `resume=True`; shorter runs; smaller model; split runs across both teammates' accounts |
| Homography fails on many frames | use wide-shot clips first; report the failure rate and diagnose it (that is analysis, not a flaw) |
| No pitch-keypoint dataset fits | train on the Roboflow keypoint set with the most images; reduce the landmark set |
| SoccerNet NDA slow | everything else works without it; ground-truth pitch coordinates are a bonus |
| Scope creep | anything not in E1-E6 waits until Dec 5 |
