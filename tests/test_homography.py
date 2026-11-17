import cv2
import numpy as np

from pitchradar import pitch
from pitchradar.homography import (
    HomographySmoother,
    estimate_homography,
    is_plausible,
    project_points,
)

W, H = 1280, 720


def make_H_pitch2img(shift=0.0):
    src = np.float32([[0, 0], [105, 0], [105, 68], [0, 68]])
    dst = np.float32([[300 + shift, 200], [980 + shift, 200], [1270 + shift, 690], [10 + shift, 690]])
    return cv2.getPerspectiveTransform(src, dst)


def correspondences(Hp2i, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    names = list(pitch.landmarks().keys())
    pp = pitch.landmark_array(names)
    ip = project_points(Hp2i, pp) + rng.normal(0, noise, (len(pp), 2))
    return ip.astype(np.float32), pp


def test_recovers_known_homography():
    Hp2i = make_H_pitch2img()
    ip, pp = correspondences(Hp2i, noise=1.0)
    res = estimate_homography(ip, pp, ransac_px=8.0)
    assert res.H_img2pitch is not None
    assert res.reproj_px < 3.0
    # project a known image point back to the pitch: should be near ground truth
    truth_pitch = np.array([[40.0, 20.0]])
    img_pt = project_points(Hp2i, truth_pitch)
    est = project_points(res.H_img2pitch, img_pt)
    assert np.linalg.norm(est - truth_pitch) < 0.5  # within half a metre


def test_ransac_rejects_outliers():
    Hp2i = make_H_pitch2img()
    ip, pp = correspondences(Hp2i, noise=0.5)
    ip[0] += 150
    ip[5] -= 120
    res = estimate_homography(ip, pp, ransac_px=8.0)
    assert res.H_img2pitch is not None
    assert res.n_inliers <= len(ip) - 2
    assert res.reproj_px < 3.0


def test_too_few_points_returns_none():
    ip, pp = correspondences(make_H_pitch2img())
    res = estimate_homography(ip[:3], pp[:3])
    assert res.H_img2pitch is None


def test_plausibility():
    ip, pp = correspondences(make_H_pitch2img())
    good = estimate_homography(ip, pp).H_img2pitch
    assert is_plausible(good, W, H)
    assert not is_plausible(None, W, H)
    assert not is_plausible(np.eye(3) * 1e-12, W, H)
    far = good.copy()
    far[0, 2] += 5000  # shifts everything thousands of metres away
    assert not is_plausible(far, W, H)


def test_smoother_holds_then_drops_and_smooths():
    sm = HomographySmoother(W, H, alpha=0.5, max_hold=2)
    Hs = []
    for s in (0.0, 4.0, 8.0):
        ip, pp = correspondences(make_H_pitch2img(shift=s))
        Hs.append(estimate_homography(ip, pp).H_img2pitch)
    out0 = sm.update(Hs[0])
    assert out0 is not None
    # a point in the image: smoothed result lies between the raw first and second estimates
    pt = np.array([[640.0, 600.0]])
    p_raw0, p_raw1 = project_points(Hs[0], pt)[0], project_points(Hs[1], pt)[0]
    p_sm = project_points(sm.update(Hs[1]), pt)[0]
    lo, hi = np.minimum(p_raw0, p_raw1) - 1e-6, np.maximum(p_raw0, p_raw1) + 1e-6
    assert np.all(p_sm >= lo) and np.all(p_sm <= hi)
    # detection failures: held for max_hold frames, then dropped
    assert sm.update(None) is not None
    assert sm.update(None) is not None
    assert sm.update(None) is None
    # recovers afterwards
    assert sm.update(Hs[2]) is not None


def test_no_smoothing_when_alpha_one():
    sm = HomographySmoother(W, H, alpha=1.0, max_hold=0)
    ip, pp = correspondences(make_H_pitch2img(shift=0))
    H1 = estimate_homography(ip, pp).H_img2pitch
    ip, pp = correspondences(make_H_pitch2img(shift=10))
    H2 = estimate_homography(ip, pp).H_img2pitch
    sm.update(H1)
    out = sm.update(H2)
    pt = np.array([[640.0, 600.0]])
    assert np.allclose(project_points(out, pt), project_points(H2, pt), atol=1e-3)
    assert sm.update(None) is None  # max_hold=0 drops immediately
