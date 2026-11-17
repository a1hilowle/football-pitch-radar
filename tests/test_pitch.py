import math

import numpy as np

from pitchradar import pitch


def test_key_landmarks():
    lm = pitch.landmarks()
    assert lm["l_pen_spot"] == (11.0, 34.0)
    assert lm["r_pen_spot"] == (94.0, 34.0)
    assert lm["centre"] == (52.5, 34.0)
    # penalty area is 16.5 m deep and 40.32 m wide
    assert math.isclose(lm["l_pa_top_front"][0], 16.5)
    width = lm["l_pa_bottom_front"][1] - lm["l_pa_top_front"][1]
    assert math.isclose(width, 40.32, abs_tol=1e-6)


def test_penalty_arc_points_lie_on_circle():
    lm = pitch.landmarks()
    for side in ("l", "r"):
        spot = np.array(lm[f"{side}_pen_spot"])
        for end in ("top", "bottom"):
            d = np.linalg.norm(np.array(lm[f"{side}_arc_{end}"]) - spot)
            assert math.isclose(d, 9.15, abs_tol=1e-6)


def test_draw_pitch_shape_and_px_mapping():
    img = pitch.draw_pitch(scale=8.0, margin=24)
    w, h = pitch.pitch_image_size(8.0, 24)
    assert img.shape == (h, w, 3)
    px = pitch.pitch_to_px([(0, 0), (105, 68)], 8.0, 24)
    assert np.allclose(px, [[24, 24], [24 + 840, 24 + 544]])
