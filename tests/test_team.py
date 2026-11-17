import numpy as np

from pitchradar.team import TeamClassifier, jersey_feature, torso_crop


def crop(color_bgr, seed, grass_frac=0.3):
    """Synthetic torso crop: jersey colour plus some grass pixels and noise."""
    rng = np.random.default_rng(seed)
    img = np.empty((24, 16, 3), np.uint8)
    img[:] = color_bgr
    mask = rng.random((24, 16)) < grass_frac
    img[mask] = (40, 160, 40)  # green
    noise = rng.integers(-8, 9, img.shape)
    return np.clip(img.astype(int) + noise, 0, 255).astype(np.uint8)


RED, BLUE, YELLOW = (30, 30, 200), (200, 60, 30), (30, 220, 230)


def feats(color, n, seed0):
    return np.stack([jersey_feature(crop(color, seed0 + i)) for i in range(n)])


def test_grass_pixels_are_ignored():
    f_with = jersey_feature(crop(RED, 1, grass_frac=0.4))
    f_without = jersey_feature(crop(RED, 1, grass_frac=0.0))
    assert np.linalg.norm(f_with - f_without) < 12  # Lab units


def test_two_teams_separate_and_referee_is_outlier():
    train = np.vstack([feats(RED, 30, 0), feats(BLUE, 30, 100)])
    clf = TeamClassifier(outlier_sigma=3.0).fit(train)
    red = clf.predict(feats(RED, 10, 500))
    blue = clf.predict(feats(BLUE, 10, 600))
    assert len(set(red)) == 1 and len(set(blue)) == 1
    assert red[0] != blue[0] and red[0] in (0, 1) and blue[0] in (0, 1)
    ref = clf.predict(feats(YELLOW, 5, 700))
    assert np.all(ref == -1)


def test_torso_crop_bounds():
    frame = np.zeros((100, 200, 3), np.uint8)
    c = torso_crop(frame, (50, 10, 90, 90))
    assert c.shape[0] > 0 and c.shape[1] > 0
    assert torso_crop(frame, (300, 10, 320, 90)).size == 0  # fully outside
    assert jersey_feature(np.zeros((2, 2, 3), np.uint8)) is None  # too small
