import numpy as np

from pitchradar.eval_mot import evaluate, write_mot


def make_rows(swap_after=None, n=10):
    """Two players moving apart. Optionally swap predicted IDs after a frame."""
    gt, pred = [], []
    for f in range(1, n + 1):
        a = (f, 1, 10 + 5 * f, 100, 40, 90, 1)
        b = (f, 2, 600 - 5 * f, 300, 40, 90, 1)
        gt += [a, b]
        ida, idb = 1, 2
        if swap_after is not None and f > swap_after:
            ida, idb = 2, 1
        pred += [(f, ida) + a[2:], (f, idb) + b[2:]]
    return gt, pred


def test_perfect_tracking(tmp_path):
    gt, pred = make_rows()
    write_mot(tmp_path / "gt.txt", gt)
    write_mot(tmp_path / "pred.txt", pred)
    m = evaluate(tmp_path / "gt.txt", tmp_path / "pred.txt")
    assert np.isclose(m["idf1"], 1.0)
    assert np.isclose(m["mota"], 1.0)
    assert m["num_switches"] == 0


def test_id_switch_is_penalised(tmp_path):
    gt, _ = make_rows()
    _, pred = make_rows(swap_after=5)
    write_mot(tmp_path / "gt.txt", gt)
    write_mot(tmp_path / "pred.txt", pred)
    m = evaluate(tmp_path / "gt.txt", tmp_path / "pred.txt")
    assert m["num_switches"] >= 1
    assert m["idf1"] < 1.0
    assert m["mota"] < 1.0


def test_missing_detections(tmp_path):
    gt, pred = make_rows()
    pred = [r for r in pred if not (r[1] == 2 and r[0] > 5)]  # lose player 2 after frame 5
    write_mot(tmp_path / "gt.txt", gt)
    write_mot(tmp_path / "pred.txt", pred)
    m = evaluate(tmp_path / "gt.txt", tmp_path / "pred.txt")
    assert m["num_misses"] == 5
    assert m["num_false_positives"] == 0
