import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import tum_check as t  # noqa: E402


def traj(n=10):
    a = np.zeros((n, 8))
    a[:, 0] = np.arange(n) * 0.1
    a[:, 1] = np.arange(n) * 0.01
    a[:, 7] = 1.0
    return a


def codes(a, **k):
    return {f["code"] for f in t.check(a, **k)}


def test_clean():
    assert t.check(traj()) == []


def test_backwards_and_dup():
    a = traj(); a[5, 0] = a[3, 0]
    assert "NONMONOTONIC_TIME" in codes(a)
    a = traj(); a[5, 0] = a[4, 0]
    assert codes(a) == {"DUPLICATE_TIME"}


def test_gap_jump_quat_nan():
    a = traj(); a[5:, 0] += 5
    assert codes(a) == {"TIME_GAP"}
    a = traj(); a[5:, 1] += 10
    assert codes(a) == {"POSE_JUMP"}
    a = traj(); a[2, 7] = 2.0
    assert codes(a) == {"QUAT_NOT_UNIT"}
    a = traj(); a[2, 3] = np.nan
    assert "NAN_VALUES" in codes(a)


def test_empty_and_bad_rows(tmp_path):
    p = tmp_path / "x.tum"
    p.write_text("# c\n0 0 0 0 0 0 0 1\n1 2 3\nfoo\n")
    arr, bad = t.load(str(p))
    assert len(arr) == 1 and bad == 2
    assert codes(np.zeros((0, 8))) == {"EMPTY"}


def test_envelope_and_exit(tmp_path, capsys):
    p = tmp_path / "bad.tum"
    a = traj(); a[3, 0] = -1
    np.savetxt(p, a)
    assert t.main([str(p), "--json"]) == 1
    j = json.loads(capsys.readouterr().out)
    assert j["schema_version"] == 1 and j["status"] == "error" and j["exit_code"] == 1
    assert t.main([str(tmp_path / "nope.tum")]) == 2
