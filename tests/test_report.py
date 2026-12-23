import json
import os
import sys
import types

import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("scipy")
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.modules.setdefault("odom_to_tum", types.SimpleNamespace(main=lambda *a: None))  # needs ROS; .tum inputs do not
import report  # noqa: E402


def write(path, t):
    rows = np.zeros((len(t), 8))
    rows[:, 0], rows[:, 1], rows[:, 7] = t, np.arange(len(t)) * 0.1, 1.0
    np.savetxt(path, rows)


def run(tmp_path, monkeypatch, extra, times=None):
    out = tmp_path / "out"
    out.mkdir()
    write(out / "gt.tum", np.arange(50) * 0.1)
    write(tmp_path / "e.tum", np.arange(50) * 0.1 if times is None else times)
    monkeypatch.setattr(sys, "argv", ["report.py", "--bag", "b", "--gt", "/gt", "--out", str(out),
                                      "--est", f"e={tmp_path / 'e.tum'}"] + extra)
    return report.main(), out


def test_json_envelope_and_header(tmp_path, monkeypatch):
    code, out = run(tmp_path, monkeypatch, ["--json"])
    d = json.loads((out / "report.json").read_text())
    assert code == 0 and d["status"] == "ok" and d["tool"] == "lio_report"
    assert {f["code"] for f in d["findings"]} == {"APE_RMSE", "RPE_RMSE"}
    assert "RPE window: 1 m" in (out / "report.md").read_text()


def test_limit_makes_error(tmp_path, monkeypatch):
    code, out = run(tmp_path, monkeypatch, ["--max-ape", "-1"])
    assert code == 1 and json.loads((out / "report.json").read_text())["status"] == "error"


def test_bad_file_stops_before_scoring(tmp_path, monkeypatch):
    with pytest.raises(SystemExit) as e:
        run(tmp_path, monkeypatch, [], times=(np.arange(50) * 0.1)[::-1])
    assert e.value.code == 1 and not (tmp_path / "out" / "report.md").exists()
