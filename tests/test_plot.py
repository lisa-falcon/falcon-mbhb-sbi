"""src/plot.py report: the injection campaign PDF picks the latest finished run of every injection."""
import csv
import json

import numpy as np
import pytest

from conftest import REPO


def _fake_run(root, name, observed, ess, fig=True):
    d = root / name
    (d / "refine").mkdir(parents=True)
    (d / "config_frozen.yml").write_text(f"graph:\n  x:\n    observed: {observed}\n")
    (d / "refine/summary.json").write_text(json.dumps(dict(
        final_selection=dict(selected="refine"),
        diagnostics=dict(ess=ess * 50, efficiency=ess / 100, max_weight=0.01, khat=0.5))))
    if fig:
        import matplotlib.pyplot as plt
        plt.imsave(d / "compare_1src.png", np.ones((60, 60, 3)))


def test_injection_report(tmp_path):
    pytest.importorskip("matplotlib")
    import plot
    inj = REPO / "data/injections"
    if not (inj / "injection_005/meta.json").exists():
        pytest.skip("no data/injections")
    _fake_run(tmp_path, "261201-000000-1-inj005_1", inj / "injection_005/x_obs.npy", 3.0)
    _fake_run(tmp_path, "261202-000000-2-inj005_2", inj / "injection_005/x_obs.npy", 7.0)    # latest of 005
    _fake_run(tmp_path, "261202-000000-3-inj007_3", inj / "injection_007/x_obs.npy", 20.0)
    _fake_run(tmp_path, "261202-000000-4-inj009_4", inj / "injection_009/x_obs.npy", 5.0, fig=False)  # unfinished
    _fake_run(tmp_path, "261202-000000-5-radler_5", REPO / "data/radler/x_obs_ours_1d.npy", 50.0)   # not an injection
    out = plot.injection_report(tmp_path)
    assert out == tmp_path / "report.pdf" and out.stat().st_size > 0
    rows = list(csv.DictReader(open(tmp_path / "report.csv")))
    assert [int(r["index"]) for r in rows] == [5, 7]
    assert float(rows[0]["ess_pct"]) == pytest.approx(7.0) and rows[0]["run"].startswith("261202")
    snr = json.loads((inj / "injection_005/meta.json").read_text())["snr"]
    assert float(rows[0]["snr"]) == pytest.approx(snr)
    assert not list(tmp_path.glob(".report*"))                  # no temporary files left
