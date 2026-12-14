"""src/data.py rebuilds the committed Radler and multi-source observations bit for bit, builds injections in the
shipped format, and its options behave as documented."""
import json
import subprocess
import sys

import numpy as np
import pytest

import data
from conftest import REPO


def test_requires_an_option():
    r = subprocess.run([sys.executable, "src/data.py"], cwd=REPO, capture_output=True, text=True)
    assert r.returncode != 0 and "at least one" in r.stderr


def test_existing_outputs_are_skipped(capsys):
    data.make_radler()
    assert "already exist" in capsys.readouterr().out


def test_population_is_prefix_stable():
    b = data.prior_bounds()
    z100, s100 = data.draw_population(b, 100, data.INJECTION_SEED)
    z7, s7 = data.draw_population(b, 7, data.INJECTION_SEED)
    assert np.array_equal(z100[:7], z7) and s100[:7] == s7
    assert np.all((z100 >= b[:, 0]) & (z100 <= b[:, 1]))


def test_shipped_injections_format():
    """data/injections: 100 folders with the files and meta.json keys data.py writes, distinct seeds, truths in the box."""
    folder = REPO / "data/injections"
    if not (folder / "settings.json").exists():
        pytest.skip("no data/injections (python src/data.py --injections 100)")
    b, n = data.prior_bounds(), json.loads((folder / "settings.json").read_text())["n"]
    seeds = []
    for i in range(n):
        d = folder / f"injection_{i:03d}"
        meta = json.loads((d / "meta.json").read_text())
        assert list(meta) == ["index", "campaign_seed", *data.SEED_KEYS, "snr", "z_true", "labels"] and meta["index"] == i
        z = np.load(d / "z_true.npy")
        assert z.dtype == np.float64 and np.array_equal(z, meta["z_true"]) and np.all((z >= b[:, 0]) & (z <= b[:, 1]))
        assert np.load(d / "x_obs.npy").shape == (2, 8640)
        seeds += [meta[k] for k in data.SEED_KEYS]
    assert len(set(seeds)) == len(seeds)


@pytest.mark.parametrize("obs", ["radler/x_obs_ours_1d.npy", "injections/injection_013/x_obs.npy",
                                 "two_source_ovl/x_obs.npy", "three_source_ovl/x_obs.npy"])
def test_components_add_up(obs):
    """components.npz (h_inj of the reconstruction figure): sum of the signals + noise = the observation."""
    path = REPO / "data" / obs
    comp = path.parent / "components.npz"
    if not comp.exists():
        pytest.skip(f"no {comp.relative_to(REPO)} (python src/data.py; Radler needs {data.LDC_NOISELESS})")
    x = np.load(path).reshape(2, -1).astype(np.float64)
    with np.load(comp) as c:
        s, noise, z = c["s"].astype(np.float64), c["noise"].astype(np.float64), c["z_true"]
    assert s.ndim == 3 and s.shape[1:] == x.shape
    assert np.abs(s.sum(0) + noise - x).max() < 1e-4 * np.abs(x).max()
    truth = path.parent / ("z_true_1d.npy" if "radler" in obs else "z_true.npy")
    assert np.allclose(z, np.load(truth).reshape(-1))


@pytest.mark.slow
@pytest.mark.parametrize("n,name", [(2, "two_source_ovl"), (3, "three_source_ovl")])
def test_sources_reproduced(tmp_path, n, name):
    data.make_sources(n, out=tmp_path / name)
    for f in ("x_obs.npy", "z_true.npy"):
        assert np.array_equal(np.load(tmp_path / name / f), np.load(REPO / "data" / name / f)), f


@pytest.mark.slow
def test_injection_build(tmp_path):
    """--injections builds the shipped format: x_obs = s + noise exactly, the truth in the box, the SNR of s."""
    import simulator
    data.make_injections(2, out=tmp_path)
    b = data.prior_bounds()
    for i in range(2):
        d = tmp_path / f"injection_{i:03d}"
        meta = json.loads((d / "meta.json").read_text())
        with np.load(d / "components.npz") as c:
            assert np.array_equal(c["s"][0] + c["noise"], np.load(d / "x_obs.npy"))
            assert np.array_equal(c["z_true"], np.load(d / "z_true.npy"))
            assert np.isclose(meta["snr"], data._snr(c["s"][0], simulator.pipeline(1).exponent_scale))
        z = np.load(d / "z_true.npy")
        assert np.all((z >= b[:, 0]) & (z <= b[:, 1])) and np.array_equal(z, meta["z_true"])


@pytest.mark.slow
def test_radler_reproduced(tmp_path):
    if data.find_ldc_file() is None:
        pytest.skip(f"no {data.LDC_FILE} (see README)")
    data.make_radler(out=tmp_path)
    assert np.array_equal(np.load(tmp_path / "x_obs_ours_1d.npy"), np.load(REPO / "data/radler/x_obs_ours_1d.npy"))
    assert np.array_equal(np.load(tmp_path / "z_true_1d.npy"), np.load(REPO / "data/radler/z_true_1d.npy"))
    if data.find_ldc_file(data.LDC_NOISELESS) is not None and (REPO / "data/radler/components.npz").exists():
        with np.load(tmp_path / "components.npz") as a, np.load(REPO / "data/radler/components.npz") as b:
            assert all(np.array_equal(a[k], b[k]) for k in ("s", "noise", "z_true"))
