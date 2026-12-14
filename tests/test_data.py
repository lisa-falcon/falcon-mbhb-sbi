"""src/data.py rebuilds the committed observations bit for bit, and its options behave as documented."""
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


def test_population_matches_injections():
    folder = REPO / "data/injections"
    if not (folder / "settings.json").exists():
        pytest.skip("no data/injections (python src/data.py --injections 100)")
    s = json.loads((folder / "settings.json").read_text())
    z, seeds = data.draw_population(data.prior_bounds(), s["n"], s["seed"])
    for i in (0, 13, s["n"] - 1):
        d = folder / f"injection_{i:03d}"
        assert np.array_equal(np.load(d / "z_true.npy"), z[i])
        meta = json.loads((d / "meta.json").read_text())
        assert all(meta[k] == seeds[i][k] for k in data.SEED_KEYS)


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
def test_injection_reproduced(tmp_path):
    folder = REPO / "data/injections/injection_005"
    if not folder.exists():
        pytest.skip("no data/injections")
    data.make_injections(8, out=tmp_path)            # chunk 4: injection 5 is in the second chunk
    for f in ("x_obs.npy", "z_true.npy"):
        assert np.array_equal(np.load(tmp_path / "injection_005" / f), np.load(folder / f)), f
    if (folder / "components.npz").exists():
        with np.load(tmp_path / "injection_005/components.npz") as a, np.load(folder / "components.npz") as b:
            assert all(np.array_equal(a[k], b[k]) for k in ("s", "noise", "z_true"))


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
