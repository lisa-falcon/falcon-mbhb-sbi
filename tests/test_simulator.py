"""simulator.py: the observation pipeline (noise normalisation, linearity) and the rippleGW import order."""
import json
import subprocess
import sys

import numpy as np
import pytest

from conftest import REPO

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def bp():
    import simulator
    return simulator.pipeline(1)


def test_import_order():
    """rippleGW must be imported before mbhb_ns (see coordinates.import_mbhb_ns)."""
    import coordinates as C
    C.import_mbhb_ns()
    keys = list(sys.modules)
    assert keys.index("ripplegw") < keys.index("mbhb_ns")


def test_noise_is_white_unit_variance(bp):
    import jax
    n = bp.noise(jax.random.PRNGKey(3), np.zeros((4, 11)))
    assert n.shape == (4, 2, 8640)
    core = n[:, :, 1000:-1000]                       # away from the taper
    assert abs(core.std() - 1.0) < 0.03
    assert abs(core.mean()) < 0.02


def test_noise_reproducible(bp):
    import jax
    a = bp.noise(jax.random.PRNGKey(11), np.zeros((1, 11)))
    b = bp.noise(jax.random.PRNGKey(11), np.zeros((1, 11)))
    assert np.array_equal(a, b)


def test_clean_signal_radler_snr(bp):
    import coordinates as C
    z = np.load(REPO / "data/radler/z_true_1d.npy").astype(np.float64)
    s = bp.clean(C.z_to_theta11(z[None]))[0]
    snr = np.sqrt(bp.exponent_scale * np.sum(s.astype(np.float64) ** 2))
    assert 385 < snr < 395                           # data/README: ~390


def test_frames_agree():
    """The L-frame node at L-frame parameters gives the SSB node's signal."""
    import coordinates as C
    import simulator
    z = np.load(REPO / "data/radler/z_true_1d.npy").astype(np.float64)[None]
    a = simulator.CleanSignal(chunk=2).simulate_batch(1, z)
    b = simulator.CleanSignalLframe(chunk=2).simulate_batch(1, C.ssb_to_lframe_z(z))
    assert np.abs(a - b).max() < 1e-3 * np.abs(a).max()


def test_multi_source_observation_is_sum():
    """components.npz: x_obs = sum of the sources' clean signals + noise (float32 rounding)."""
    for name in ("two_source_ovl", "three_source_ovl"):
        d = np.load(REPO / "data" / name / "components.npz")
        x = np.load(REPO / "data" / name / "x_obs.npy")
        assert np.abs(d["s"].sum(0) + d["noise"] - x).max() < 1e-3
