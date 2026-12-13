"""likelihood.py: the basis decomposition, the angle-grid marginal and its multi-source importance sampling."""
import numpy as np
import pytest

import coordinates as C
from conftest import REPO

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def two():
    from likelihood import MarginalLogL
    x = np.load(REPO / "data/two_source_ovl/x_obs.npy")
    z = np.load(REPO / "data/two_source_ovl/z_true.npy").astype(np.float64)[None]
    return MarginalLogL(x, n_sources=2, grid=12, k_outer=512, device="cpu", seed=1), z


def test_direct_equals_quadratic(two):
    L, z = two
    rng = np.random.default_rng(0)
    zz = np.repeat(z, 3, 0)
    zz[:, [4, 15]] = rng.uniform(0, 2 * np.pi, (3, 2))
    zz[:, [8, 19]] = rng.uniform(0, np.pi, (3, 2))
    d, q = L.direct(zz), L.quadratic(zz)
    assert np.allclose(d, q, rtol=1e-6, atol=1e-3), (d, q)


def test_single_source_grid_is_exact():
    from likelihood import MarginalLogL
    x = np.load(REPO / "data/radler/x_obs_ours_1d.npy")
    z = np.load(REPO / "data/radler/z_true_1d.npy").astype(np.float64)[None]
    L = MarginalLogL(x, n_sources=1, grid=48, device="cpu")
    zf = z[:, C.FREE]
    bf, _ = L.brute_force(zf, 48)
    assert abs(L(zf)[0] - bf) < 1e-6 * abs(bf)


def test_importance_sampling_matches_enumeration(two):
    L, z = two
    zf = z[:, C.free_cols(2)]
    val, rse, _ = L(zf, return_diag=True)
    bf, _ = L.brute_force(zf, 12)
    assert abs(val[0] - bf) < max(4 * rse[0], 0.05), (val[0], bf, rse[0])
