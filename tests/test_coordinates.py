"""coordinates.py: frames, multi-source layouts and the mbhb_ns bridge are exact inverses."""
import numpy as np
import pytest

import coordinates as C


def _z(rows, seed=0):
    rng = np.random.default_rng(seed)
    lo = np.array([5, .05, 4, -1, 0, -6 * C.HOUR_YR, 0, -1, 0, -1, -1])
    hi = np.array([7, .25, 5.5, 1, 2 * np.pi, 6 * C.HOUR_YR, 2 * np.pi, 1, np.pi, 1, 1])
    return rng.uniform(lo, hi, (rows, 11))


def test_free_columns():
    assert C.FREE == [0, 1, 2, 3, 5, 6, 7, 9, 10]
    assert C.free_cols(2)[9:] == [c + 11 for c in C.FREE]


def test_split_and_full_rows():
    z = _z(4)
    two = np.hstack([z, z[::-1]])
    a, b = C.split_sources(two)
    assert np.array_equal(a, z) and np.array_equal(b, z[::-1])
    full = C.full_rows(z[:, C.FREE])
    assert np.allclose(full[:, C.FREE], z[:, C.FREE])
    assert np.allclose(full[:, 4], np.pi) and np.allclose(full[:, 8], np.pi / 2)


def test_lframe_roundtrip():
    z = _z(50, 1)
    back = C.lframe_to_ssb_z(C.ssb_to_lframe_z(z))
    d = back - z
    d[:, [6, 8]] = (d[:, [6, 8]] + np.pi) % (2 * np.pi) - np.pi      # angles modulo their period
    d[:, 8] = (d[:, 8] + np.pi / 2) % np.pi - np.pi / 2
    assert np.abs(d).max() < 1e-8


def test_lframe_shift_is_small():
    z = _z(50, 2)
    dt_s = (C.ssb_to_lframe_z(z)[:, C.TC_COL] - z[:, C.TC_COL]) * C.SECONDS_PER_YEAR
    assert np.abs(dt_s).max() < 600                     # light travel across 1 AU


def test_chain_roundtrip():
    rng = np.random.default_rng(3)
    lo, hi = C.TC_RANGE
    for n in (2, 3):
        z = np.hstack([_z(20, 10 + k) for k in range(n)])
        tc = np.sort(rng.uniform(lo, hi, (20, n)), axis=1)
        for k in range(n):
            z[:, 11 * k + C.TC_COL] = tc[:, k]
        blocks = C.joint_to_chain(z)
        assert all(np.all((b[:, C.TC_COL] >= 0) & (b[:, C.TC_COL] <= 1)) for b in blocks[1:])
        assert np.allclose(C.chain_to_joint(blocks), z, atol=1e-15)


def test_chain_rejects_unordered():
    z = np.hstack([_z(1, 0), _z(1, 1)])
    z[0, 5], z[0, 16] = 1e-4, -1e-4
    with pytest.raises(ValueError):
        C.joint_to_chain(z)


def test_theta11_roundtrip():
    z = _z(30, 4)
    back = C.theta11_to_z(C.z_to_theta11(z))
    assert np.allclose(back, z, atol=1e-9)


def test_frame_conversion_matches_lisabeta():
    """The ported L-frame <-> SSB formulas are lisabeta's, bit for bit (skipped when lisabeta is not installed)."""
    lt = pytest.importorskip("lisabeta.lisa.lisatools")
    rng = np.random.default_rng(5)
    n = 20000
    t = C.TC_ABS + rng.uniform(-3e4, 3e4, n)
    lam, beta, psi = rng.uniform(0, 2 * np.pi, n), np.arcsin(rng.uniform(-1, 1, n)), rng.uniform(0, np.pi, n)
    for ours, theirs in ((C.lframe_params_to_ssb, lt.ConvertLframeParamsToSSBframe),
                         (C.ssb_params_to_lframe, lt.ConvertSSBframeParamsToLframe)):
        a = ours(t, lam, beta, psi, 0.0)
        b = theirs(t, lam, beta, psi, constellation_ini_phase=0.0)
        assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_absolute_blocks_roundtrip():
    rng = np.random.default_rng(3)
    for n in (2, 3):
        z = rng.normal(size=(50, 11 * n))
        blocks = C.joint_to_blocks(z, "absolute")
        assert len(blocks) == n
        assert np.array_equal(C.blocks_to_joint(blocks, "absolute"), z)
        tc = z[:, C.TC_COL::C.N_COLS]
        assert np.array_equal(C.tc_ordered(z), (np.diff(tc, axis=1) >= 0).all(1))
    with pytest.raises(ValueError):
        C.blocks_to_joint([z[:, :11]], "nope")
