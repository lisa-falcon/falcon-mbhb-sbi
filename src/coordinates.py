"""Parameter conventions: falcon's 11-column source vector z, the frames it can be read in, and multi-source layouts.

One source is the 11-column vector (falcon z order; the order of the config priors)

    0 log10_Mc   1 eta   2 log10_DL   3 cos_iota   4 phi0   5 t_c [Julian yr from TC_ABS]
    6 lambda     7 sin_beta   8 psi   9 a1   10 a2

phi0 (4) and psi (8) are marginalised everywhere (falcon draws them from their prior, the likelihoods integrate them
on a grid), so a posterior lives on the 9 FREE columns. N sources are N such blocks side by side (11 N columns).

Frames. Columns 5-8 (t_c, lambda, sin_beta, psi) are SSB coordinates or LISA-frame (L-frame) coordinates. The flows
are trained in the L-frame by default (the sky reflections of LISA share one t_L there); truths, reports and the
likelihood use the SSB frame. ``lframe_to_ssb_z`` / ``ssb_to_lframe_z`` convert (lisabeta's formulas, ported; constellation phase 0).

Multi-source runs train one estimator node per source ("distributed"). The sources are labelled by t_c order, in
one of two parameterisations of column 5 (graph.s.simulator.tc_param):
    absolute (default of the configs): node k column 5 = t_ck itself, every node prior uniform on [lo, hi]; the order
        t_c1 <= ... <= t_cN is imposed by falcon's latent constraint (priors.OrderedTc: draws out of order are dropped
        before simulation), so no node's variables depend on another node's.
    chain (runs before 2026-12-17): node 1 column 5 = t_c1; node k > 1 column 5 = v_k in [0, 1],
        t_ck = t_c(k-1) + v_k (hi - t_c(k-1)). The nodes' variables are coupled: v_k's posterior is that of t_ck
        smeared by t_c(k-1)'s, and independent per-node draws rebuild t_ck too broad.
``blocks_to_joint`` / ``joint_to_blocks`` convert between the per-node blocks and the joint (rows, 11 N) z
(``chain_to_joint`` / ``joint_to_chain`` for the chain parameterisation).

The bridge to mbhb_ns (the physics package of blackjax-mbhb), ``z_to_theta11`` / ``theta11_to_z``, is the only place
where its conventions appear: (psi, iota) -> (-psi, pi - iota), phi_c shifted by PHASE_ANCHOR, t_c anchored at TC_ABS.
"""
from __future__ import annotations

import numpy as np

LABELS = ["log10_Mc", "eta", "log10_DL", "cos_iota", "phi0", "t_c_yrs", "lambda", "sin_beta", "psi", "a1", "a2"]
FREE = [0, 1, 2, 3, 5, 6, 7, 9, 10]                  # the 9 free columns of one source
NAMES9 = [LABELS[c] for c in FREE]
TEX = {0: r"$\log_{10}\mathcal{M}_c$", 1: r"$\eta$", 2: r"$\log_{10}D_L$", 3: r"$\cos\iota$", 4: r"$\phi_0$",
       5: r"$t_c$", 6: r"$\lambda$", 7: r"$\sin\beta$", 8: r"$\psi$", 9: r"$a_1$", 10: r"$a_2$"}
N_COLS = 11
TC_COL = 5

TC_ABS = 24960000.0                                  # [s] the Radler merger time; t_c = 0 is this instant
SECONDS_PER_YEAR = 365.25 * 24.0 * 3600.0
HOUR_YR = 1.0 / (365.25 * 24.0)                      # one hour in Julian years (the unit of column 5)
PHASE_ANCHOR = 0.758773                              # falcon phi0 = mbhb_ns phi_c - PHASE_ANCHOR
CONSTELLATION_PHASE = 0.0                            # L-frame convention
TC_RANGE = (-6.0 * HOUR_YR, 6.0 * HOUR_YR)           # the t_c prior of every config: +/- 6 h
FRAMES = ("lframe", "ssb")
TC_PARAMS = ("absolute", "chain")


# ---------------------------------------------------------------------------------------------- column helpers
def free_cols(n_sources: int = 1) -> list:
    """The 9 N free columns (no phi0, psi) of an (11 N)-column z."""
    return [N_COLS * k + c for k in range(n_sources) for c in FREE]


def split_sources(z) -> list:
    """(rows, 11 N) -> N float64 blocks (rows, 11)."""
    z = np.atleast_2d(np.asarray(z, dtype=np.float64))
    if z.shape[1] % N_COLS:
        raise ValueError(f"z must have a multiple of {N_COLS} columns, got {z.shape}")
    return [z[:, N_COLS * k:N_COLS * (k + 1)].copy() for k in range(z.shape[1] // N_COLS)]


def full_rows(z9) -> np.ndarray:
    """(rows, 9) free columns -> (rows, 11) with mid-prior placeholders for phi0 (pi) and psi (pi / 2)."""
    z9 = np.atleast_2d(np.asarray(z9, dtype=np.float64))
    if z9.shape[1] == N_COLS:
        return z9
    z = np.zeros((len(z9), N_COLS))
    z[:, FREE] = z9
    z[:, 4], z[:, 8] = np.pi, np.pi / 2
    return z


# ---------------------------------------------------------------------------------------------- frames
# LISA-frame <-> SSB conversion, ported line by line from lisabeta (S. Marsat, lisabeta/lisa/lisatools.py:
# tSSBfromLframe, tLfromSSBframe, ConvertLframeParamsToSSBframe, ConvertSSBframeParamsToLframe; rigid constellation,
# not frozen) with lisabeta's constants, so the results are bit-identical (tests/test_coordinates.py compares them
# when lisabeta is installed). The L-frame time is the retarded time at the constellation centre; the L-frame sky
# angles are measured relative to the constellation plane (inclined by zeta = pi/3), which rotates with alpha.
_AU_SI = 149597870700.0                                # lisabeta.pyconstants.AU_SI [m]
_C_SI = 299792458.0                                    # C_SI [m/s]
_OMEGA = 1.9909865927683785e-07                        # EarthOrbitOmega_SI [rad/s]
_ROC = _AU_SI / _C_SI
_COSZ, _SINZ = np.cos(np.pi / 3.0), np.sin(np.pi / 3.0)


def _modpi(x):
    return np.remainder(x, np.pi)


def _t_ssb_from_l(t_l, lam_s, beta_s, phase0):
    phase = _OMEGA * t_l + phase0 - lam_s
    correction = -1.0 / 2 * _OMEGA * pow(_ROC * np.cos(beta_s), 2) * np.sin(2.0 * phase)
    return t_l + _ROC * np.cos(beta_s) * np.cos(phase) + correction


def _t_l_from_ssb(t_s, lam_s, beta_s, phase0):
    phase = _OMEGA * t_s + phase0 - lam_s
    return t_s - _ROC * np.cos(beta_s) * np.cos(phase)


def lframe_params_to_ssb(t_l, lam_l, beta_l, psi_l, phase0=0.0):
    """(t, lambda, beta, psi) L-frame -> SSB (lisabeta ConvertLframeParamsToSSBframe; three fixed-point steps for
    the constellation phase at the SSB time)."""
    cl, sl, cb, sb = np.cos(lam_l), np.sin(lam_l), np.cos(beta_l), np.sin(beta_l)
    coszeta, sinzeta = _COSZ, _SINZ
    t_s = t_l
    for _ in range(3):
        alpha = _OMEGA * t_s + phase0
        ca, sa = np.cos(alpha), np.sin(alpha)
        lam_s = np.arctan2(ca*ca*cb*sl - sa*sb*sinzeta + cb*coszeta*sa*sa*sl - ca*cb*cl*sa + ca*cb*coszeta*cl*sa,
                           cb*cl*sa*sa - ca*sb*sinzeta + ca*ca*cb*coszeta*cl - ca*cb*sa*sl + ca*cb*coszeta*sa*sl)
        beta_s = np.arcsin(coszeta*sb + ca*cb*cl*sinzeta + cb*sa*sinzeta*sl)
        t_s = _t_ssb_from_l(t_l, lam_s, beta_s, phase0)
    psi_s = _modpi(psi_l + np.arctan2(ca*sinzeta*sl - cl*sa*sinzeta,
                                      cb*coszeta - ca*cl*sb*sinzeta - sa*sb*sinzeta*sl))
    return t_s, lam_s, beta_s, psi_s


def ssb_params_to_lframe(t_s, lam_s, beta_s, psi_s, phase0=0.0):
    """(t, lambda, beta, psi) SSB -> L-frame (lisabeta ConvertSSBframeParamsToLframe)."""
    cl, sl, cb, sb = np.cos(lam_s), np.sin(lam_s), np.cos(beta_s), np.sin(beta_s)
    coszeta, sinzeta = _COSZ, _SINZ
    alpha = _OMEGA * t_s + phase0
    ca, sa = np.cos(alpha), np.sin(alpha)
    t_l = _t_l_from_ssb(t_s, lam_s, beta_s, phase0)
    lam_l = np.arctan2(ca*ca*cb*sl + sa*sb*sinzeta + cb*coszeta*sa*sa*sl - ca*cb*cl*sa + ca*cb*coszeta*cl*sa,
                       ca*sb*sinzeta + cb*cl*sa*sa + ca*ca*cb*coszeta*cl - ca*cb*sa*sl + ca*cb*coszeta*sa*sl)
    beta_l = np.arcsin(coszeta*sb - ca*cb*cl*sinzeta - cb*sa*sinzeta*sl)
    psi_l = _modpi(psi_s + np.arctan2(cl*sa*sinzeta - ca*sinzeta*sl,
                                      cb*coszeta + ca*cl*sb*sinzeta + sa*sb*sinzeta*sl))
    return t_l, lam_l, beta_l, psi_l


def lframe_to_ssb_z(z) -> np.ndarray:
    """L-frame z (rows, 11) -> SSB z (rows, 11); only columns 5-8 change."""
    z = np.array(np.atleast_2d(np.asarray(z, dtype=np.float64)), copy=True)
    t_l = TC_ABS + z[:, 5] * SECONDS_PER_YEAR
    beta_l = np.arcsin(np.clip(z[:, 7], -1.0, 1.0))
    t_s, lam_s, beta_s, psi_s = lframe_params_to_ssb(t_l, z[:, 6], beta_l, -z[:, 8], CONSTELLATION_PHASE)
    z[:, 5] = (np.asarray(t_s) - TC_ABS) / SECONDS_PER_YEAR
    z[:, 6] = np.mod(lam_s, 2 * np.pi)
    z[:, 7] = np.sin(beta_s)
    z[:, 8] = np.mod(-np.asarray(psi_s), np.pi)
    return z


def ssb_to_lframe_z(z) -> np.ndarray:
    """SSB z (rows, 11) -> L-frame z (rows, 11)."""
    z = np.array(np.atleast_2d(np.asarray(z, dtype=np.float64)), copy=True)
    t_s = TC_ABS + z[:, 5] * SECONDS_PER_YEAR
    beta_s = np.arcsin(np.clip(z[:, 7], -1.0, 1.0))
    t_l, lam_l, beta_l, psi_l = ssb_params_to_lframe(t_s, z[:, 6], beta_s, -z[:, 8], CONSTELLATION_PHASE)
    z[:, 5] = (np.asarray(t_l) - TC_ABS) / SECONDS_PER_YEAR
    z[:, 6] = np.mod(lam_l, 2 * np.pi)
    z[:, 7] = np.sin(beta_l)
    z[:, 8] = np.mod(-np.asarray(psi_l), np.pi)
    return z


def to_ssb(z, frame: str) -> np.ndarray:
    """(rows, 11 N) z in ``frame`` -> SSB, source by source."""
    if frame == "ssb":
        return np.atleast_2d(np.asarray(z, dtype=np.float64)).copy()
    if frame != "lframe":
        raise ValueError(f"frame must be one of {FRAMES}, got {frame!r}")
    return np.concatenate([lframe_to_ssb_z(b) for b in split_sources(z)], axis=1)


def to_frame(z_ssb, frame: str) -> np.ndarray:
    """(rows, 11 N) SSB z -> ``frame``, source by source."""
    if frame == "ssb":
        return np.atleast_2d(np.asarray(z_ssb, dtype=np.float64)).copy()
    return np.concatenate([ssb_to_lframe_z(b) for b in split_sources(z_ssb)], axis=1)


# ---------------------------------------------------------------------------------------------- distributed nodes
def chain_to_joint(blocks, tc_range=TC_RANGE) -> np.ndarray:
    """Per-node blocks [z1 (t_c1), z2 (v_2), ...] -> joint (rows, 11 N) z with absolute, ordered t_c (float64)."""
    lo, hi = (float(v) for v in tc_range)
    blocks = [np.array(np.atleast_2d(np.asarray(b, dtype=np.float64)), copy=True) for b in blocks]
    for b in blocks:
        if b.shape[1] != N_COLS:
            raise ValueError(f"each source block must have {N_COLS} columns, got {b.shape}")
    tc = blocks[0][:, TC_COL]
    for b in blocks[1:]:
        tc = tc + np.clip(b[:, TC_COL], 0.0, 1.0) * (hi - tc)
        b[:, TC_COL] = tc
    return np.concatenate(blocks, axis=1)


def joint_to_chain(z, tc_range=TC_RANGE) -> list:
    """Inverse of chain_to_joint: joint (rows, 11 N) z with ordered t_c -> per-node blocks."""
    lo, hi = (float(v) for v in tc_range)
    blocks = split_sources(z)
    tcs = [b[:, TC_COL].copy() for b in blocks]
    for k in range(1, len(blocks)):
        if np.any(tcs[k] < tcs[k - 1]):
            raise ValueError(f"t_c of source {k + 1} is before source {k}: not an ordered joint z")
        blocks[k][:, TC_COL] = (tcs[k] - tcs[k - 1]) / (hi - tcs[k - 1])
    return blocks


def blocks_to_joint(blocks, tc_param: str = "chain", tc_range=TC_RANGE) -> np.ndarray:
    """Per-node blocks -> joint (rows, 11 N) z with absolute t_c (float64), for either t_c parameterisation."""
    if tc_param == "chain":
        return chain_to_joint(blocks, tc_range)
    if tc_param != "absolute":
        raise ValueError(f"tc_param must be one of {TC_PARAMS}, got {tc_param!r}")
    blocks = [np.atleast_2d(np.asarray(b, dtype=np.float64)) for b in blocks]
    for b in blocks:
        if b.shape[1] != N_COLS:
            raise ValueError(f"each source block must have {N_COLS} columns, got {b.shape}")
    return np.concatenate(blocks, axis=1)


def joint_to_blocks(z, tc_param: str = "chain", tc_range=TC_RANGE) -> list:
    """Inverse of blocks_to_joint (absolute: no order check; the prior/likelihood code masks unordered rows)."""
    if tc_param == "chain":
        return joint_to_chain(z, tc_range)
    if tc_param != "absolute":
        raise ValueError(f"tc_param must be one of {TC_PARAMS}, got {tc_param!r}")
    return [b.copy() for b in split_sources(np.asarray(z, dtype=np.float64))]


def tc_ordered(z) -> np.ndarray:
    """(rows,) True where the joint z (rows, 11 N) has t_c1 <= ... <= t_cN."""
    z = np.atleast_2d(np.asarray(z))
    tc = z[:, TC_COL::N_COLS]
    return (np.diff(tc, axis=1) >= 0).all(1)


# ---------------------------------------------------------------------------------------------- mbhb_ns bridge
def import_mbhb_ns():
    """Import rippleGW, then mbhb_ns; every module reaches mbhb_ns through here (or simulator.import_stack).

    The order is part of the physics. ``import mbhb_ns`` switches JAX to 64-bit, and rippleGW builds module-level
    constants when it is imported, so a rippleGW imported FIRST keeps 32-bit constants. Every simulation of the
    project (training sets, injections, the multi-source observations) used that order; importing mbhb_ns first
    changes the waveforms at the 1e-4 level and the data would no longer be reproduced bit for bit.

    rippleGW 0.0.9 lacks the (unused) IMRPhenomXHM module that mbhb_ns imports; a stub stands in for it."""
    import sys
    import types

    if "mbhb_ns" not in sys.modules:
        import ripplegw.waveforms as w
        if not hasattr(w, "IMRPhenomXHM"):
            stub = types.ModuleType("ripplegw.waveforms.IMRPhenomXHM")
            stub.gen_IMRPhenomXHM_hphc = lambda *a, **k: (_ for _ in ()).throw(NotImplementedError("IMRPhenomXHM"))
            w.IMRPhenomXHM = stub
            sys.modules["ripplegw.waveforms.IMRPhenomXHM"] = stub
    elif "ripplegw" not in sys.modules:
        raise RuntimeError("mbhb_ns was imported before rippleGW; import it through coordinates.import_mbhb_ns()")
    import mbhb_ns
    import jax
    jax.config.update("jax_compilation_cache_dir", None)   # mbhb_ns points it at its author's cache on import
    return mbhb_ns


def _mbhb_columns() -> dict:
    import_mbhb_ns()
    from mbhb_ns.params import PARAM_NAMES_11
    return {n: i for i, n in enumerate(PARAM_NAMES_11)}


def z_to_theta11(z) -> np.ndarray:
    """falcon z (rows, 11) -> mbhb_ns parameter matrix (rows, 11), PARAM_NAMES_11 order."""
    z = np.atleast_2d(np.asarray(z, dtype=np.float64))
    col = _mbhb_columns()
    out = np.empty_like(z)
    out[:, col["log10_Mc"]] = z[:, 0]
    out[:, col["eta"]] = z[:, 1]
    out[:, col["log10_dL"]] = z[:, 2]
    out[:, col["cos_iota"]] = -z[:, 3]
    out[:, col["phic"]] = np.mod(z[:, 4] + PHASE_ANCHOR, 2 * np.pi)
    out[:, col["tc"]] = TC_ABS + z[:, 5] * SECONDS_PER_YEAR
    out[:, col["lambda"]] = z[:, 6]
    out[:, col["beta"]] = np.arcsin(np.clip(z[:, 7], -1.0, 1.0))
    out[:, col["psi"]] = -z[:, 8]
    out[:, col["chi1"]] = z[:, 9]
    out[:, col["chi2"]] = z[:, 10]
    return out


def theta11_to_z(theta11) -> np.ndarray:
    """The exact inverse of z_to_theta11."""
    t = np.atleast_2d(np.asarray(theta11, dtype=np.float64))
    col = _mbhb_columns()
    z = np.empty_like(t)
    z[:, 0] = t[:, col["log10_Mc"]]
    z[:, 1] = t[:, col["eta"]]
    z[:, 2] = t[:, col["log10_dL"]]
    z[:, 3] = -t[:, col["cos_iota"]]
    z[:, 4] = np.mod(t[:, col["phic"]] - PHASE_ANCHOR, 2 * np.pi)
    z[:, 5] = (t[:, col["tc"]] - TC_ABS) / SECONDS_PER_YEAR
    z[:, 6] = t[:, col["lambda"]]
    z[:, 7] = np.sin(t[:, col["beta"]])
    z[:, 8] = -t[:, col["psi"]]
    z[:, 9] = t[:, col["chi1"]]
    z[:, 10] = t[:, col["chi2"]]
    return z


def ldc_params_to_z(params: dict) -> np.ndarray:
    """The 11-column SSB truth of an LDC MBHB source from its HDF5 header (H5LISA/GWSources/<source>).

    Masses, distance, spins and the sky position are read directly; cos(iota) and psi follow from the initial
    orbital angular momentum direction (LDC manual eqs. 16-17, mbhb_ns.ldc.iota_psi_from_L). In falcon's convention
    phi0 is the LDC PhaseAtCoalescence itself, psi is reduced to [0, pi) and t_c is counted from TC_ABS (the Radler
    merger, so 0 there). See docs/data.md for the derivation, parameter by parameter.
    """
    import_mbhb_ns()
    from mbhb_ns.ldc import ldc_params_to_injection

    inj = ldc_params_to_injection(params)
    col = _mbhb_columns()
    theta = np.array([[inj[name] for name in sorted(col, key=col.get)]])
    z = theta11_to_z(theta)[0]
    z[4] = np.mod(float(params["PhaseAtCoalescence"]), 2 * np.pi)
    z[8] = np.mod(z[8], np.pi)
    return z
