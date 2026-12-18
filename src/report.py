"""Shared diagnostics and text output: importance-weight ESS and PSIS k-hat, MCMC autocorrelation and R-hat,
weighted quantiles, summary tables, JSON writing.

Importance sampling: with log weights log w_i, ESS = (sum w)^2 / sum w^2 (self-normalised) and the PSIS Pareto
k-hat (arviz) flags heavy weight tails (k-hat > 0.7: unreliable). MCMC (Vehtari et al. 2021, arviz): ESS =
min(bulk ESS, tail ESS), both on split chains with the between-chain variance included; tau = n / ESS; rank-normalised
split R-hat.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

import coordinates as C


def log(*msg):
    print(time.strftime("[%H:%M:%S]"), *msg, flush=True)


def finite(obj):
    """Non-finite floats -> None (valid JSON), recursively; numpy scalars -> Python."""
    if isinstance(obj, dict):
        return {k: finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [finite(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(finite(obj), indent=1, default=str) + "\n")
    tmp.replace(path)


# ---------------------------------------------------------------------------------------------- importance weights
def normalized(logw) -> np.ndarray:
    lw = np.where(np.isfinite(logw), logw, -np.inf)
    if not np.isfinite(lw).any():
        return np.zeros(len(lw))
    w = np.exp(lw - lw.max())
    return w / w.sum()


def ess_of(logw) -> float:
    w = normalized(logw)
    return float(1.0 / np.sum(w ** 2)) if w.sum() > 0 else 0.0


def weight_diagnostics(logw) -> dict:
    """ess, efficiency (ESS / n), max_weight, khat (PSIS; None if arviz fails), PSIS ESS."""
    logw = np.asarray(logw, float)
    w = normalized(logw)
    ess = float(1.0 / np.sum(w ** 2)) if w.sum() > 0 else 0.0
    out = dict(ess=ess, efficiency=ess / len(logw), max_weight=float(w.max()), n=len(logw),
               n_finite=int(np.isfinite(logw).sum()), khat=None)
    try:
        from arviz.stats import psislw
        lw = np.where(np.isfinite(logw), logw, -np.inf)
        lw_psis, khat = psislw(lw.copy())
        wp = normalized(np.asarray(lw_psis))
        out.update(khat=float(np.asarray(khat).reshape(-1)[0]), ess_psis=float(1.0 / np.sum(wp ** 2)))
    except Exception as exc:                       # PSIS is a robustness check only
        out["psis_error"] = f"{type(exc).__name__}: {exc}"
    return finite(out)


def wquantile(x, w, q):
    o = np.argsort(x)
    c = np.cumsum(np.asarray(w, float)[o])
    c /= c[-1]
    return np.interp(q, c, np.asarray(x)[o])


# ---------------------------------------------------------------------------------------------- MCMC
def mcmc_diagnostics(x) -> dict:
    """x (n_iter, n_chain): Vehtari et al. (2021) diagnostics of one parameter (arviz): bulk ESS (rank-normalised),
    tail ESS (5% and 95% quantile indicators), ess = min of the two, tau = n_iter n_chain / ess (samples per
    effective sample) and the rank-normalised split R-hat. NaN for a parameter whose chains never moved."""
    import arviz as az
    x = np.asarray(x, float).T                                    # arviz: (chain, draw)
    if not np.all(np.isfinite(x)) or np.ptp(x) == 0:
        return dict(ess_bulk=float("nan"), ess_tail=float("nan"), ess=float("nan"), tau=float("nan"), rhat=float("nan"))
    bulk, tail = float(az.ess(x, method="bulk")), float(az.ess(x, method="tail"))
    ess = min(bulk, tail)
    return dict(ess_bulk=bulk, ess_tail=tail, ess=ess, tau=x.size / ess if ess > 0 else float("nan"),
                rhat=float(az.rhat(x, method="rank")))


# ---------------------------------------------------------------------------------------------- tables
def display(z) -> np.ndarray:
    """t_c columns of an (11 N)-column z from Julian years to hours."""
    z = np.array(z, dtype=np.float64, copy=True)
    z[..., [C.N_COLS * k + C.TC_COL for k in range(z.shape[-1] // C.N_COLS)]] /= C.HOUR_YR
    return z


def summary_table(sets, truth=None, n_sources=1) -> list:
    """Lines per source and free parameter: median [5%, 95%] of every set {name: (z (rows, 11 N), weights|None)}, the
    truth and its posterior quantile in the first set. t_c in hours."""
    sets = {k: (display(z), None if w is None else np.asarray(w, float)) for k, (z, w) in sets.items()}
    truth = None if truth is None else display(np.asarray(truth, float).reshape(1, -1))[0]
    names = list(sets)
    lines = []
    for k in range(n_sources):
        lines.append(f"---- source {k + 1}   " + " | ".join(f"{n}: median [5%, 95%]" for n in names)
                     + ("" if truth is None else f" | truth, q(truth) in {names[0]}"))
        for c in C.FREE:
            col = C.N_COLS * k + c
            cells = []
            for z, w in sets.values():
                ww = np.full(len(z), 1.0 / len(z)) if w is None else w
                q5, q50, q95 = (wquantile(z[:, col], ww, q) for q in (0.05, 0.5, 0.95))
                cells.append(f"{q50:.6g} [{q5:.6g}, {q95:.6g}]")
            if truth is not None:
                z0, w0 = next(iter(sets.values()))
                w0 = np.full(len(z0), 1.0 / len(z0)) if w0 is None else w0 / w0.sum()
                cells.append(f"{truth[col]:.6g}, {float(np.sum(w0[z0[:, col] < truth[col]])):.3f}")
            name = C.LABELS[c] if c != C.TC_COL else "t_c [h]"
            lines.append(f"{name:<10} " + " | ".join(cells))
        lines.append("")
    return lines
