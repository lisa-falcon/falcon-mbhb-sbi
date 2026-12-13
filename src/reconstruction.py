"""Posterior waveform reconstruction of a multi-source run (input of the comparison figure, plot.py).

    python src/reconstruction.py --run-dir RUNDIR [--gibbs-dir DIR] [--methods sbi,gibbs] [--n 500]

For n posterior draws per method (sbi: the first n falcon draws; gibbs: the Gibbs chain states, thinned to n) the
whitened total signal h = sum_k h_k(theta_k) is simulated with the likelihood's basis waveforms. Each source's
(phi0, psi), marginalised in the posterior, is drawn from its grid conditional given the data and the other sources'
signals: one sequential pass (source k given the sources before it), then --sweeps Gibbs sweeps over the angle pairs.
Writes <run dir>/recon.npz with the 5/50/95% pointwise quantiles of h ('<method>_h_q') and of h - h_inj
('<method>_err_q'; h_inj = the injected clean signals of the data set's components.npz).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

import coordinates as C
from likelihood import MarginalLogL
from report import log
from run import DEV, Run


def angle_gibbs(L, Ws, xo, sweeps):
    """Ws: N basis tensors (m, 4, D) -> total signal (m, D), every source's angles drawn from their grid conditional."""
    n = len(Ws)
    Hs = [torch.zeros_like(Ws[0][:, 0]) for _ in range(n)]
    for k in range(n):
        R = xo[None] - sum(Hs[j] for j in range(k)) if k else xo[None].expand_as(Hs[0])
        Hs[k] = L.signal(Ws[k], L.sample_angles(Ws[k], R))
    for _ in range(sweeps):
        for k in range(n):
            R = xo[None] - sum(Hs[j] for j in range(n) if j != k)
            Hs[k] = L.signal(Ws[k], L.sample_angles(Ws[k], R))
    return sum(Hs)


def reconstruct(run_dir, gibbs_dir=None, methods=("sbi", "gibbs"), n=500, grid=1440, sweeps=3, batch=50,
                seed=20261209, out=None):
    run = Run(run_dir)
    scen = run.scenario()
    if scen is None:
        raise SystemExit(f"{run.dir}: no components.npz next to the observation (needed for h_inj)")
    sig, noise, _ = scen
    N, T = run.n_sources, sig.shape[-1]
    L = MarginalLogL(run.x_obs, 1, grid=grid, seed=seed, device=DEV, signal_padding=run.signal_padding)
    xo = torch.as_tensor(L.x, device=DEV)
    h_inj = sig.sum(0)
    log(f"{run.dir.name}: {N} sources, |x - (sum h_inj + noise)|_max = "
        f"{float(np.max(np.abs(L.x - (h_inj + noise).reshape(-1)))):.2e}")
    draws = {}
    for m in methods:
        if m == "sbi":
            draws[m] = run.falcon_draws()[:n]
        elif m == "gibbs":
            f = Path(gibbs_dir or run.dir / "gibbs") / "draws.npz"
            if not f.is_file():
                log(f"skip gibbs: {f} missing")
                continue
            zg = np.asarray(np.load(f)["z_ssb"], float)
            draws[m] = zg[np.linspace(0, len(zg) - 1, n).round().astype(int)]
        else:
            raise SystemExit(f"unknown method {m!r} (sbi, gibbs)")
    res = dict(quantiles=np.array([5, 50, 95]), n_draws=n, angle_grid=grid, sweeps=sweeps, seed=seed,
               methods=np.array(list(draws)), noise_std=noise.std(axis=-1))
    for m, Z in draws.items():
        t0 = time.time()
        H = np.empty((len(Z), 2 * T), np.float32)
        for i0 in range(0, len(Z), batch):
            zb = Z[i0:i0 + batch]
            Ws = [L.basis(zb[:, 11 * k:11 * k + 11][:, C.FREE]) for k in range(N)]
            H[i0:i0 + len(zb)] = angle_gibbs(L, Ws, xo, sweeps).float().cpu().numpy()[:, :2 * T]
        H = H.reshape(len(H), 2, T)
        res[f"{m}_h_q"] = np.percentile(H, [5, 50, 95], axis=0).astype(np.float32)
        res[f"{m}_err_q"] = np.percentile(H - h_inj[None], [5, 50, 95], axis=0).astype(np.float32)
        log(f"{m}: {len(Z)} draws in {time.time() - t0:.0f} s; mean |h - h_inj|^2 = "
            f"{np.mean(np.sum((H - h_inj[None]) ** 2, (1, 2))):.2f}")
    dest = Path(out or run.dir / "recon.npz")
    np.savez_compressed(dest, **res)
    log(f"wrote {dest}")
    return dest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--gibbs-dir", default=None, help="default <run dir>/gibbs")
    ap.add_argument("--methods", default="sbi,gibbs")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--grid", type=int, default=1440)
    ap.add_argument("--sweeps", type=int, default=3)
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--out", default=None, help="default <run dir>/recon.npz")
    a = ap.parse_args(argv)
    reconstruct(a.run_dir, a.gibbs_dir, a.methods.split(","), a.n, a.grid, a.sweeps, a.batch, a.seed, a.out)


if __name__ == "__main__":
    main()
