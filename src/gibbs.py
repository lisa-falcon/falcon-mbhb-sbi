"""Stage 3 of the multi-source pipeline: the joint posterior of all N sources by Gibbs block sampling.

    python src/gibbs.py --run-dir RUNDIR [--smoke] [--reuse-flows DIR]

Target: the joint posterior of the 9 N free parameters (phi0, psi of every source as auxiliary variables, uniform),
prior N(u; 0, I) in the latent of N independent single-source priors (priors.block_product_prior) restricted to
t_c1 <= ... <= t_cN, which is the run's ordered-simplex prior up to a constant.

1. Block flows, one per source k (the falcon checkpoint is reused, nothing of falcon is retrained):
   * proposal: qcflat draws of the run's node flows (flows.qcflat_proposal), mapped into the Gibbs latent;
     source k's block u_k = u[:, 9k:9k+9];
   * ONE-source simulations d = s(theta_k) + noise (simulator.simulate_dataset, noise seed 1000 + seed + 100 k),
     64-component SVD summary;
   * a fresh 512x6 flow q_k(u_k | d): the single-source posterior given one signal + noise, amortised over d.
2. Gibbs chains (--chains in parallel, started from falcon's posterior draws). Per sweep, for k = 1..N:
   * residual r_k = x - sum_{j != k} h_j (h_j: the whitened signal of source j at its current parameters and angles);
     given the other sources, p(theta_k, alpha_k | rest) is the single-source posterior of the data r_k;
   * i-SIR update of u_k: K - 1 draws of q_k(. | r_k) plus the current u_k, weights L(r_k | theta_k) N(u_k) /
     q_k(u_k | r_k) (phi0/psi of source k marginalised on the grid; log q of all K by reverse RK4; zero outside the
     prior box or the t_c order), one of the K chosen by weight. This kernel leaves the conditional invariant for any
     proposal; the flow only sets the efficiency. During the first --refresh sweeps (burn-in) the current state is
     dropped from the candidates, which pulls chains started in the tails of q into the bulk;
   * likelihood floor: a candidate whose log L is more than --ll-gap below the best of its K gets weight 0. Without
     it a state far outside the flow's support (log q of order -1e5, from the reverse ODE) carries a weight L/q so
     large that the chain never leaves it although its log L is 1e5 below the posterior (3src run: 6 of 512 chains);
   * phi0_k, psi_k drawn exactly from their grid conditional; h_k updated.
   Trapped chains (joint log L = -sc |x - sum h|^2 / 2 more than max(--ll-gap, 10 MAD) below the median chain) are
   restarted from a random healthy chain at the end of the burn-in, and dropped from the samples if they get trapped
   after it (both counted in summary.txt).
3. Outputs <run dir>/gibbs/ (or --out): block_<k>.pt, draws.npz (post-burn-in chain states as SSB z), result.json and
   summary.txt with the per-source block IS ESS, the i-SIR acceptance, the rank-normalised split R-hat and the MCMC ESS
   (Vehtari et al. 2021: min of bulk and tail ESS per parameter; joint MCMC ESS = its minimum over the parameters, the
   final efficiency figure; tau = samples / ESS). --rediagnose recomputes these from an existing draws.npz.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import coordinates as C
import flows as F
import report as R
import simulator
from likelihood import MarginalLogL, outside_box
from priors import block_product_prior
from refine import recipe as refine_recipe
from report import log
from run import DEV, Run

DEFAULTS = dict(chains=512, K=8, sweeps=120, burn=20, refresh=10, grid=5760, ode_steps=64, seed=20261209,
                ll_gap=1000.0)
BLOCK_SIMS, BLOCK_STEPS, BLOCK_MINUTES = 1_000_000, 400_000, 20


def block_recipe(smoke=False, n_sims=None, steps=None, minutes=None):
    cfg = refine_recipe(smoke)
    if not smoke:
        cfg["simulation"]["n_sims"] = BLOCK_SIMS
        cfg["training"].update(steps=BLOCK_STEPS, max_minutes=BLOCK_MINUTES)
    if n_sims:
        cfg["simulation"]["n_sims"] = int(n_sims)
    if steps:
        cfg["training"]["steps"] = int(steps)
    if minutes:
        cfg["training"]["max_minutes"] = float(minutes)
    return cfg


def _block(flow, summ, V, info):
    return dict(flow=flow.to(DEV).eval(), summ=summ.to(DEV), V=torch.as_tensor(V, device=DEV, dtype=torch.float64),
                info=info)


def block_flows(run, prior, cfg, seed, out, reuse=None):
    """The N block flows: loaded from <reuse or out>/block_<k>.pt when present, else simulated + trained."""
    n, blocks, missing = run.n_sources, {}, []
    if reuse and not Path(reuse).is_dir():
        raise SystemExit(f"--reuse-flows {reuse}: no such folder")
    for k in range(n):
        for d in ([Path(reuse)] if reuse else []) + [out]:
            f = d / f"block_{k + 1}.pt"
            if f.is_file():
                flow, summ, ck = F.load_flow(f)
                blocks[k] = _block(flow, summ, ck["V"], dict(reused=str(f)))
                log(f"block flow {k + 1}/{n}: reused {f}")
                break
        else:
            missing.append(k)
    pinfo = dict(reused=not missing)
    if missing:
        S, T = cfg["simulation"], cfg["training"]
        t0 = time.time()
        uc, pinfo = F.qcflat_proposal(run.flows(), S["n_sims"], seed + 31)
        u = prior.inverse(run.prior.forward(torch.as_tensor(uc), mode="standard_normal"),
                          mode="standard_normal").double().numpy()                   # chain latent -> Gibbs latent
        del uc
        if DEV == "cuda":
            torch.cuda.empty_cache()
        log(f"qcflat proposal: {len(u)} draws ({time.time() - t0:.0f} s)")
        theta = prior.forward(torch.as_tensor(u), mode="standard_normal").numpy()   # (m, 11 N), training frame
        for k in missing:
            tk = time.time()
            cx, _, lam, noise_std, V, sim_s = simulator.simulate_dataset(
                theta[:, 11 * k:11 * k + 11], run.frame, run.x_obs, seed=seed + 100 * k,
                n_components=S["n_components"], n_basis=S["svd_basis_sims"], batch=S["batch"],
                signal_padding=run.signal_padding, log=log)
            summ = F.Summary(lam, noise_std)
            flow, tinfo = F.train_flow(torch.as_tensor(u[:, 9 * k:9 * k + 9], dtype=torch.float64),
                                       torch.as_tensor(cx), summ, cfg["network"], T, seed + 100 * k)
            del cx
            F.save_flow(out / f"block_{k + 1}.pt", flow, summ, lam, noise_std, V, cfg, source=k + 1)
            blocks[k] = _block(flow, summ, V, dict(sim_seconds=sim_s, seconds=time.time() - tk,
                                                   train={a: b for a, b in tinfo.items() if a != "history"}))
            log(f"block flow {k + 1}/{n}: {len(u)} one-source sims in {sim_s:.0f} s, {tinfo['steps']} steps, "
                f"final val {tinfo['final_val']}")
        del theta, u
    return [blocks[k] for k in range(n)], pinfo


def cond(block, R_):
    """Residuals (m, D) -> the block flow's conditioning (m, dim)."""
    with torch.no_grad():
        return block["summ"]((R_ @ block["V"].T).float())


def trapped(ll, gap):
    """Chains whose joint log L lies more than max(gap, 10 MAD) below the median chain."""
    med = np.median(ll)
    return ll < med - max(gap, 10 * 1.4826 * np.median(np.abs(ll - med)))


def gibbs(run_dir, out=None, *, chains, K, sweeps, burn, refresh, grid, ode_steps, seed, smoke=False, n_sims=None,
          train_steps=None, train_minutes=None, reuse_flows=None, ll_gap=DEFAULTS["ll_gap"]):
    t_all = time.time()
    run = Run(run_dir)
    n = run.n_sources
    if n < 2:
        raise SystemExit(f"{run.dir}: one source; use refine.py")
    if not 0 <= burn < sweeps or chains < 1 or K < 2:
        raise SystemExit(f"need 0 <= burn ({burn}) < sweeps ({sweeps}), chains >= 1 ({chains}) and K >= 2 ({K})")
    out = Path(out or run.dir / ("gibbs_smoke" if smoke else "gibbs")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    prior = block_product_prior(run.graph[run.nodes[0]]["simulator"], n)
    cfg = block_recipe(smoke, n_sims, train_steps, train_minutes)
    log(f"gibbs: {run.dir.name} ({n} sources, {run.frame}); block flows {cfg['simulation']['n_sims']} sims, "
        f"{cfg['training']['steps']} steps / {cfg['training']['max_minutes']} min; chains {chains}, K {K}, "
        f"sweeps {sweeps} (burn-in {burn}){' [SMOKE]' if smoke else ''}")
    blocks, pinfo = block_flows(run, prior, cfg, seed, out, reuse_flows)
    BL = MarginalLogL(run.x_obs, 1, grid=grid, k_outer=1, seed=seed, device=DEV, signal_padding=run.signal_padding)
    xo = torch.as_tensor(BL.x, device=DEV)
    fc, fc1, bounds = C.free_cols(n), C.FREE, run.bounds
    tcs = [11 * k + C.TC_COL for k in range(n)]

    def theta_of(U):
        """latent (m, 9 N) -> SSB z (m, 11 N) and the mask of rows outside the box or the t_c order."""
        th = prior.forward(torch.as_tensor(U), mode="standard_normal").numpy()
        zs = C.to_ssb(th, run.frame)
        return zs, outside_box(zs[:, fc], bounds) | (np.diff(th[:, tcs], axis=1) < 0).any(1)

    # ---- initial states: falcon's posterior draws (burn-in removes the start), only those inside the SSB box and
    # the t_c order; a chain started outside has every i-SIR weight -inf
    rng = np.random.default_rng(seed)
    th0 = run.falcon_draws(ssb=False)
    U0 = prior.inverse(torch.as_tensor(th0), mode="standard_normal").double().numpy()
    _, out0 = theta_of(U0)
    good = np.flatnonzero(~out0 & np.isfinite(U0).all(1))
    if len(good) == 0:
        raise SystemExit(f"{run.dir}: none of falcon's {len(th0)} posterior draws lies inside the SSB box and the "
                         "t_c order; no valid initial state for the Gibbs chains")
    if len(good) < len(th0):
        log(f"initial states: {len(th0) - len(good)} of {len(th0)} falcon draws outside the box or the t_c order "
            "left out")
    U = U0[good[rng.choice(len(good), chains, replace=len(good) < chains)]]
    Z, _ = theta_of(U)
    Hs = [torch.zeros(chains, len(xo), device=DEV, dtype=torch.float64) for _ in range(n)]
    for k in range(n):                                    # angles source by source, given the sources before
        R_ = xo[None] - sum(Hs[j] for j in range(k))
        W = BL.basis(Z[:, 11 * k:11 * k + 11][:, fc1])
        Hs[k] = BL.signal(W, BL.sample_angles(W, R_))
    log(f"{chains} chains initialised from falcon's posterior draws ({len(th0)})")

    hist_z, acc, t_sw = [], np.zeros((n, sweeps)), time.time()
    stuck = np.zeros((n, sweeps), int)           # updates where no candidate (current state included) had a finite weight
    floored = np.zeros((n, sweeps), int)         # current states removed by the likelihood floor
    ll_hist, n_reset = [], 0                     # joint log L of every chain per sweep; chains restarted after burn-in
    for it in range(sweeps):
        for k in range(n):
            b = blocks[k]
            R_ = xo[None] - sum(Hs[j] for j in range(n) if j != k)                       # (chains, D)
            S = cond(b, R_)
            with torch.no_grad():
                Unew, _ = F.sample_logq(b["flow"], S.repeat_interleave(K - 1, 0), ode_steps,
                                        seed + 7919 * (it * n + k + 1), chunk=2048)
            Ucand = torch.cat([torch.as_tensor(U[:, 9 * k:9 * k + 9], device=DEV, dtype=Unew.dtype)[:, None],
                               Unew.reshape(chains, K - 1, 9)], 1)                       # (chains, K, 9): 0 = current
            lq = F.logq_reverse(b["flow"], Ucand.reshape(-1, 9), S.repeat_interleave(K, 0), ode_steps,
                                chunk=2048).reshape(chains, K)
            Ufull = np.repeat(U, K, 0)
            Ufull[:, 9 * k:9 * k + 9] = Ucand.reshape(-1, 9).double().cpu().numpy()
            Zc, outb = theta_of(Ufull)
            zk = Zc[:, 11 * k:11 * k + 11][:, fc1]
            ll = torch.empty(chains * K, device=DEV, dtype=torch.float64)
            Wsel = torch.empty(chains, 4, len(xo), device=DEV, dtype=torch.float64)
            sel = np.zeros(chains, int)
            lp = -0.5 * (Ucand.reshape(-1, 9).double() ** 2).sum(1)
            for c0 in range(0, chains, 32):
                rows = slice(c0 * K, min(chains, c0 + 32) * K)
                W = BL.basis(zk[rows])
                ll[rows] = BL.logl_rows(W, R_[c0:c0 + 32].repeat_interleave(K, 0))
                lwc = (ll[rows] + lp[rows] - lq.reshape(-1)[rows]).reshape(-1, K)
                lwc = torch.where(torch.as_tensor(outb[rows], device=DEV).reshape(-1, K), -torch.inf, lwc)
                lwc = torch.nan_to_num(lwc, nan=-torch.inf, posinf=-torch.inf)   # a NaN / +inf weight: candidate out
                llc = torch.nan_to_num(ll[rows].reshape(-1, K), nan=-torch.inf)  # likelihood floor (docstring)
                best = torch.where(torch.isfinite(lwc), llc, -torch.inf).max(1, keepdim=True).values
                low = (llc < best - ll_gap) & torch.isfinite(lwc)
                floored[k, it] += int(low[:, 0].sum())
                lwc = torch.where(low, -torch.inf, lwc)
                if it < refresh:            # burn-in refresh: SIR among the fresh draws (unless all are outside)
                    fresh = torch.isfinite(lwc[:, 1:]).any(1)
                    lwc[:, 0] = torch.where(fresh, torch.full_like(lwc[:, 0], -torch.inf), lwc[:, 0])
                dead = ~torch.isfinite(lwc).any(1)                  # no finite weight at all: keep the current state
                if dead.any():
                    lwc[dead, 0] = 0.0
                    stuck[k, it] += int(dead.sum())
                pick = torch.multinomial(torch.softmax(lwc, 1), 1, generator=BL.gen)[:, 0]
                sel[c0:c0 + len(pick)] = pick.cpu().numpy()
                Wsel[c0:c0 + len(pick)] = W.reshape(-1, K, 4, len(xo))[torch.arange(len(pick), device=DEV), pick]
            chosen = np.arange(chains) * K + sel
            U, Z = Ufull[chosen], Zc[chosen]
            Hs[k] = BL.signal(Wsel, BL.sample_angles(Wsel, R_))
            acc[k, it] = float(np.mean(sel != 0))
        r = xo[None] - sum(Hs)
        llj = (-0.5 * BL.scale * (r * r).sum(1)).cpu().numpy()
        del r
        if it + 1 == burn:                       # end of burn-in: restart trapped chains from healthy ones
            bad = trapped(llj, ll_gap)
            if bad.any() and (~bad).any():
                idx = np.flatnonzero(bad)
                don = rng.choice(np.flatnonzero(~bad), len(idx))
                log(f"end of burn-in: {len(idx)} trapped chain(s) (joint log L median {np.median(llj):.1f}, "
                    f"trapped max {llj[idx].max():.1f}) restarted from healthy chains")
                U[idx], Z[idx], llj[idx] = U[don], Z[don], llj[don]
                ti, td = torch.as_tensor(idx, device=DEV), torch.as_tensor(don, device=DEV)
                for j in range(n):
                    Hs[j][ti] = Hs[j][td]
                n_reset = len(idx)
        ll_hist.append(llj)
        hist_z.append(Z[:, fc].copy())
        log(f"sweep {it + 1}/{sweeps}: acceptance " + " ".join(f"{a:.2f}" for a in acc[:, it])
            + f" ({(time.time() - t_sw) / (it + 1):.0f} s/sweep)"
            + (f"; {stuck[:, it].sum()} updates without a finite weight kept the current state"
               if stuck[:, it].any() else "")
            + (f"; likelihood floor moved {floored[:, it].sum()} chain state(s)" if floored[:, it].any() else ""))
    zchain = np.stack(hist_z)                                                           # (sweeps, chains, 9 N)

    # ---- block IS ESS of every flow at a few final states (the per-block NIS efficiency)
    n_is, n_states = (2000, 4) if not smoke else (200, 2)
    states = np.flatnonzero(~trapped(ll_hist[-1], ll_gap))[:n_states]      # healthy final states only
    block_ess = []
    for k in range(n):
        b, vals = blocks[k], []
        for c in map(int, states):
            R_ = (xo - sum(Hs[j][c] for j in range(n) if j != k))[None]
            with torch.no_grad():
                Ub, lqb = F.sample_logq(b["flow"], cond(b, R_).expand(n_is, -1), ode_steps, seed + 31 * (k + 1) + c,
                                        chunk=2048)
            Ufull = np.repeat(U[c:c + 1], n_is, 0)
            Ufull[:, 9 * k:9 * k + 9] = Ub.double().cpu().numpy()
            Zc, outb = theta_of(Ufull)
            zk = Zc[:, 11 * k:11 * k + 11][:, fc1]
            ll = torch.cat([BL.logl_rows(BL.basis(zk[i:i + 256]), R_.expand(len(zk[i:i + 256]), -1))
                            for i in range(0, n_is, 256)])
            lwb = np.where(outb, -np.inf, (ll - lqb - 0.5 * (Ub.double() ** 2).sum(1)).cpu().numpy())
            vals.append(dict(ess_pct=100 * R.ess_of(lwb) / n_is, khat=R.weight_diagnostics(lwb).get("khat")))
        block_ess.append(dict(source=k + 1, ess_pct_median=float(np.median([v["ess_pct"] for v in vals])), runs=vals))
        log(f"block IS ESS source {k + 1}: " + ", ".join(f"{v['ess_pct']:.1f}%" for v in vals))

    # ---- chain diagnostics after burn-in, without the chains trapped after it
    llh = np.stack(ll_hist)                                                             # (sweeps, chains)
    keep = ~np.any([trapped(l, ll_gap) for l in llh[burn:]], axis=0)
    if not keep.any():
        keep[:] = True
    if (~keep).any():
        log(f"{int((~keep).sum())} chain(s) trapped after the burn-in left out of the samples and diagnostics")
    post = zchain[burn:][:, keep]
    names = [f"{a}_{k + 1}" for k in range(n) for a in C.NAMES9]
    diag = chain_diagnostics(post, names)
    res = dict(run_dir=str(run.dir), n_sources=n, frame=run.frame, chains=chains, K=K, sweeps=sweeps, burn_in=burn,
               refresh=refresh, angle_grid=grid, ode_steps=ode_steps, seed=seed, smoke=smoke, recipe=cfg,
               proposal=pinfo, block_flows=[b["info"] for b in blocks],
               acceptance={f"source{k + 1}": float(acc[k, burn:].mean() if sweeps > burn else acc[k].mean())
                           for k in range(n)},
               block_is_ess=block_ess, **diag,
               stuck_updates={f"source{k + 1}": int(stuck[k].sum()) for k in range(n)}, ll_gap=ll_gap,
               floored_states={f"source{k + 1}": int(floored[k].sum()) for k in range(n)},
               chains_restarted_at_burn_in=int(n_reset), chains_dropped_after_burn_in=int((~keep).sum()),
               seconds=time.time() - t_all)
    zf = post.reshape(-1, post.shape[2])
    zfull = np.zeros((len(zf), 11 * n))
    zfull[:, fc] = zf
    np.savez_compressed(out / "draws.npz", samples=zf, z_ssb=zfull, parameter_names=np.array(names), chain=zchain,
                        acceptance=acc, burn_in=burn, joint_logl=llh, kept_chains=keep)
    R.write_json(out / "result.json", res)
    write_summary(out, res, run.dir.name)
    return out


def chain_diagnostics(post, names) -> dict:
    """post (n_iter, n_chain, n_par) post-burn-in chain states: per-parameter Vehtari ESS (bulk, tail, min), tau =
    samples / ESS and rank-normalised split R-hat, and the joint MCMC ESS = the minimum ESS over the parameters."""
    d = [R.mcmc_diagnostics(post[:, :, p]) for p in range(post.shape[2])]
    col = {key: np.array([x[key] for x in d]) for key in d[0]}
    n_tot = post.shape[0] * post.shape[1]
    ok = np.isfinite(col["ess"])            # NaN for a parameter whose chains never moved after burn-in
    joint_ess = float(col["ess"][ok].min()) if ok.any() else float("nan")
    fin = np.isfinite(col["rhat"])
    return dict(ess_method="vehtari2021: min(bulk, tail) per parameter; tau = samples / ESS",
                ess_bulk=dict(zip(names, col["ess_bulk"].tolist())), ess_tail=dict(zip(names, col["ess_tail"].tolist())),
                tau=dict(zip(names, col["tau"].tolist())), rhat=dict(zip(names, col["rhat"].tolist())),
                max_tau=float(np.nanmax(col["tau"])) if ok.any() else float("nan"),
                worst_parameter=names[int(np.nanargmin(col["ess"]))] if ok.any() else None,
                max_rhat=float(col["rhat"][fin].max()) if fin.any() else None,
                n_post_samples=int(n_tot), joint_mcmc_ess=joint_ess, joint_mcmc_ess_pct=100 * joint_ess / n_tot)


def write_summary(out, res, name) -> None:
    """summary.txt from a result.json dict."""
    n_tot, joint = res["n_post_samples"], res["joint_mcmc_ess"]
    lines = [f"Gibbs block sampling (one flow per source): {name}",
             f"{res['n_sources']} sources, {res['chains']} chains x {res['sweeps']} sweeps (burn-in {res['burn_in']}), "
             f"K = {res['K']} candidates per i-SIR update",
             "block IS ESS (median over states): " + ", ".join(
                 f"source {b['source']} {b['ess_pct_median']:.1f}%" for b in res["block_is_ess"]),
             "i-SIR acceptance: " + ", ".join(f"{k} {v:.2f}" for k, v in res["acceptance"].items()),
             (f"MCMC ESS (Vehtari, min of bulk and tail): worst {res['worst_parameter']}, "
              f"tau = samples / ESS max {res['max_tau']:.1f}; " if res.get("worst_parameter") else
              "MCMC ESS undefined for all parameters (the chains did not move); ")
             + (f"rank R-hat max {res['max_rhat']:.3f}" if res["max_rhat"] is not None else "R-hat undefined"),
             f"trapped chains: {res['chains_restarted_at_burn_in']} restarted at the end of the burn-in, "
             f"{res['chains_dropped_after_burn_in']} dropped after it; likelihood floor (gap {res['ll_gap']:g}) moved "
             f"{sum(res['floored_states'].values())} chain state(s)",
             f"joint MCMC ESS: {joint:.0f} of {n_tot} post-burn-in samples ({res['joint_mcmc_ess_pct']:.1f}%)",
             f"total {res['seconds'] / 60:.1f} min"]
    (Path(out) / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def rediagnose(gdir) -> None:
    """Recompute the MCMC diagnostics of an existing Gibbs output (draws.npz) into its result.json and summary.txt."""
    gdir = Path(gdir)
    D = np.load(gdir / "draws.npz")
    keep = D["kept_chains"].astype(bool) if "kept_chains" in D.files else slice(None)
    post = D["chain"][int(D["burn_in"]):][:, keep]
    res = json.loads((gdir / "result.json").read_text())
    for key in ("autocorr", "max_tau", "tau", "rhat"):
        res.pop(key, None)
    res.update(chain_diagnostics(post, [str(s) for s in D["parameter_names"]]))
    R.write_json(gdir / "result.json", res)
    write_summary(gdir, res, Path(res["run_dir"]).name)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--rediagnose", default=None, metavar="GIBBS_DIR",
                    help="only recompute the MCMC diagnostics of an existing <run dir>/gibbs (draws.npz, result.json)")
    ap.add_argument("--out", default=None, help="default <run dir>/gibbs (smoke: gibbs_smoke)")
    for key, val in DEFAULTS.items():
        ap.add_argument("--" + key.replace("_", "-"), type=type(val), default=val)
    ap.add_argument("--smoke", action="store_true", help="plumbing test: small flows, 32 chains, K 4, 4 sweeps")
    ap.add_argument("--n-sims", type=int, default=None, help=f"block-flow simulations per source ({BLOCK_SIMS})")
    ap.add_argument("--train-steps", type=int, default=None, help=f"block-flow training steps ({BLOCK_STEPS})")
    ap.add_argument("--train-minutes", type=float, default=None, help=f"block-flow time cap ({BLOCK_MINUTES})")
    ap.add_argument("--reuse-flows", default=None, help="folder with block_<k>.pt of an earlier run")
    a = ap.parse_args(argv)
    if a.rediagnose:
        return rediagnose(a.rediagnose)
    if not a.run_dir:
        ap.error("--run-dir is required")
    if a.smoke:
        a.chains, a.K, a.sweeps, a.burn = min(a.chains, 32), min(a.K, 4), min(a.sweeps, 4), 1
    gibbs(a.run_dir, a.out, chains=a.chains, K=a.K, sweeps=a.sweeps, burn=a.burn, refresh=min(a.refresh, a.burn),
          grid=a.grid, ode_steps=a.ode_steps, seed=a.seed, smoke=a.smoke, n_sims=a.n_sims, train_steps=a.train_steps,
          train_minutes=a.train_minutes, reuse_flows=a.reuse_flows, ll_gap=a.ll_gap)


if __name__ == "__main__":
    main()
