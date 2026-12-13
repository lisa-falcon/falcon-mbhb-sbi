"""Stage 2 of the single-source pipeline (Radler, injections): offline refinement + neural importance sampling (NIS).

    python src/refine.py --run-dir RUNDIR [--truth z_true.npy] [--smoke --out DIR]

1. proposal: 2M draws of the falcon run's conditional flow at the observation, widened and flattened (flows.QCFLAT);
   runs trained in the SSB frame use a 12-component Gaussian mixture fitted to falcon's draws instead (inflated x2,
   flattened above its 30% density quantile). Either way in the L-frame latent u of the run's prior.
2. 2M noisy data sets at the proposal draws (simulator.simulate_dataset: CleanSignalLframe + AddNoise with seed
   1000 + round seed), projected on a 64-component SVD basis of clean signals.
3. a fresh flow (512 x 6) on (u, Wiener-scaled SVD coefficients), 800k steps or 45 min (flows.train_flow).
4. NIS: 5000 draws of the fresh flow at the observation with forward RK4 log q, the exact phi0/psi-marginal
   likelihood (likelihood.MarginalLogL, 5760 grid), weights L x N(u; 0, I) / q, zero outside the SSB prior box.
5. the same NIS with the falcon flow itself as proposal; the final result is the larger-ESS one (low-SNR events,
   whose posterior is close to the prior, can do better with the falcon flow).

Outputs <run dir>/refine/ (or --out): refined/ (proposal.json, flow.pt, draws.npz, result.json), falcon_flow/
(draws.npz, result.json), nis_weights_refine.npz, nis_weights_falcon.npz, nis_weights.npz (= the selected one;
samples = the 9 free SSB parameters, logw), summary.json, summary.txt, corner_nis_vs_sbi.png. Finished parts are
reused, so a timed-out job can simply be resubmitted.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

import coordinates as C
import flows as F
import report as R
from likelihood import MarginalLogL, outside_box
from report import log
from run import DEV, Run

RECIPE = dict(
    proposal=dict(type="qcflat", **F.QCFLAT, gmm_k=12, gmm_inflate=2.0, gmm_flat_quantile=0.3),
    simulation=dict(n_sims=2_000_000, batch=4096, svd_basis_sims=16384, n_components=64),
    network=dict(hidden=512, layers=6, time_dim=32),
    training=dict(lr=3e-4, betas=[0.9, 0.9], batch=1024, grad_clip=1.0, ema=0.999, steps=800_000, max_minutes=45),
    evaluation=dict(n_eval=5000, ode_steps=64, angle_grid=5760),
)
SMOKE = dict(n_sims=12288, svd_basis_sims=4096, steps=300, max_minutes=2, n_eval=300, gmm_k=4)
SEED = 7919                  # round seed SEED + 1; proposal +31, NIS +7; falcon-flow NIS SEED + 1000


def recipe(smoke=False):
    cfg = copy.deepcopy(RECIPE)
    if smoke:
        cfg["simulation"].update(n_sims=SMOKE["n_sims"], svd_basis_sims=SMOKE["svd_basis_sims"])
        cfg["training"].update(steps=SMOKE["steps"], max_minutes=SMOKE["max_minutes"])
        cfg["evaluation"]["n_eval"] = SMOKE["n_eval"]
        cfg["proposal"]["gmm_k"] = SMOKE["gmm_k"]
        cfg["smoke"] = True
    return cfg


# ---------------------------------------------------------------------------------------------- GMM proposal (SSB runs)
def gmm_logpdf(u, w, mu, L):
    out = []
    for k in range(len(w)):
        d = np.linalg.solve(L[k], (u - mu[k]).T).T
        out.append(np.log(w[k]) - 0.5 * (d ** 2).sum(1) - np.log(np.diag(L[k])).sum()
                   - 0.5 * u.shape[1] * np.log(2 * np.pi))
    out = np.stack(out, 1)
    m = out.max(1, keepdims=True)
    return (m + np.log(np.exp(out - m).sum(1, keepdims=True)))[:, 0]


def gmm_proposal(u_src, n, k, inflate, flat, seed):
    """n draws of a k-component GMM fitted to u_src, covariances x inflate^2, rejection-flattened above its ``flat``
    density quantile."""
    from sklearn.mixture import GaussianMixture
    g = GaussianMixture(k, covariance_type="full", random_state=seed, reg_covar=1e-6).fit(u_src)
    w, mu, L = g.weights_, g.means_, np.linalg.cholesky(g.covariances_ * inflate ** 2)
    rng = np.random.default_rng(seed)
    us, logc, d = [], None, mu.shape[1]
    while sum(len(x) for x in us) < n:
        m = 2 * n
        comp = rng.choice(len(w), m, p=w)
        uu = mu[comp] + np.einsum("nij,nj->ni", L[comp], rng.standard_normal((m, d)))
        lp = gmm_logpdf(uu, w, mu, L)
        if logc is None:
            logc = float(np.quantile(lp, flat))
        us.append(uu[np.log(rng.random(m)) < np.minimum(0.0, logc - lp)])
    return np.concatenate(us)[:n], dict(type="gmm", k=k, inflate=inflate, flatten=flat)


# ---------------------------------------------------------------------------------------------- NIS
def evaluate(flow, s_obs, ctx, E, seed, latent_frame="lframe"):
    """Draws of ``flow`` at the conditioning s_obs (1, C), forward and reverse log q, marginal likelihood, weights.
    latent_frame: the frame of the prior latent the flow lives in (lframe, or ssb for an SSB-frame falcon flow)."""
    t0 = time.time()
    ud, lq = F.sample_logq(flow, s_obs, E["ode_steps"], seed, n=E["n_eval"])
    lq_rev = F.logq_reverse(flow, ud, s_obs, E["ode_steps"]).cpu().numpy()
    lq, ud = lq.cpu().numpy(), ud.cpu().numpy()
    th = ctx["prior"].forward(torch.as_tensor(ud), mode="standard_normal").numpy()
    zs = C.to_ssb(th, latent_frame)
    ll = ctx["logl"](zs[:, C.FREE])
    lprior = -0.5 * (ud ** 2).sum(1) - 0.5 * ud.shape[1] * np.log(2 * np.pi)
    out = outside_box(zs[:, C.FREE], ctx["bounds"])      # the L-frame latent box maps slightly past the SSB box
    logw = np.where(out, -np.inf, ll + lprior - lq)
    dq, dfc = np.abs(lq - lq_rev), ll.max() - ll
    res = dict(eval_seconds=time.time() - t0, seed=seed, diagnostics=R.weight_diagnostics(logw),
               n_outside_ssb_prior=int(out.sum()), median_deficit_vs_best_draw=float(np.median(dfc)),
               logq_check=dict(abs_diff_fwd_rev_median=float(np.median(dq)), abs_diff_fwd_rev_max=float(dq.max()),
                               ess_pct_with_reverse_logq=100 * R.ess_of(np.where(out, -np.inf, ll + lprior - lq_rev))
                               / len(ll)))
    arrays = dict(u=ud, theta_train_frame=th, samples=zs[:, C.FREE], logq=lq, logq_reverse=lq_rev, logl=ll,
                  logprior=lprior, logw=logw)
    d = res["diagnostics"]
    log(f"NIS: ESS {d['ess']:.1f}/{len(ll)} ({100 * d['efficiency']:.2f}%), max w {d['max_weight']:.3f}, "
        f"k-hat {d['khat']}, median deficit {res['median_deficit_vs_best_draw']:.1f} nat, {res['eval_seconds']:.0f} s")
    return arrays, res


def _done(d):
    return (d / "result.json").is_file() and (d / "draws.npz").is_file()


def _save(d, arrays, res):
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "draws.npz", **arrays)
    R.write_json(d / "result.json", res)


def refined_nis(run, ctx, cfg, root, rows_ssb):
    """Steps 1-4: (arrays, result) of the refined flow's NIS, reused if <root>/refined is complete."""
    d = root / "refined"
    if _done(d):
        log(f"refined NIS: reusing {d}")
        return dict(np.load(d / "draws.npz")), json.loads((d / "result.json").read_text())
    d.mkdir(parents=True, exist_ok=True)
    P, S, T, E = cfg["proposal"], cfg["simulation"], cfg["training"], cfg["evaluation"]
    seed, t_all = SEED + 1, time.time()
    t0 = time.time()
    if run.frame == "lframe":
        Q = {k: P[k] for k in F.QCFLAT}                   # the recipe's qcflat settings (default flows.QCFLAT)
        u, pinfo = F.qcflat_proposal(run.flows()[:1], S["n_sims"], seed + 31, Q=Q)
        pinfo = dict(type="qcflat", **Q, **pinfo)
    else:                                              # SSB-frame falcon flow: its latent is not the refinement's
        log("SSB-frame run: GMM proposal (qcflat needs an L-frame falcon flow)")
        z = C.full_rows(rows_ssb)
        u_src = ctx["prior"].inverse(torch.as_tensor(C.ssb_to_lframe_z(z)), mode="standard_normal").numpy()
        u, pinfo = gmm_proposal(u_src, S["n_sims"], P["gmm_k"], P["gmm_inflate"], P["gmm_flat_quantile"], seed)
    if DEV == "cuda":
        torch.cuda.empty_cache()
    pinfo["seconds"] = time.time() - t0
    R.write_json(d / "proposal.json", pinfo)
    log(f"proposal: {len(u)} draws ({pinfo['type']}), {pinfo['seconds']:.0f} s")
    import simulator
    theta = ctx["prior"].forward(torch.as_tensor(u), mode="standard_normal").numpy()      # L-frame z
    cx, c_obs, lam, noise_std, V, sim_s = simulator.simulate_dataset(
        theta, "lframe", ctx["x_obs"], seed=seed, n_components=S["n_components"], n_basis=S["svd_basis_sims"],
        batch=S["batch"], signal_padding=run.signal_padding, log=log)
    del theta
    summ = F.Summary(lam, noise_std)
    flow, tinfo = F.train_flow(torch.as_tensor(u, dtype=torch.float64), torch.as_tensor(cx), summ, cfg["network"],
                               T, seed)
    del cx, u
    F.save_flow(d / "flow.pt", flow, summ, lam, noise_std, V, cfg, c_obs=c_obs)
    with torch.no_grad():
        s_obs = summ.to(DEV)(torch.as_tensor(c_obs[None], dtype=torch.float32, device=DEV))
    arrays, res = evaluate(flow, s_obs, ctx, E, seed + 7)
    res.update(proposal=pinfo, sim_seconds=sim_s, train={k: v for k, v in tinfo.items() if k != "history"},
               history=tinfo["history"], total_seconds=time.time() - t_all)
    _save(d, arrays, res)
    return arrays, res


def falcon_nis(run, ctx, cfg, root):
    """Step 5: NIS with the falcon run's own conditional flow, same evaluation."""
    d = root / "falcon_flow"
    if _done(d):
        log(f"falcon-flow NIS: reusing {d}")
        return dict(np.load(d / "draws.npz")), json.loads((d / "result.json").read_text())
    flow, _, s_obs = run.flows()[0]
    arrays, res = evaluate(flow, s_obs, ctx, cfg["evaluation"], SEED + 1000, latent_frame=run.frame)
    res["proposal"] = "falcon conditional flow (EMA, best round), no refinement"
    _save(d, arrays, res)
    return arrays, res


def _weights_file(path, arrays, meta):
    np.savez(path, logw=arrays["logw"], logl=arrays["logl"], logprior=arrays["logprior"], logq=arrays["logq"],
             logq_reverse=arrays["logq_reverse"], samples=arrays["samples"],
             metadata_json=json.dumps(R.finite(meta), default=str))


def refine(run_dir, out=None, truth=None, smoke=False):
    run = Run(run_dir)
    if run.n_sources != 1:
        raise SystemExit(f"{run.dir}: {run.n_sources} sources; refine.py is single-source (use gibbs.py)")
    cfg = recipe(smoke)
    root = Path(out or run.dir / "refine").resolve()
    root.mkdir(parents=True, exist_ok=True)
    ctx = dict(prior=run.prior, bounds=run.bounds, x_obs=run.x_obs,
               logl=MarginalLogL(run.x_obs, 1, grid=cfg["evaluation"]["angle_grid"], device=DEV,
                                 signal_padding=run.signal_padding))
    rows = run.falcon_draws()[:, C.FREE]
    log(f"refine {run.dir.name} ({run.frame}): {cfg['simulation']['n_sims']} sims, {cfg['training']['steps']} steps / "
        f"{cfg['training']['max_minutes']} min, {cfg['evaluation']['n_eval']} NIS draws{' [SMOKE]' if smoke else ''}")
    a_ref, r_ref = refined_nis(run, ctx, cfg, root, rows)
    a_fal, r_fal = falcon_nis(run, ctx, cfg, root)
    meta = dict(run_dir=str(run.dir), recipe=cfg, exponent_scale=ctx["logl"].scale, marginalized=["phi0", "psi"],
                target="L_marg(x|theta) N(u; 0, I), zero outside the SSB prior box")
    _weights_file(root / "nis_weights_refine.npz", a_ref, {**meta, "method": "refined flow", **r_ref})
    _weights_file(root / "nis_weights_falcon.npz", a_fal, {**meta, "method": "falcon flow", **r_fal})
    ess_r, ess_f = r_ref["diagnostics"]["ess"], r_fal["diagnostics"]["ess"]
    pick = "falcon" if ess_f > ess_r else "refine"
    arrays, res = (a_fal, r_fal) if pick == "falcon" else (a_ref, r_ref)
    sel = dict(selected=pick, ess_refine=ess_r, ess_falcon=ess_f,
               rule="larger ESS of the refined-flow NIS and the falcon-flow NIS (same target and number of draws)")
    _weights_file(root / "nis_weights.npz", arrays, {**meta, "final_selection": sel, **res})
    single_source_summary(run, root, arrays, res, rows, sel, truth)
    return sel


def single_source_summary(run, root, arrays, res, rows, sel, truth=None):
    """summary.json / summary.txt and the corner plot of the final NIS against falcon's draws."""
    import plot
    w = R.normalized(arrays["logw"])
    d = res["diagnostics"]
    t = None if truth is None else np.asarray(np.load(truth), float).reshape(-1)
    z_nis, z_sbi = C.full_rows(arrays["samples"]), C.full_rows(rows)
    lines = [f"{run.dir.name}: final NIS = {sel['selected']} flow, ESS {d['ess']:.1f}/{d['n']} "
             f"({100 * d['efficiency']:.2f}%), max weight {d['max_weight']:.4f}, k-hat {d['khat']}",
             f"(refined flow ESS {sel['ess_refine']:.1f}, falcon flow ESS {sel['ess_falcon']:.1f})", ""]
    lines += R.summary_table({"NIS": (z_nis, w), "SBI": (z_sbi, None)}, t)
    (root / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    corner = root / "corner_nis_vs_sbi.png"
    plot.single_source_corner(z_nis, w, z_sbi, t, corner, f"{run.dir.name}: NIS ({sel['selected']} flow) vs SBI",
                              lines[0].split(": ", 1)[1])
    R.write_json(root / "summary.json", dict(run=run.dir.name, final_selection=sel, diagnostics=d, corner=str(corner),
                                             table=lines[3:]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--truth", default=None, help=".npy with the 11 true SSB parameters (plots and quantiles)")
    ap.add_argument("--out", default=None, help="default <run dir>/refine")
    ap.add_argument("--smoke", action="store_true", help="tiny sizes, plumbing test only (needs --out)")
    a = ap.parse_args(argv)
    if a.smoke and not a.out:
        ap.error("--smoke needs --out (keep smoke results out of <run dir>/refine)")
    refine(a.run_dir, a.out, a.truth, a.smoke)


if __name__ == "__main__":
    main()
