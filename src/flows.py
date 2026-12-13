"""Conditional flows outside falcon's training loop: sampling with log densities, the qcflat proposal, and training a
fresh flow on offline simulations (refine.py, gibbs.py).

The flows are falcon WhitenedFlow models: a ZCA whitener of the 9-dimensional latent u and a velocity field
v(w, t | s) (flow matching). Draws integrate dw/dt = v from base noise w(0) ~ N(0, I) to w(1) with RK4 and
unwhiten; their log density follows along the same trajectory,

    log q(u) = log N(w0) - int_0^1 div v dt + log|dw/du|,

with the exact divergence (``sample_logq``) or, for proposals only, a Hutchinson estimate (``sample_flow``).
``logq_reverse`` integrates backwards from given points (exact divergence).

qcflat proposal (the refinement / Gibbs default): the falcon run's conditional flow at the observation, base noise
widened to N(0, tau^2 I) with tau = 2, and flattened above its 30% density quantile by rejection (acceptance
min(1, c / q)): it covers the posterior and is nearly flat across it, which is what a proposal for simulations
needs (the flow trained on them learns likelihood x proposal, so the importance weights scale as prior / proposal).
For N-source runs every node's flow is widened and flattened on its own and the draws are joined.

``Summary`` + ``train_flow`` train a fresh WhitenedFlow on (u, SVD coefficients of noisy data): late-time flow-matching
loss, AdamW (fused), EMA 0.999, cosine learning rate to zero over max(step / steps, time / max_minutes); after three
eager warm-up steps the whole step runs as a CUDA graph (model.GraphStep).
"""
from __future__ import annotations

import copy
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

from model import GraphStep, _ema_pairs
from run import DEV
from report import log

FAST = dict(n_probe=1, steps=32, chunk=131072, pilot=262144, margin=1.04)    # proposal numerics (density shapes the
QCFLAT = dict(which="c", tau=2.0, flatten=0.3, umax=10.0)                     # proposal only, never the weights)


# ---------------------------------------------------------------------------------------------- ODE helpers
def velocity(flow, w, t, s):
    return flow.velocity(w, torch.full((len(w), 1), float(t), device=w.device, dtype=w.dtype), s)


def v_div(flow, w, t, s):
    """Velocity and its exact divergence (one autograd pass per dimension)."""
    with torch.enable_grad():
        w = w.detach().requires_grad_(True)
        v = velocity(flow, w, t, s)
        div = torch.zeros(len(w), device=w.device, dtype=w.dtype)
        for i in range(w.shape[1]):
            div = div + torch.autograd.grad(v[:, i].sum(), w, retain_graph=i < w.shape[1] - 1)[0][:, i]
    return v.detach(), div.detach()


def _rk4_logdet(flow, w, ss, steps, t0, dt):
    ld = torch.zeros(len(w), device=w.device, dtype=torch.float64)
    for j in range(steps):
        t = t0 + j * dt
        k1, d1 = v_div(flow, w, t, ss)
        k2, d2 = v_div(flow, w + .5 * dt * k1, t + .5 * dt, ss)
        k3, d3 = v_div(flow, w + .5 * dt * k2, t + .5 * dt, ss)
        k4, d4 = v_div(flow, w + dt * k3, t + dt, ss)
        w = w + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        ld = ld + dt / 6 * (d1 + 2 * d2 + 2 * d3 + d4).double()
    return w, ld


def _base(w):
    return -0.5 * (w.double().pow(2).sum(1) + w.shape[1] * math.log(2 * math.pi))


def sample_logq(flow, S, steps, seed, n=None, chunk=1000):
    """Draws u and their log q along the forward RK4 trajectory (exact divergence). S: conditioning, (1, C) with
    ``n`` draws, or (m, C) with one draw per row. Returns (u (m, 9) tensor on S's device, log q (m,) tensor)."""
    m = n if n is not None else len(S)
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    w0 = torch.randn(m, flow.velocity.param_dim, generator=g).to(S.device)
    us, lqs = [], []
    for i in range(0, m, chunk):
        w = w0[i:i + chunk]
        ss = S.expand(len(w), -1) if n is not None else S[i:i + chunk]
        base = _base(w)
        w, ld = _rk4_logdet(flow, w, ss, steps, 0.0, 1.0 / steps)
        us.append(flow.whitener.unwhiten(w))
        lqs.append(base - ld + flow.whitener.logdet)
    return torch.cat(us), torch.cat(lqs)


def logq_reverse(flow, u, S, steps, chunk=1000):
    """log q at given points u (m, 9), integrating backwards from them; S (1, C) or (m, C)."""
    out = []
    for i in range(0, len(u), chunk):
        z = flow.whitener.whiten(u[i:i + chunk]).float()
        ss = S.expand(len(z), -1) if len(S) == 1 else S[i:i + chunk]
        z, ld = _rk4_logdet(flow, z, ss, steps, 1.0, -1.0 / steps)
        out.append(_base(z) + ld + flow.whitener.logdet)
    return torch.cat(out)


# ---------------------------------------------------------------------------------------------- qcflat proposal
def sample_flow(flow, s, n, tau, seed, steps=64, chunk=65536, with_logq=False, n_probe=2, umax=None):
    """n draws (float64 numpy) of a flow with conditioning s (1, C) and base noise N(0, tau^2 I); with_logq also
    their log density under this widened flow (Hutchinson, n_probe Rademacher probes). Non-finite draws and draws
    with max |u| > umax are dropped and replaced."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    d, dt = flow.velocity.param_dim, 1.0 / steps
    us, lqs, have = [], [], 0

    def vd(w, t, ss, eps):
        if not with_logq:
            with torch.no_grad():
                return velocity(flow, w, t, ss), None
        with torch.enable_grad():
            w = w.detach().requires_grad_(True)
            v = velocity(flow, w, t, ss)
            div = torch.zeros(len(w), device=w.device)
            for k, e in enumerate(eps):
                div = div + (torch.autograd.grad(v, w, e, retain_graph=k < len(eps) - 1)[0] * e).sum(1)
        return v.detach(), (div / len(eps)).detach()

    while have < n:
        m = min(chunk, max(n - have, 1024))
        w0 = (tau * torch.randn(m, d, generator=g)).to(s.device)
        w, ss, ld = w0.clone(), s.expand(m, -1), torch.zeros(m, device=s.device)
        for j in range(steps):
            t = j * dt
            eps = ([torch.randint(0, 2, (m, d), device=s.device).float() * 2 - 1 for _ in range(n_probe)]
                   if with_logq else [])
            k1, d1 = vd(w, t, ss, eps)
            k2, d2 = vd(w + .5 * dt * k1, t + .5 * dt, ss, eps)
            k3, d3 = vd(w + .5 * dt * k2, t + .5 * dt, ss, eps)
            k4, d4 = vd(w + dt * k3, t + dt, ss, eps)
            w = w + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            if with_logq:
                ld = ld + dt / 6 * (d1 + 2 * d2 + 2 * d3 + d4)
        with torch.no_grad():
            u = flow.whitener.unwhiten(w).double().cpu().numpy()
        keep = np.isfinite(u).all(1)
        if umax:
            keep &= np.abs(u).max(1) <= umax
        us.append(u[keep])
        have += int(keep.sum())
        if with_logq:
            base = -0.5 * (w0.double().pow(2).sum(1) / tau ** 2 + d * math.log(2 * math.pi)) - d * math.log(tau)
            lqs.append((base - ld.double() + float(flow.whitener.logdet)).cpu().numpy()[keep])
    u = np.concatenate(us)[:n]
    return (u, np.concatenate(lqs)[:n]) if with_logq else u


def flatten_draws(flow, s, n, tau, flatten, seed, umax, opt=FAST):
    """n draws of the tau-widened flow, flattened above its ``flatten`` density quantile (acceptance min(1, c/q)).
    A pilot batch fixes the cap c and the acceptance rate; then only the draws still needed (x margin) are made."""
    rng = np.random.default_rng(seed)
    out, logc, drawn, k, acc = [], None, 0, 0, None
    while sum(len(x) for x in out) < n:
        need = n - sum(len(x) for x in out)
        if opt["pilot"] and logc is None:
            m = min(opt["pilot"], 2 * n)
        elif opt["pilot"]:
            m = int(math.ceil(need / max(acc, 1e-3) * opt["margin"])) + 1024
        else:
            m = 2 * n
        uu, lq = sample_flow(flow, s, m, tau, seed + 1000 * k, steps=opt["steps"], chunk=opt["chunk"],
                             with_logq=True, n_probe=opt["n_probe"], umax=umax)
        ok = np.isfinite(lq)
        uu, lq = uu[ok], lq[ok]
        if logc is None:
            logc = float(np.quantile(lq, flatten))
        out.append(uu[np.log(rng.random(len(lq))) < np.minimum(0.0, logc - lq)])
        drawn += len(lq)
        k += 1
        acc = sum(len(x) for x in out) / drawn
    return np.concatenate(out)[:n], dict(acceptance=acc, logc=logc, drawn=drawn, passes=k)


def qcflat_proposal(flows, n, seed, Q=QCFLAT):
    """n qcflat draws in the joint latent [u_1 | ... | u_N] from the run's node flows [(flow_c, flow_m, s_obs)]
    (node k seeded seed + 1009 k). Returns (u (n, 9 N), info)."""
    us, info = [], {}
    for k, (flow_c, flow_m, s_obs) in enumerate(flows):
        flow, s = (flow_c, s_obs) if Q["which"] == "c" else (flow_m, torch.zeros_like(s_obs))
        if Q["flatten"]:
            u, inf = flatten_draws(flow, s, n, Q["tau"], Q["flatten"], seed + 1009 * k, Q["umax"])
        else:
            u, inf = sample_flow(flow, s, n, Q["tau"], seed + 1009 * k, steps=FAST["steps"], chunk=FAST["chunk"],
                                 umax=Q["umax"]), dict(acceptance=1.0)
        us.append(np.asarray(u)[:n])
        info[f"node{k + 1}"] = inf
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return np.concatenate(us, 1), (info["node1"] if len(flows) == 1 else info)


# ---------------------------------------------------------------------------------------------- fresh flows
class Summary(nn.Module):
    """Wiener-scaled SVD projections (falcon DynamicSVD gain sqrt(lam) / (lam + sigma^2)), fixed."""

    def __init__(self, lam, noise_std):
        super().__init__()
        lam, sig = torch.as_tensor(lam).float(), torch.as_tensor(noise_std).float()
        self.register_buffer("gain", lam.sqrt() / (lam + sig ** 2))
        self.out_dim = len(lam)

    def forward(self, c):
        return c * self.gain


def train_flow(U, Cx, summ, net, tr, seed):
    """A fresh WhitenedFlow on latents U (m, d) float64 and SVD coefficients Cx (m, k). net: hidden, layers,
    time_dim; tr: lr, betas, batch, grad_clip, ema, steps, max_minutes. Returns (EMA flow in eval mode, info)."""
    from falcon.estimators.flow_matching import WhitenedFlow, fm_loss_late
    torch.manual_seed(seed)
    n = len(U)
    flow = WhitenedFlow(U.shape[1], summ.out_dim, hidden=net["hidden"], layers=net["layers"], time_dim=net["time_dim"])
    nval = min(max(2000, n // 50), n // 5)
    flow.whitener.refit(U[nval:])
    flow, summ = flow.to(DEV), summ.to(DEV)
    W, Cx = flow.whitener.whiten(U.to(DEV)).float(), Cx.to(DEV)
    params = list(flow.parameters())
    cuda = DEV == "cuda"
    if cuda:
        lr_t = torch.tensor(float(tr["lr"]), device=DEV)
        opt = torch.optim.AdamW(params, lr=lr_t, betas=tuple(tr["betas"]), fused=True, capturable=True)
    else:
        lr_t = None
        opt = torch.optim.AdamW(params, lr=tr["lr"], betas=tuple(tr["betas"]))
    ema_f = copy.deepcopy(flow)
    pairs, decay = _ema_pairs(ema_f, flow), tr["ema"]

    def body(idx):
        opt.zero_grad(set_to_none=True)
        loss = fm_loss_late(flow.velocity, W[idx], summ(Cx[idx]), k=8.0, mix=0.5)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, tr["grad_clip"])
        opt.step()
        with torch.no_grad():
            for dst, src in pairs:
                torch._foreach_mul_(dst, decay)
                torch._foreach_add_(dst, src, alpha=1.0 - decay)
        return (loss.detach(),)

    step_fn = GraphStep(body, enabled=cuda and os.environ.get("REFINE_FAST_GRAPH", "1") != "0", name="flow train step")
    t0, step, hist, tmax, frac = time.time(), 0, [], tr["max_minutes"] * 60, 0.0
    while frac < 1.0:
        perm = torch.randperm(n - nval, device=DEV) + nval
        for i in range(0, len(perm) - tr["batch"] + 1, tr["batch"]):
            frac = max(step / tr["steps"], (time.time() - t0) / tmax)
            if frac >= 1.0:
                break
            lr = tr["lr"] * 0.5 * (1 + math.cos(math.pi * frac))
            if lr_t is not None:
                lr_t.fill_(lr)
            else:
                for g in opt.param_groups:
                    g["lr"] = lr
            (loss,) = step_fn(perm[i:i + tr["batch"]])
            step += 1
            if step % 5000 == 0:
                with torch.no_grad():
                    torch.manual_seed(123)
                    vl = float(fm_loss_late(ema_f.velocity, W[:nval], summ(Cx[:nval]), k=8.0, mix=0.5))
                hist.append((step, round(time.time() - t0, 1), float(loss), vl))
                if step % 50000 == 0:
                    log(f"  step {step} frac {frac:.3f} train {float(loss):.4f} val(ema) {vl:.4f}")
    info = dict(steps=step, epochs=step * tr["batch"] / (n - nval), train_seconds=time.time() - t0, n_train=n - nval,
                n_val=nval, final_val=hist[-1][3] if hist else None, history=hist, cuda_graph=step_fn.captured)
    log(f"  trained {step} steps in {info['train_seconds']:.0f} s (cuda graph {step_fn.captured}"
        + (f", capture failed: {step_fn.error})" if step_fn.error else ")"))
    return ema_f.eval(), info


def save_flow(path, flow, summ, lam, noise_std, V, recipe, **extra):
    torch.save(dict(flow=flow.state_dict(), summary=summ.state_dict(), lam=lam, noise_std=noise_std, V=V,
                    recipe=recipe, **extra), path)


def load_flow(path, dim=9):
    """(flow, summary, checkpoint dict) of save_flow, on DEV."""
    from falcon.estimators.flow_matching import WhitenedFlow
    ck = torch.load(path, map_location=DEV, weights_only=False)
    N = ck["recipe"]["network"]
    flow = WhitenedFlow(dim, len(ck["lam"]), hidden=N["hidden"], layers=N["layers"], time_dim=N["time_dim"])
    flow.load_state_dict(ck["flow"])
    summ = Summary(ck["lam"], ck["noise_std"])
    summ.load_state_dict(ck["summary"])
    return flow.to(DEV).eval(), summ.to(DEV), ck
