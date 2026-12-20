# `flows.py`

Conditional normalising flows outside falcon's training loop:

- draws of a flow with their exact log density, and the log density at given points;
- the **qcflat** proposal, built from a finished falcon run's flows;
- training a fresh flow on offline simulations, and saving and loading it.

[`refine.py`](refine.md) (one source) and [`gibbs.py`](gibbs.md) (N sources) use all of it. The flows are falcon
`WhitenedFlow` models: a ZCA whitener of the 9-dimensional prior latent u of one source and an MLP velocity field
`v(w, t | s)` trained by flow matching.

## How it is used

```python
import torch
import flows as F
from run import Run

run = Run("output/<run>")
nodes = run.flows()                                       # [(flow_c, flow_m, s_obs)], one per source node

u, info = F.qcflat_proposal(nodes, n=2_000_000, seed=7951)          # (n, 9 N) float64 numpy

flow, _, s_obs = nodes[0]
ud, lq = F.sample_logq(flow, s_obs, steps=64, seed=1, n=5000)        # draws and exact log q (torch)
lq_rev = F.logq_reverse(flow, ud, s_obs, steps=64)                   # log q at given points

# a fresh flow on (u, SVD coefficients cx) of simulations at the draws u (simulator.simulate_dataset)
summ = F.Summary(lam, noise_std)
flow, info = F.train_flow(torch.as_tensor(u), torch.as_tensor(cx), summ, net, tr, seed=7920)
F.save_flow("flow.pt", flow, summ, lam, noise_std, V, recipe={"network": net, "training": tr})
flow, summ, ck = F.load_flow("flow.pt")
```

`net` and `tr` are the `network` and `training` groups of `refine.RECIPE`. There is no command line.

## How it works

**Sampling with log density.** A draw integrates `dw/dt = v(w, t | s)` from base noise `w(0) ~ N(0, I)` to
`w(1)` with RK4 and unwhitens it. Its log density follows along the same trajectory:

    log q(u) = log N(w(0); 0, I) - int_0^1 div_w v dt + log|dw/du|.

`sample_logq` and `logq_reverse` use the exact divergence (one autograd pass per latent dimension).
`logq_reverse` starts at given points and integrates backwards. Forward and reverse agree up to the RK4 error;
`refine.py` records the difference as a check.

**qcflat proposal.** The offline simulations need a proposal that covers the posterior and is roughly flat across
it. qcflat builds one from falcon's conditional flow at the observation (`QCFLAT`):

1. **Widen**: base noise `N(0, tau² I)` with `tau = 2`. Draws with `max |u| > 10` are dropped.
2. **Flatten**: the density `q_tau` of each draw is estimated cheaply (Hutchinson divergence, 32 RK4 steps). The cap
   `c` is the 30 % quantile of `q_tau` in a pilot batch. Each draw is kept with probability `min(1, c / q_tau)`,
   so the kept draws have density proportional to `min(q_tau, c)`: unchanged in the tails, flat in the bulk.
3. **Join**: for N sources each node's flow is widened and flattened on its own, and the blocks are concatenated to
   the joint latent `[u_1 | ... | u_N]`.

The proposal density never enters an importance weight: the weights use the flow trained on the simulations. The
cheap numerics are therefore enough.

**Training a fresh flow.** `train_flow` fits a new `WhitenedFlow` to pairs (u, data summary). The summary is
`Summary(c)`: the SVD coefficients of the noisy data times falcon `DynamicSVD`'s Wiener gain
`sqrt(lam) / (lam + sigma²)`. Training uses falcon's late-time flow-matching loss, fused AdamW, gradient clipping
and an EMA copy (decay 0.999). The learning rate follows a cosine to zero over
`max(step / steps, elapsed / max_minutes)`, so whichever budget runs out first ends training. The first
`min(max(2000, m/50), m/5)` rows are held out for validation. On a GPU the training step runs as a CUDA graph
(`model.GraphStep`; `REFINE_FAST_GRAPH=0` turns it off). The EMA flow is returned.

## Main classes and functions

- `sample_logq(flow, S, steps, seed, n=None)`: draws and exact log q; `S` is `(1, C)` with `n` draws or `(m, C)`
  with one draw per row.
- `logq_reverse(flow, u, S, steps)`: exact log q at given points `u (m, 9)`.
- `sample_flow(flow, s, n, tau, seed, ...)`: draws of the tau-widened flow, optionally with a Hutchinson log q.
- `flatten_draws(...)`: the flattening step of qcflat.
- `qcflat_proposal(flows, n, seed, Q=QCFLAT)`: qcflat draws in the joint latent; node k is seeded `seed + 1009 k`.
- `Summary(lam, noise_std)`: the fixed Wiener-gain layer applied to SVD coefficients.
- `train_flow(U, Cx, summ, net, tr, seed)`: trains a fresh flow; returns `(EMA flow, info)` with the loss history.
- `save_flow(path, flow, summ, lam, noise_std, V, recipe, **extra)`, `load_flow(path)`: one `torch.save`
  checkpoint; `load_flow` rebuilds the network from `recipe["network"]`.

## Pitfalls

- **Latent and frame.** u is the standard-normal prior latent of [`priors.py`](priors.md), in the frame the flow
  was trained in. Map it to parameters with the matching prior (`prior.forward(u, mode="standard_normal")`).
- **Exact log q is expensive**: 4 × `steps` × 9 backward passes per chunk. Keep `n` modest.
- **Hutchinson probes use torch's global RNG**, not `seed`. Seed torch as well if you need bit-identical qcflat
  draws.
- **Wall-clock budget.** `max_minutes` enters the learning-rate schedule, so slower hardware trains fewer steps.
- **`load_flow` unpickles** (`weights_only=False`). Load only checkpoints you wrote.
