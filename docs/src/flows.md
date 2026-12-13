# `flows.py`

Conditional normalising flows outside falcon's training loop. It provides:

- draws with exact log densities from a flow-matching flow, and log densities at given points;
- the qcflat proposal built from a falcon run's flows;
- training a fresh flow on offline simulations, and saving and loading it.

`refine.py` (stage 2, one source) and `gibbs.py` (stage 3, N sources) use all of it. The flows are falcon
`WhitenedFlow` models (from `falcon.estimators.flow_matching`): a ZCA whitener of the 9-dimensional latent u and an
MLP velocity field `v(w, t | s)`. The module imports `GraphStep` and `_ema_pairs` from `model` (so it also applies
`precision`: TF32 off), `DEV` from [`run.py`](run.md) and `log` from [`report.py`](report.md).

## Usage

```python
import torch
import flows as F
from run import Run

run = Run("output/<run>")
nodes = run.flows()                                  # [(flow_c, flow_m, s_obs)] per node

# 1. qcflat proposal in the run's (joint) latent
u, info = F.qcflat_proposal(nodes, n=2_000_000, seed=7951)    # (n, 9 N) float64 numpy

# 2. draws + exact log q of a flow at a fixed conditioning, and log q at given points
flow, _, s_obs = nodes[0]
ud, lq = F.sample_logq(flow, s_obs, steps=64, seed=1, n=5000)  # (5000, 9), (5000,) torch float64
lq_rev = F.logq_reverse(flow, ud, s_obs, steps=64)            # (5000,)

# 3. a fresh flow on (u, SVD coefficients) of offline simulations (one source shown)
import simulator
theta = run.prior.forward(torch.as_tensor(u), mode="standard_normal").numpy()       # training-frame z
cx, c_obs, lam, noise_std, V, _ = simulator.simulate_dataset(
    theta, run.frame, run.x_obs, seed=7920, n_components=64, n_basis=16384, batch=4096,
    signal_padding=run.signal_padding)
summ = F.Summary(lam, noise_std)
net = dict(hidden=512, layers=6, time_dim=32)
tr = dict(lr=3e-4, betas=[0.9, 0.9], batch=1024, grad_clip=1.0, ema=0.999, steps=800_000, max_minutes=45)
flow, info = F.train_flow(torch.as_tensor(u, dtype=torch.float64), torch.as_tensor(cx), summ, net, tr, seed=7920)
F.save_flow("flow.pt", flow, summ, lam, noise_std, V, recipe={"network": net, "training": tr})
flow, summ, ck = F.load_flow("flow.pt")
```

`net` and `tr` above are the values of `refine.RECIPE`. The Gibbs block flows use the same values with 400k steps
and 20 min. There is no command line.

## Inputs and outputs

- **Latent** `u`: the standard-normal prior latent of [`priors.py`](priors.md), 9 columns per source, in the
  frame the flow was trained in (falcon's flows: the run's training frame; fresh flows: the latent their training
  draws came from). Map it to z with `Run.prior` (or the Gibbs prior) and `mode="standard_normal"`.
- **Conditioning** `s` / `S`: torch float32. For falcon's flows it is the embedded observation `s_obs (1, C)` from
  `Run.flows()`. For fresh flows it is `Summary(c)`, the Wiener-scaled SVD coefficients `(m, k)` of the data.
- **Log densities** are natural-log densities of u with respect to Lebesgue measure in the latent.
- **Return types.** `sample_logq` and `logq_reverse` return torch tensors (float64) on the conditioning's device.
  `sample_flow`, `flatten_draws` and `qcflat_proposal` return float64 NumPy arrays.
- **Files.** `save_flow` writes one `torch.save` checkpoint (`refine/refined/flow.pt`, `gibbs/block_<k>.pt`).
  `load_flow` reads it.

## How it works

### Flow-matching ODE with log density

A `WhitenedFlow` has a whitener with mean `mu`, `Sigma^(-1/2) = W` and `Sigma^(1/2) = S` fitted to the training
latents, `w = (u - mu) W` and `u = mu + w S`, and `logdet = log|dw/du| = -1/2 log det Sigma`. Sampling integrates

    dw/dt = v(w, t | s),    w(0) ~ N(0, I),    t: 0 -> 1,

and unwhitens `w(1)`. The log density follows the instantaneous change of variables along the same trajectory:

    log q(u) = log N(w(0); 0, I) - int_0^1 div_w v(w(t), t | s) dt + logdet.

`_rk4_logdet` integrates the augmented system `(w, int div v)` with classical RK4 (`steps` equal steps). The four
stages use the divergence at the stage points, and the accumulated divergence is float64. `v_div` computes the
**exact** divergence, one autograd pass per latent dimension (9 per stage). It enables gradients locally, so it also
works inside `torch.no_grad()`.

- `sample_logq` draws `w(0)` from a CPU generator seeded with `seed` (all draws at once, so the result does not
  depend on `chunk`), integrates t = 0 -> 1, and returns `u = unwhiten(w(1))` and
  `log q = log N(w0) - ld + logdet`.
- `logq_reverse` starts from `w(1) = whiten(u)` and integrates t = 1 -> 0 (step `-1/steps`), so the accumulated
  `ld` is `-int_0^1 div v dt` and `log q = log N(w(0)) + ld + logdet`.

Forward and reverse agree up to the RK4 error. `refine.py` records their difference (`logq_check`) and the ESS with
the reverse values. `gibbs.py` uses `logq_reverse` for all K i-SIR candidates, including the current state, which
was not drawn in this sweep.

### qcflat proposal

The proposal for the offline simulations has to cover the posterior and be roughly flat across it. A flow trained
on (u, data) pairs drawn from a proposal learns likelihood x proposal, so the importance weights of its draws scale
as prior / proposal. qcflat ("conditional, widened, flattened") builds such a proposal from falcon's conditional
flow at the observation:

1. **Widen** (`sample_flow`). The base noise is `N(0, tau^2 I)` with `tau = 2` instead of N(0, I), pushed through the
   same ODE. With `with_logq` the density of this widened flow is

       log q_tau(u) = log N(w(0); 0, tau^2 I) - int_0^1 div v dt + logdet,

   with the divergence from a Hutchinson estimate, `div v ~ (1/P) sum_p eps_p^T (dv/dw) eps_p` with P Rademacher
   probes `eps_p` (fresh at each RK4 step, the same for the four stages). Draws with non-finite components or
   `max |u| > umax` (10) are dropped and replaced by further draws.
2. **Flatten** (`flatten_draws`). A pilot pass of `min(pilot, 2 n)` draws fixes the cap `log c`, the `flatten = 0.3`
   quantile of the pilot's `log q_tau`. Each draw is accepted with probability `min(1, c / q_tau(u))`, so the
   accepted draws have density proportional to `min(q_tau(u), c)`: unchanged in the tails, flat above the cap. Later
   passes draw `ceil(need / acc * margin) + 1024` (margin 1.04) until n draws are accepted. Pass k uses seed
   `seed + 1000 k`. The acceptance uses a NumPy generator seeded with `seed`.
3. **Join** (`qcflat_proposal`). For N sources each node's flow is widened and flattened on its own (node k with seed
   `seed + 1009 k`), and the blocks are concatenated to the joint latent `[u_1 | ... | u_N]` of `Run.prior`.

The proposal's own density is never used in a weight. It only shapes where the simulations are. The weights use the
density of the flow trained on those simulations. The cheap numerics in `FAST` (32 RK4 steps, one Hutchinson probe)
are therefore sufficient.

### Training a fresh flow (`train_flow`)

Data: latents `U (m, 9)` float64 and SVD coefficients `Cx (m, k)` of noisy simulations. The conditioning is
`Summary(Cx)`, the coefficients times falcon `DynamicSVD`'s Wiener gain `sqrt(lam) / (lam + sigma^2)`, where `lam`
are the SVD eigenvalues and `sigma` the noise standard deviation of the coefficients.

1. `torch.manual_seed(seed)`. Build `WhitenedFlow(9, k, hidden, layers, time_dim)`.
2. The first `nval = min(max(2000, m // 50), m // 5)` rows are the validation set. The whitener is refit on the
   other rows. All whitened latents (float32) and coefficients move to `DEV`.
3. Optimiser: AdamW with `lr`, `betas` (torch's default weight decay, 0.01). On CUDA it is fused and capturable,
   with the learning rate held in a device tensor. An EMA copy of the flow is kept with decay `ema`, updated with
   `torch._foreach_*` on the parameter/buffer pairs of `model._ema_pairs`.
4. Loss: falcon's `fm_loss_late` (`k = 8`, `mix = 0.5`). The time is drawn from
   `p(t) = (1 - mix) + mix k t^(k-1)`, which favours late times, and `w_t = (1 - t) w0 + t w1` with antithetic
   `w0, -w0`. The loss is `mean |v(w_t, t | s) - (w1 - w0)|^2`. The gradient norm is clipped to `grad_clip`.
5. Step: one optimiser step plus the EMA update, wrapped in `model.GraphStep`. After 3 eager warm-up steps it is
   captured as a CUDA graph and replayed (CUDA only; `REFINE_FAST_GRAPH=0` disables it).
6. Schedule: epochs over a random permutation of the training rows, full batches only. Before every step the
   progress is `frac = max(step / steps, elapsed / (60 max_minutes))`, the learning rate is
   `lr * (1 + cos(pi frac)) / 2`, and training stops when `frac >= 1`. Whichever budget runs out first ends training.
7. Every 5000 steps the EMA flow's validation loss is computed on all validation rows (after
   `torch.manual_seed(123)`) and appended to the history. Every 50 000 steps a line is logged.
8. Returns the EMA flow in eval mode.

## API reference

### Constants

- `FAST = dict(n_probe=1, steps=32, chunk=131072, pilot=262144, margin=1.04)`: numerics of the proposal.
- `QCFLAT = dict(which="c", tau=2.0, flatten=0.3, umax=10.0)`: the qcflat recipe. `which="c"` uses the conditional
  flow at `s_obs`. Any other value uses the marginal flow with zero conditioning. `flatten=0` (falsy) skips the
  flattening. `refine.RECIPE["proposal"]` records these values.

### ODE helpers

- `velocity(flow, w, t, s)`: `flow.velocity(w, t, s)` with scalar `t` broadcast to `(len(w), 1)`.
- `v_div(flow, w, t, s) -> (v, div)`: velocity and exact divergence, both detached.
- `_rk4_logdet(flow, w, ss, steps, t0, dt) -> (w, ld)`: `steps` RK4 steps from `t0` with step `dt` (negative for
  the reverse direction). `ld` (float64) is the RK4 integral of the divergence.
- `_base(w)`: `log N(w; 0, I)` per row, float64.

### `sample_logq(flow, S, steps, seed, n=None, chunk=1000) -> (u, logq)`

Draws and their exact log q. `S` is `(1, C)` with `n` draws, or `(m, C)` with one draw per row (`n=None`). Returns
`u (m, 9)` float64 and `logq (m,)` float64, on `S`'s device. Integration is done in chunks of `chunk` rows.

### `logq_reverse(flow, u, S, steps, chunk=1000) -> logq`

Exact log q at given points `u (m, 9)`, integrating backwards. `S` is `(1, C)` (broadcast) or `(m, C)`.

### `sample_flow(flow, s, n, tau, seed, steps=64, chunk=65536, with_logq=False, n_probe=2, umax=None)`

`n` draws (float64 NumPy `(n, 9)`) of the tau-widened flow at conditioning `s (1, C)`. With `with_logq`, it also
returns their Hutchinson log density `(n,)`. The base noise comes from a CPU generator seeded with `seed`. Each pass
draws `min(chunk, max(n - have, 1024))` rows. Non-finite rows and rows with `max |u| > umax` are dropped.

### `flatten_draws(flow, s, n, tau, flatten, seed, umax, opt=FAST) -> (u, info)`

`n` draws flattened above the `flatten` density quantile (see above). `info = dict(acceptance, logc, drawn,
passes)`. With `opt["pilot"]` falsy, every pass draws `2 n` and the cap comes from the first pass.

### `qcflat_proposal(flows, n, seed, Q=QCFLAT) -> (u, info)`

`flows`: the list from `Run.flows()` (`[(flow_c, flow_m, s_obs)]`). Returns `u (n, 9 N)` float64 in the joint
latent and `info`: the `flatten_draws` info of node 1 for one node, otherwise `{"node1": ..., "nodeN": ...}`. It
calls `torch.cuda.empty_cache()` after each node.

### `class Summary(nn.Module)`

```python
Summary(lam, noise_std)
```

A fixed layer, `forward(c) = c * gain` with the buffer `gain = sqrt(lam) / (lam + noise_std^2)` (float32).
`out_dim = len(lam)`. `lam` and `noise_std` are the per-component eigenvalues and noise standard deviations
returned by `simulator.simulate_dataset`.

### `train_flow(U, Cx, summ, net, tr, seed) -> (flow, info)`

- `U`: torch float64 `(m, d)` latents. `Cx`: torch `(m, k)` SVD coefficients (float32 from `simulate_dataset`).
- `summ`: a `Summary`. `net`: `hidden`, `layers`, `time_dim`. `tr`: `lr`, `betas`, `batch`, `grad_clip`, `ema`,
  `steps`, `max_minutes`. `seed`: torch seed.
- Returns the EMA `WhitenedFlow` on `DEV` in eval mode and `info = dict(steps, epochs, train_seconds, n_train,
  n_val, final_val, history, cuda_graph)`. `history` is a list of `(step, seconds, train loss, EMA val loss)` every
  5000 steps. `final_val` is the last validation loss, or `None` if fewer than 5000 steps were run.
- Side effects: reseeds torch's global RNG (`seed`, then 123 at every validation) and logs progress.

### `save_flow(path, flow, summ, lam, noise_std, V, recipe, **extra)`

`torch.save` of `dict(flow=state_dict, summary=state_dict, lam, noise_std, V, recipe, **extra)`. `V` is the SVD
basis `(k, D)` (Gibbs projects residuals with `R @ V.T`). `recipe["network"]` must hold `hidden`, `layers` and
`time_dim`, because `load_flow` rebuilds the network from it. `refine.py` adds `c_obs`, `gibbs.py` adds `source`.

### `load_flow(path, dim=9) -> (flow, summary, checkpoint)`

Rebuilds the `WhitenedFlow(dim, len(lam), **recipe["network"])` and the `Summary` from a `save_flow` file, on
`DEV`, flow in eval mode. Returns the raw checkpoint dict as well. Uses `torch.load(..., weights_only=False)`.

## Constants, seeds and environment variables

- `FAST`, `QCFLAT` (above).
- Seeds: `sample_logq` and `sample_flow` seed a private CPU generator for the base noise. `flatten_draws` seeds a
  NumPy generator for the acceptance and uses `seed + 1000 k` per pass. `qcflat_proposal` uses `seed + 1009 k` per
  node. `train_flow` calls `torch.manual_seed(seed)`. The callers' seeds: `refine.py` proposal `7920 + 31`, training
  `7920`, NIS `7920 + 7`, falcon-flow NIS `8919`. Gibbs: proposal `seed + 31`, block k training `seed + 100 k`.
- `REFINE_FAST_GRAPH`: `"0"` turns off the CUDA-graph training step (default on when CUDA is available).
- `precision` (imported through `model`) reads `FALCON_ALLOW_TF32`, `FALCON_DETERMINISTIC`, `FALCON_SEED` and
  `FALCON_PRECISION_QUIET` at import time.

## Pitfalls

- **Hutchinson probes are not seeded by `seed`.** `sample_flow` draws the Rademacher probes with
  `torch.randint` on the device's global generator. The estimated `log q_tau`, and therefore the cap and the
  accepted set of qcflat draws, depend on the global torch RNG state as well as on `seed`. Set `FALCON_SEED` (or
  seed torch yourself) if you need bit-identical proposals.
- **Cost of exact log q.** `sample_logq` and `logq_reverse` take 4 x `steps` x 9 backward passes. At 64 steps that
  is ~2300 network backward passes per chunk. Keep `n` modest. The proposal path uses the Hutchinson estimate for
  this reason.
- **Frames of the latent.** qcflat draws live in the latent of the falcon run's training frame. Single-source
  refinement uses qcflat only for L-frame runs. For SSB runs `refine.py` falls back to a GMM proposal (see
  [pipelines.md](../pipelines.md)).
- **`umax` truncation.** Draws with `|u| > 10` in any component are discarded. That is far outside the prior's
  N(0, I) latent, so the truncation is harmless.
- **Validation split by position.** `train_flow` uses the *first* `nval` rows as validation. The rows must be in
  random order, which is the case for i.i.d. proposal draws.
- **RNG reset during training.** `torch.manual_seed(123)` before every validation resets torch's global RNG (CPU and
  CUDA). After each validation, the random stream of the training step (flow-matching times and noise, and the
  permutation of the next epoch) restarts from the same state.
- **Wall-clock budget.** `max_minutes` enters the learning-rate schedule. On slower hardware, or with a busy GPU,
  training does fewer steps, and the result is not reproducible across machines.
- **`load_flow` unpickles.** `weights_only=False` executes pickled objects. Load only checkpoints you wrote.
- **Under `torch.no_grad()`.** `sample_logq`/`logq_reverse` still work, because `v_div` enables gradients locally.
