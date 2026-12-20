# `run.py`

Reads a finished falcon run directory. Every stage after training starts from `Run(run_dir)`: `refine.py`,
`gibbs.py`, `reconstruction.py` and `plot.py`. A `Run` gives the run's config and structure, its prior, the prior
box, the observation, falcon's posterior draws and the trained flows.

## How it is used

```python
from run import Run, DEV

run = Run("output/<run>")
run.nodes, run.n_sources, run.frame       # ['z1', 'z2'], 2, 'lframe'
run.prior                                 # latent <-> z map of the flows
run.bounds                                # (11 N, 2) prior box
run.x_obs                                 # (2, 8640) float64 observation
z = run.falcon_draws()                    # (5000, 11 N) falcon posterior draws, SSB frame
z_train = run.falcon_draws(ssb=False)     # the same in the training frame
flow_c, flow_m, s_obs = run.flows()[0]    # node z1: conditional flow, marginal flow, embedded observation
s, noise, z_true = run.scenario()         # simulated data sets only; None otherwise
```

`src/` must be on the import path. There is no command line.

## How it works

A run directory, as falcon and [`scripts/pipeline.sh`](../scripts.md) write it, holds:

```
<run>/
  config.yml               falcon's resolved config (read first)
  config_frozen.yml        the training config written by config.py (read if config.yml is missing)
  graph/<node>/            the trained estimator of each node (z, or z1 .. zN)
  samples/posterior/*.npz  falcon's posterior draws, one draw per file, one key per node
```

- **Config and structure.** The config is resolved into a plain dict. The estimator nodes and the training frame
  come from [`config.py`](config.md) (`estimator_nodes`, `frame_of`). For N sources, `prior` and `falcon_draws`
  first run `check_tc_labelling` (absolute t_c + `priors.OrderedTc`) and raise `ValueError` if it fails.
- **Prior.** One source: the node's falcon prior. N sources: [`priors.JointPrior`](priors.md), whose latent is the
  node latents side by side and whose output is the joint z `(rows, 11 N)` with absolute merger times.
- **Box.** The node boxes stacked; column 5 (t_c) of every source is the `tc_range` of the `s` node.
- **Observation.** The file named by `graph.x.observed`, looked up against the run directory, the repository root
  and the current directory, in that order.
- **falcon's draws.** The per-node draws are joined into the joint z. falcon's `priors.OrderedTc` constraint keeps
  the sources in t_c order; any row out of order is dropped with a log line. The draws are converted to SSB unless
  `ssb=False`.
- **Flows.** Each node's estimator is loaded with `falcon.load_posterior`. The observation is tokenized with the
  run's own `tokens` node and embedded once per node.

## Main classes and functions

- `Run(run_dir)`: the reader. Raises `FileNotFoundError` without `config.yml` or `config_frozen.yml`.
  - `nodes`, `n_sources`, `frame`, `signal_padding`, `tc_range`: structure read from the config.
  - `prior`, `bounds`, `x_obs`: cached on first use.
  - `falcon_draws(ssb=True)`: falcon's draws as `(rows, 11 N)` float64.
  - `flows(device=DEV)`: per node, `(conditional flow, marginal flow, s_obs)`; `s_obs` is `(1, embedding width)`.
  - `tokens()`: the chirp tokens of the observation, `(1, n_tokens, 13)`.
  - `scenario()`: `(clean signals (N, 2, T), noise (2, T), z_true (11 N,))` from the `components.npz` next to the
    observation ([data.md](../data.md)), or `None`.
  - `posterior(node, device=DEV)`: falcon's `Posterior` of one node.
- `build(spec, **extra)`: instantiates a `_target_` config entry.
- `load_array(spec, run_dir=None)`: loads an observation path as written in a config (`.npy`, `.npz` or
  `"file.npz['key']"`).
- `DEV`: `"cuda"` if a GPU is visible at import, else `"cpu"`.

## Pitfalls

- **Frames differ.** `falcon_draws()` is in SSB by default, but `prior.forward(...)` returns the training frame.
  Convert with `coordinates.to_ssb(z, run.frame)` before calling the likelihood.
- **N-source draws are not joint.** falcon samples each node from its own marginal posterior, so a row combines
  independent draws of the node marginals. Use the Gibbs output for the joint posterior.
- **phi0 and psi are prior draws.** falcon marginalises them, so these columns carry no information.
- **`flows()` is expensive and not cached.** It loads every checkpoint and runs the tokenizer and embedding: call
  it once.
- **`DEV` is fixed at import.** Set `CUDA_VISIBLE_DEVICES=` before importing `run` to force the CPU.
