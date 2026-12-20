# `gibbs.py`

The sampling stage of the multi-source pipelines (stage 3 in `scripts/pipeline.sh`, for 2 or 3 sources). It draws
from the joint posterior of the 9 N free parameters of N overlapping sources by Gibbs block sampling: each block is
one source, updated by an independence-SIR (i-SIR) move whose proposal is a single-source "block flow" conditioned on
the residual data. This is the final inference method for N > 1. falcon itself is not retrained; the block flows are
trained here from simulations around falcon's posterior.

Its `draws.npz` and `result.json` are read by [`reconstruction.py`](reconstruction.md) and
[`plot.py`](plot.md) `compare`.

## How it is used

```bash
python src/gibbs.py --run-dir RUNDIR [--out DIR] [--chains 512] [--K 8] [--sweeps 120] [--burn 20]
                    [--refresh 10] [--ll-gap 1000] [--seed 20261209] [--reuse-flows DIR] [--smoke]
python src/gibbs.py --rediagnose RUNDIR/gibbs        # recompute the MCMC diagnostics of an existing output
```

| flag | default | meaning |
|---|---|---|
| `--chains` | 512 | parallel chains |
| `--K` | 8 | candidates per i-SIR update (K - 1 fresh flow draws + the current state) |
| `--sweeps`, `--burn` | 120, 20 | Gibbs sweeps (each updates every source once) and burn-in sweeps |
| `--refresh` | 10 | burn-in sweeps in which the current state is left out of the candidates (capped at `--burn`) |
| `--ll-gap` | 1000 | likelihood floor and trapped-chain threshold (below) |
| `--reuse-flows` | none | folder with `block_<k>.pt` files to load rather than train |
| `--n-sims`, `--train-steps`, `--train-minutes` | 1 000 000, 400 000, 20 | block-flow simulations and training budget per source |
| `--smoke` | off | plumbing test: small block flows, ≤ 32 chains, K ≤ 4, ≤ 4 sweeps, burn-in 1; output `gibbs_smoke/` |

`--grid` (5760, the (phi0, psi) grid per axis) and `--ode-steps` (64, RK4 steps of the flows) rarely need changing.
The pipeline runs `gibbs.py --run-dir "$RUNDIR" --out "$RUNDIR/gibbs" ${GIBBS_ARGS}`; a failure stops it.

## How it works

**Target.** The prior is N independent copies of the single-source prior (t_c uniform), restricted to
t_c1 ≤ … ≤ t_cN. This is the prior of the falcon run (absolute t_c per source with falcon's `OrderedTc`
constraint) up to a constant. Every block lives in its own standard-normal latent u_k (9 dimensions), so the prior
density is N(u; 0, I). The likelihood is that of [`likelihood.py`](likelihood.md); each source's (phi0, psi) is an
auxiliary variable, uniform on the grid. A state outside the SSB prior box or out of t_c order has zero weight.

**1. Block flows** (`block_flows`). One flow per source:

- the proposal: qcflat draws of falcon's node flows ([`flows.py`](flows.md) `qcflat_proposal`), 1 000 000 by default;
- one-source simulations d = s(θ_k) + noise for source k only ([`simulator.py`](simulator.md) `simulate_dataset`),
  compressed to a 64-component SVD summary;
- a fresh 512 × 6 flow q_k(u_k | d) trained on them (the refinement recipe of [`refine.py`](refine.md), with
  400 000 steps or 20 min).

q_k is the single-source posterior of "one signal plus noise", amortised over d. Given the other sources, the
conditional posterior of source k is exactly such a posterior for the residual r_k = x − Σ_{j≠k} h_j.

**2. Initial states.** `--chains` of falcon's posterior draws, keeping only draws inside the box and in t_c order.
Each source's (phi0, psi) is then drawn from its grid conditional given the sources before it.

**3. Sweeps.** For each sweep and each source k in turn, for all chains in parallel:

1. Residual r_k = x − Σ_{j≠k} h_j, where h_j is source j's whitened signal at its current parameters and angles.
2. Candidates: the current u_k plus K − 1 fresh draws of q_k(· | r_k). log q_k of all K is computed by reverse ODE
   integration, so the current and fresh candidates are treated alike.
3. Weights: w = L(r_k | θ_k) N(u_k; 0, I) / q_k(u_k | r_k), with L marginalised over the (phi0, psi) grid; zero
   outside the box or the t_c order.
4. Likelihood floor: a candidate whose log L is more than `--ll-gap` below the best of its K gets weight 0. This
   stops a chain from sticking to a state far outside the flow's support, where a tiny q gives a huge weight.
5. One candidate is chosen with probability ∝ w. This i-SIR kernel leaves the conditional invariant for any
   proposal; the flow only sets the efficiency.
6. (phi0_k, psi_k) is drawn exactly from its grid conditional, and h_k is updated.

During the first `--refresh` sweeps the current state is not a candidate (plain SIR among the fresh draws), which
pulls chains started in the tails into the bulk. This is part of the burn-in.

**Trapped chains.** A chain whose joint log L lies more than max(`--ll-gap`, 10 MAD) below the median chain is
trapped. At the end of the burn-in, trapped chains are restarted from random healthy chains; chains trapped later
are dropped from the samples and diagnostics. Both counts are reported.

**Diagnostics.**

- Block IS ESS: for each source, the importance-sampling efficiency of q_k at the final residual of a few healthy
  chains (2000 draws each). It measures the quality of the proposal, not the final efficiency.
- i-SIR acceptance: the fraction of post-burn-in updates in which a fresh candidate replaced the current state.
- MCMC ESS (Vehtari et al. 2021, via arviz): per parameter the minimum of bulk and tail ESS, and the rank-normalised
  split R-hat. The **joint MCMC ESS** is the minimum over all 9 N parameters: the final efficiency of the
  multi-source pipeline. τ = samples / ESS.

## Outputs

In `<run>/gibbs/` (or `--out`):

| file | content |
|---|---|
| `block_<k>.pt` | the trained block flow of source k, with its SVD basis and summary |
| `draws.npz` | `samples` (post-burn-in states, SSB, 9 N free columns), `z_ssb` (the same in the 11 N layout), `chain` (all sweeps × chains), `parameter_names`, `acceptance`, `joint_logl`, `kept_chains`, `burn_in` |
| `result.json` | settings, block IS ESS, acceptance, per-parameter ESS / τ / R-hat, joint MCMC ESS, trapped-chain counts, timings |
| `summary.txt` | the short text summary (also printed by the pipeline) |

On a rerun, existing `block_<k>.pt` files (in `--reuse-flows`, else in the output folder) are loaded; only missing
flows are trained. The chains and diagnostics are always recomputed.

## Main classes and functions

- `gibbs(run_dir, out=None, *, chains, K, sweeps, burn, refresh, grid, ode_steps, seed, ...)`: the whole stage;
  returns the output folder.
- `block_flows(run, prior, cfg, seed, out, reuse=None)`: loads or trains the N block flows.
- `block_recipe(smoke=False, n_sims=None, steps=None, minutes=None)`: the block-flow recipe.
- `chain_diagnostics(post, names)`: Vehtari ESS, τ and R-hat per parameter, and the joint MCMC ESS.
- `rediagnose(gdir)`: recomputes the diagnostics of an existing `draws.npz` into `result.json` and `summary.txt`.

## Pitfalls

- **`--refresh` is capped at `--burn`**, and `--burn` must be smaller than `--sweeps`.
- **Changing the block recipe does not retrain.** Existing `block_<k>.pt` files are loaded; delete them to retrain.
  Flows from `--reuse-flows` are not checked against the current data set.
- **phi0 and psi are not stored.** Their columns in `z_ssb` are 0; `reconstruction.py` redraws them.
- **`samples` is sweep-major** (all kept chains of one sweep, then the next sweep). Use `chain` for per-chain series.
- **The t_c order is checked on the training-frame t_c**, the box on SSB values.
