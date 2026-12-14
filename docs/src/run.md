# `run.py`

The reader of a finished falcon run directory. Every stage after training starts from `Run(run_dir)`:
`refine.py` (stage 2, one source), `gibbs.py` (stage 3), `reconstruction.py` (stage 4) and `plot.py`. A `Run` gives
the run's structure (estimator nodes, number of sources, training frame), its prior as the map between the flows'
latent and z, the prior box, the observation, falcon's posterior draws, and the trained conditional flows
together with the embedded observation. [`flows.py`](flows.md) takes the device constant `DEV` from here. The
module imports `config` (`estimator_nodes`, `frame_of`), `coordinates` (`chain_to_joint`, `to_ssb`, `TC_RANGE`,
`TC_COL`) and `priors` (`from_spec`, `bounds_of`, `ChainPrior`). It imports `falcon` and `omegaconf` lazily.

## Usage

```python
from run import Run, DEV

run = Run("output/<run>")
run.nodes, run.n_sources, run.frame       # ['z1', 'z2'], 2, 'lframe'
run.prior                                 # falcon Product (1 source) or priors.ChainPrior (N sources)
run.bounds                                # (11 N, 2) prior box
run.x_obs                                 # (2, 8640) float64 observation
z = run.falcon_draws()                    # (5000, 11 N) falcon posterior draws, SSB frame
z_train = run.falcon_draws(ssb=False)     # the same in the training frame
flow_c, flow_m, s_obs = run.flows()[0]    # node 1: conditional flow, marginal flow, embedded observation (1, C)
s, noise, truth = run.scenario()          # multi-source data sets only; None otherwise
```

There is no command line.

## Inputs and outputs

### The run directory

`scripts/pipeline.sh` creates the run directory and falcon fills it (`python -m falcon.cli launch ... -o <run>`).
The later stages add their own subfolders. `Run` reads only the entries marked "read":

```
<run>/
  config.yml                 read: falcon's resolved config (preferred)
  config_frozen.yml          read if config.yml is absent: the derived training config (stage 0, config.py)
  graph/
    z/  or  z1/ .. zN/       one folder per estimator node
      best_state.npz         read (via falcon.load_posterior): the best checkpoint of the node's estimator
      training_history.npz, metrics/, train/, output.log    falcon's logs (not read)
    s/ x/ tokens/ driver/ dataset/                          logs of the simulator nodes and the driver (not read)
  samples/posterior/
    000000.npz .. 004999.npz read: falcon's posterior readout, one draw per file;
                             keys = node names, each value (11,) float64 in the training frame
                             (node k > 1: column 5 holds v_k, not t_ck)
  refine/ | gibbs/ | plots/ | recon.npz | compare_<N>src.png      written by the later stages
```

The observation is not stored in the run. `Run` finds it from the config entry `graph.x.observed` (e.g.
`./data/three_source_ovl/x_obs.npy`), resolved against the run directory, the repository root and the current
directory, in that order. `scenario()` also reads `components.npz` from the same folder (`s (N, 2, 8640)`,
`noise (2, 8640)`, `z_true (11 N,)`; see [data.md](../data.md)); `data.py` writes it for every data set.

### Config entries used

| entry | used for |
|---|---|
| `graph.<node>.estimator` (present) | which nodes are estimator nodes (`config.estimator_nodes`) |
| `graph.<node>.simulator` | the node prior (`priors.from_spec`) and its box (`priors.bounds_of`) |
| `graph.s.simulator._target_` | the training frame (`config.frame_of`) |
| `graph.s.simulator.signal_padding` | `signal_padding` (default 1) |
| `graph.s.simulator.tc_range` | `tc_range` (default `coordinates.TC_RANGE`) |
| `graph.x.observed` | the observation path |
| `graph.tokens.simulator` | the tokenizer that embeds the observation for the flows (if the node exists) |

### Outputs

Shapes, frames and dtypes are given with each attribute in the API reference. As a rule: `falcon_draws` and
`bounds` use the joint `(…, 11 N)` layout with absolute merger times, `x_obs` is float64, and the flows and
`s_obs` live on the requested torch device.

## How it works

1. `__init__` loads `config.yml` (or `config_frozen.yml`) with OmegaConf, sets `run_dir` to the absolute run
   directory (falcon configs interpolate `${run_dir}`), and resolves the config into a plain dict `self.config`.
   `self.graph` is its `graph` section.
2. **Structure.** The estimator nodes are the graph entries with an `estimator` key, sorted by `(len(name), name)`,
   so `z1, z2, ..., z10` come in source order. The frame is read from the clean-signal target
   (`simulator.CleanSignalLframe` / `CleanSignalChainLframe` -> `lframe`; `CleanSignal` / `CleanSignalChain` ->
   `ssb`).
3. **Prior.** Each node's prior is instantiated from its config entry. One source: the node prior itself (a falcon
   `Product`). N sources: `priors.ChainPrior(node_priors, tc_range)`, whose latent is `[u_1 | ... | u_N]` and whose
   output is the joint z with ordered absolute t_c (see [`priors.py`](priors.md)).
4. **Box.** `bounds` stacks `bounds_of` of every node. For nodes k > 1 the column-5 range `[0, 1]` (of `v_k`) is
   replaced by `tc_range`, so the box applies to the joint layout. The refinement and the Gibbs sampler apply this
   box to SSB z (`likelihood.outside_box`). The numbers are the same in both frames, but the L-frame prior maps
   slightly past the box in SSB, and those rows get zero weight.
5. **falcon's draws.** For every node, the draws from all `samples/posterior/*.npz` (sorted by name) are stacked to
   `(rows, 11)`. N sources: `coordinates.chain_to_joint` turns them into the joint z. Then `coordinates.to_ssb`
   converts to SSB, unless `ssb=False`. falcon samples each node from its own marginal posterior, so for N sources
   a row is a draw from the product of the node marginals, not from the joint posterior.
6. **Flows.** `falcon.load_posterior(<run>/graph/<node>, device, import_dirs=[src])` rebuilds each node's estimator
   from its checkpoint. The observation is embedded once per node with the estimator's conditional embedding,
   `model._summary("conditional", {"x": x, "tokens": tokens})`, where `tokens` are the observation's chirp tokens
   computed with the run's own tokenizer config. `flows()` returns the EMA conditional flow `model._flow_c`, the EMA
   marginal flow `model._flow_m`, both in eval mode, and `s_obs`.

## API reference

### Module constants

- `REPO`: the repository root (`Path(__file__).resolve().parents[1]`).
- `SRC`: `REPO / "src"`, passed to falcon as an import directory.
- `DEV`: `"cuda"` if `torch.cuda.is_available()` at import time, else `"cpu"`. `flows.py`, `refine.py`, `gibbs.py`
  and `reconstruction.py` use it.

### `build(spec: dict, **extra)`

Instantiates a `_target_` config entry: imports the module part of `_target_` (from `src/` or an installed
package; `src/` must be on `sys.path`), and calls the class with the remaining keys, updated by `extra`. Used for the
tokenizer.

### `load_array(spec: str, run_dir=None) -> np.ndarray`

Loads an observation path as written in a config: `'file.npy'`, `'file.npz'` (first array), or
`"file.npz['key']"`. Relative paths are tried against `run_dir`, `REPO` and the CWD, in that order. Absolute paths
are tried as they are. `np.load(..., allow_pickle=False)`. Raises `FileNotFoundError` listing the paths tried.

### `class Run`

```python
Run(run_dir)
```

Raises `FileNotFoundError` if the directory has neither `config.yml` nor `config_frozen.yml`.

Attributes set in `__init__`: `dir` (resolved `Path`), `config` (resolved dict), `graph` (`config["graph"]`).

Properties:

- `nodes -> list[str]`: estimator node names in source order, `['z']` or `['z1', ..., 'zN']`.
- `n_sources -> int`: `len(nodes)`.
- `frame -> str`: `'lframe'` or `'ssb'`. Raises `ValueError` if `graph.s.simulator._target_` is not one of the four
  clean-signal classes of `simulator.py`.
- `signal_padding -> int`: from the `s` node, default 1. Pass it to `MarginalLogL` and `simulate_dataset`.
- `tc_range -> tuple`: from the `s` node, default `coordinates.TC_RANGE`, in Julian years.
- `observed_path -> Path`: the observation file (the part of `graph.x.observed` before any `['key']`), resolved
  against the run dir, `REPO` and the CWD. If none exists, it returns the unresolved path.

Cached properties (computed once per `Run`):

- `prior`: falcon `Product` (one source) or `priors.ChainPrior` (N sources). Use
  `prior.forward(u, mode="standard_normal")` for latent -> training-frame z, and `inverse` for the reverse. phi0 and
  psi are filled with random prior draws by `forward`.
- `bounds -> ndarray (11 N, 2)`: the prior box of the joint z, column 5 of every source = its t_c range.
- `x_obs -> ndarray (2, 8640)` float64: the observation.

Methods:

- `scenario() -> (s (N, 2, T), noise (2, T), z_true (11 N,)) | None`: the components of a simulated observation from
  `components.npz` next to the observation, float64; `None` if that file does not exist (e.g. Radler without the
  LDC noiseless file, or an observation from elsewhere).
- `tokens() -> ndarray (1, n_tokens, 13)` float32: the chirp tokens of `x_obs`, from a fresh instance of
  `graph.tokens.simulator` (`n_tokens = 320` in the configs).
- `falcon_draws(ssb=True) -> ndarray (rows, 11 N)` float64: falcon's posterior draws, joint layout, SSB (or the
  training frame with `ssb=False`). Raises `FileNotFoundError` if `samples/posterior/*.npz` is empty. phi0 and psi
  in these draws are prior draws (falcon marginalises them).
- `posterior(node, device=DEV)`: `falcon.load_posterior` of one node (a falcon `Posterior`. `.model` is the
  estimator).
- `flows(device=DEV) -> list[(flow_c, flow_m, s_obs)]`: per estimator node, the conditional and marginal falcon
  `WhitenedFlow`s (eval mode, on `device`) and the embedded observation `s_obs`, `(1, C)` float32 on `device`.
  `refine.py` and `gibbs.py` pass this list to `flows.qcflat_proposal`. `refine.py` also uses `flow_c` and `s_obs`
  directly for the falcon-flow NIS.

## Constants, seeds and environment variables

- Constants: `REPO`, `SRC`, `DEV` (above).
- No seeds. Nothing in this module draws random numbers, except `prior.forward`, which fills phi0 and psi from
  torch's global RNG.
- No environment variables. `DEV` follows `CUDA_VISIBLE_DEVICES` through `torch.cuda.is_available()` at import.

## Pitfalls

- **Frames.** `falcon_draws()` is SSB by default, but `prior.forward(...)` returns the **training frame** (L-frame
  by default). Convert with `coordinates.to_ssb(z, run.frame)` before calling the likelihood. `gibbs.py` uses
  `falcon_draws(ssb=False)` because it maps the draws back into a latent.
- **Draws of N sources are not joint.** Each saved row combines independent draws of the node marginals. Use the
  Gibbs output for the joint posterior.
- **Working directory.** Relative observation paths are resolved against the run directory, the repository root and
  the CWD. falcon itself resolves `./src` and `./data` against the CWD, which is why the pipeline runs from the
  repository root.
- **Private falcon attributes.** `flows()` relies on `model._summary`, `model._flow_c` and `model._flow_m` of the
  falcon estimator. A falcon version that renames them breaks this method.
- **Old runs.** `priors.from_spec` maps the old `ordered_prior.*` targets, but `frame` only knows the current
  `simulator.*` clean-signal targets. A run whose `s` node uses another module raises in `frame`.
- **Cost.** `flows()` loads every node's checkpoint and runs the tokenizer and the embedding. Call it once and keep
  the result. `posterior` and `flows` are not cached.
- **`DEV` is fixed at import.** Set `CUDA_VISIBLE_DEVICES` before importing `run` (or anything that imports it) to
  force the CPU.
