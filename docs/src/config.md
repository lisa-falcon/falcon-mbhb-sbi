# `config.py`

Stage 0 of every pipeline. It reads a source config (`config_1src.yml`, `config_2src.yml` or `config_3src.yml`) and
writes the training config that falcon runs. The model and its settings stay those of the source; `config.py` only
fills in the frame, the fast estimator classes, the Ray layout and, for an injection, the observation and noise seed.

## How it is used

```bash
python src/config.py SRC.yml DST.yml [--observed PATH] [--noise-seed N]
```

`scripts/pipeline.sh` runs `src/config.py "$CONFIG" <run>/config_frozen.yml` and passes the options through the
environment. The script prints one line listing the changes. The written file starts with a two-line comment: the source path with the
first 16 hex digits of its SHA-256, and the list of changes. The source's comments are not copied.

Options come from the command line or the environment:

| variable | default | effect |
|---|---|---|
| `FRAME` | the config's `frame`, else `lframe` | training frame, `lframe` or `ssb` |
| `SIM_ACTORS` | the config's `sim_actors`, else 2 | Ray actors of the nodes `s` and `tokens` |
| `OBSERVED` (`--observed`) | none | sets `graph.x.observed` |
| `NOISE_SEED` (`--noise-seed`) | none | sets `graph.x.simulator.seed` |
| `FAST_GRAPH` | 1 | `cuda_graph`: training step as a CUDA graph |
| `FAST_EMBED_BF16` | 0 | `embed_bf16`: transformer in bf16 |
| `FAST_LADDER_EXACT` | 0 | `ladder_exact_divergence` |
| `FAST_COMPILE_EMBED`, `FAST_COMPILE_MODE` | 1, `reduce-overhead` | `torch.compile` of the transformer embedding |
| `FAST_LADDER` | 1 | region-ladder options `propose_current`, `reuse_mout_draws`, `ess_bail_factor`, `ess_bail_min_draws` |
| `FROZEN_PATIENCE` | 5 | `frozen_patience_rounds`; 0 = not written |

See [`model.py`](model.md) for what the estimator options do. The injection pipeline sets `OBSERVED` and
`NOISE_SEED` per injection ([data.md](../data.md)).

From Python:

```python
import yaml, config
cfg = yaml.safe_load(open("config_2src.yml"))
train_cfg, changes = config.derive(cfg, frame="ssb", sim_actors=2)   # cfg is not modified
config.estimator_nodes(train_cfg["graph"])                           # ['z1', 'z2']
```

## How it works

`derive` works on a copy of the config, in this order:

1. **Frame.** Sets `graph.s.simulator._target_` to the clean-signal class of the frame
   ([`simulator.py`](simulator.md)): `CleanSignalLframe` / `CleanSignal` for one source, `CleanSignalChainLframe` /
   `CleanSignalChain` for N sources.
2. **t_c labelling** (N sources). Checks that `graph.s.simulator.tc_param` is `absolute` (the default) and that
   the top-level `constraint: {_target_: priors.OrderedTc, nodes: [z1, ..., zN]}` covers exactly the estimator
   nodes. Raises `ValueError` otherwise (`check_tc_labelling`; `run.Run` runs the same check).
3. **Fast estimator.** Every estimator node becomes `model.FastFlowMatching` with the `FAST_*` options above, and
   the one `DynamicSVD` in its embedding becomes `model.FastDynamicSVD`.
4. **Simulator actors.** With `SIM_ACTORS = k > 1`, the nodes `s` and `tokens` get `num_actors: k` and their GPU
   share is split among the actors. `x` keeps one actor, because its noise comes from one seeded stream.
5. **Observation and training-noise seed**, if given.
6. **Ray dashboard off** (`ray.init.include_dashboard: false`), unless the config sets it.

## Main classes and functions

- `derive(cfg, *, frame=None, sim_actors=None, observed=None, noise_seed=None, **fast)`: returns
  `(training config, list of changes)`. `fast` are the options of `fast_estimator`.
- `estimator_nodes(graph)`: the estimator node names in source order, `['z']` or `['z1', ..., 'zN']`.
- `frame_of(target)`: `'lframe'` or `'ssb'` of a clean-signal class name.
- `check_tc_labelling(cfg)`, `apply_frame(cfg, frame)`, `fast_estimator(est, ...)`: steps 2, 1 and 3.

`pipeline.sh` uses `estimator_nodes` to count the sources, and [`run.py`](run.md) uses `estimator_nodes` and
`frame_of` to read a finished run.

## Pitfalls

- **Derive from the source config.** An already derived config keeps the keys it has.
- **Flags are permissive.** Every value other than `0`, empty, `false`, `False` or `no` counts as true, so
  `FAST_GRAPH=off` turns the graph on.
- **Switching an option off does not delete its key.** `FAST_LADDER=0` and `FROZEN_PATIENCE=0` only skip writing
  their keys.
- **`OVERRIDES` are applied later.** `pipeline.sh` passes its `OVERRIDES` (for example from `LOCAL_12GB=1` or
  `LAYOUT=2gpu`) to falcon on top of `config_frozen.yml`. falcon's resolved `<run>/config.yml` holds the final
  values.
- **Each estimator embedding needs exactly one `DynamicSVD`**, and `graph.s.simulator` must be one of the four
  clean-signal classes; otherwise `config.py` raises `ValueError`.
