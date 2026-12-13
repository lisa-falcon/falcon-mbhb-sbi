# `config.py`

`config.py` is stage 0 of every pipeline. It reads one of the source configs (`config_1src.yml`, `config_2src.yml`,
`config_3src.yml`) and writes the training config that falcon actually runs. The model and its settings stay those
of the source. The script sets:

- the frame of the clean-signal simulator;
- the fast estimator classes of [`model.py`](model.md) and their round-loop options;
- the number of Ray actors of the deterministic simulator nodes;
- optionally, the observation and the training-noise seed (the injection pipeline uses these).

`scripts/pipeline.sh` calls it as `src/config.py "$CONFIG" "$OUTPUT_BASE/configs/$TAG.yml"` and copies the result to
`<run>/config_frozen.yml`. The script also uses `config.estimator_nodes` to count the sources of a config, and
`run.py` uses `estimator_nodes` and `frame_of` to read a finished run. The module imports only `yaml` and the
standard library, and nothing from this repository.

## Usage

```
python src/config.py SRC DST [--observed PATH] [--noise-seed N]
```

| argument | default (from argparse) | meaning |
|---|---|---|
| `src` | required | source config (YAML) |
| `dst` | required | path of the derived training config; overwritten |
| `--observed` | `os.environ.get("OBSERVED") or None` | sets `graph.x.observed` |
| `--noise-seed` | `int(os.environ["NOISE_SEED"])` if `NOISE_SEED` is set and non-empty, else `None` | sets `graph.x.simulator.seed` (type `int`) |

All other options come from environment variables (next sections). The script prints one line:
`training config DST: <change>; <change>; ...`.

```bash
# what the injection pipeline does for injection 13 (pipeline.sh also exports FAST_COMPILE_EMBED=1,
# FAST_COMPILE_MODE=reduce-overhead before calling config.py)
OBSERVED=data/injections/injection_013/x_obs.npy NOISE_SEED=<training_noise_seed> \
    python src/config.py config_1src.yml <run>/config_frozen.yml
FRAME=ssb SIM_ACTORS=1 python src/config.py config_3src.yml /tmp/3src_ssb.yml
```

From Python (`derive` does not touch its input):

```python
import yaml, config
cfg = yaml.safe_load(open("config_2src.yml"))
train_cfg, changes = config.derive(cfg, frame="lframe", sim_actors=2, compile_embedding=True,
                                   compile_mode="reduce-overhead")
config.estimator_nodes(train_cfg["graph"])                        # ['z1', 'z2']
config.frame_of(train_cfg["graph"]["s"]["simulator"]["_target_"])  # 'lframe'
```

## Inputs and outputs

- **Input.** A falcon YAML config with:
  - `graph.s.simulator._target_`, one of the four `simulator.py` clean-signal nodes;
  - one or more estimator nodes, each a `FlowMatching` (or already `FastFlowMatching`) whose embedding contains
    exactly one `DynamicSVD` (falcon's or `model.FastDynamicSVD`);
  - a node `x` with `simulator.seed` and `observed`.

  The optional top-level keys `frame` and `sim_actors` are read.
- **Output.** `DST`: a two-line comment header followed by the derived config, dumped with
  `yaml.safe_dump(sort_keys=False, default_flow_style=None, width=120)`.

  ```
  # Derived by src/config.py from <SRC as given> (sha256 <first 16 hex digits of the source text's SHA-256>).
  # Changes: <change>; <change>; ....
  ```

  The comments of the source are not carried over. Leaf mappings are written in flow style (`{a: 1, b: 2}`), and key
  order is preserved.

## How it works

`main` reads the source text, parses it with `yaml.safe_load`, and calls `derive` with options taken from the
command line and the environment. `derive(cfg, ...)` then works on a deep copy, in this order:

1. **Frame** (`apply_frame`). It takes the frame from the `frame` argument (env `FRAME`), else the config's
   top-level `frame`, else `"lframe"`, stripped and lower-cased. It must be `lframe` or `ssb`. It determines the
   family of the current `graph.s.simulator._target_` (single or chain), sets the target to that family's class for
   the frame, and writes the frame back to the top-level `frame`:

   | family | `lframe` | `ssb` |
   |---|---|---|
   | single (`config_1src.yml`) | `simulator.CleanSignalLframe` | `simulator.CleanSignal` |
   | chain (`config_2src.yml`, `config_3src.yml`) | `simulator.CleanSignalChainLframe` | `simulator.CleanSignalChain` |

   Change string: `frame <frame> (<target>)`.
2. **Estimators** (`estimator_nodes` + `fast_estimator`). For every graph node with a non-empty `estimator`, in
   source order (`z`, or `z1, z2, ...`), it does the following in place:
   - checks that `_target_` is `falcon.estimators.FlowMatching` or `model.FastFlowMatching`, and raises otherwise;
   - sets `_target_: model.FastFlowMatching`, `cuda_graph`, `embed_bf16`, `ladder_exact_divergence`,
     `svd_ema_copy: false`, `graph_embedding: false` and `compile_embedding`;
   - sets `compile_mode` only if `compile_embedding` is true;
   - with `fast_ladder`, sets `propose_current: true`, `reuse_mout_draws: true`, `ess_bail_factor: 0.5` and
     `ess_bail_min_draws: 262144`;
   - with a non-zero `frozen_patience`, sets `frozen_patience_rounds`;
   - walks the `embedding` tree, requires exactly one mapping whose `_target_` is `falcon.embeddings.DynamicSVD` or
     `model.FastDynamicSVD`, and sets it to `model.FastDynamicSVD`.

   Change string: `estimators (<nodes>) -> model.FastFlowMatching / FastDynamicSVD`.
3. **Simulator actors.** `k` is the `sim_actors` argument (env `SIM_ACTORS`), else the config's top-level
   `sim_actors`, else 2. It is written back to the top-level `sim_actors`. If `k > 1`, then for each of the nodes `s`
   and `tokens` that exist, it sets `num_actors: k` and divides `ray.num_sample_gpus` and `ray.num_gpus` (whichever
   are present) by `k`, rounded to 6 decimals. The GPU share of each node therefore stays the same in total. These
   are the nodes listed in `DETERMINISTIC_SIM_NODES`: their outputs depend on the inputs only. `x` keeps one actor,
   because its noise comes from one seeded stream. Change string: `s, tokens: <k> actors`, only when `k > 1`.
4. **Observation.** If `observed` is truthy, it sets `graph.x.observed = str(observed)`. Change: `observed <path>`.
5. **Training-noise seed.** If `noise_seed is not None`, it sets `graph.x.simulator.seed = int(noise_seed)`.
   Change: `training noise seed <n>`.
6. **Ray dashboard.** It sets `ray.init.include_dashboard: false` unless the source already has that key
   (`setdefault`). Change: `ray dashboard off`.

`derive` returns `(training config, list of change strings)`. `main` writes the header and the YAML, then prints
the changes.

### What the estimator options mean

| key written | value | meaning (see [`model.py`](model.md) and falcon's `FlowMatching` docstring) |
|---|---|---|
| `_target_` | `model.FastFlowMatching` | falcon's FlowMatching with less per-step overhead |
| `cuda_graph` | `FAST_GRAPH` | frozen-embedding training step as a CUDA graph |
| `embed_bf16` | `FAST_EMBED_BF16` | bf16 autocast of the transformer embedding (changes numerics) |
| `ladder_exact_divergence` | `FAST_LADDER_EXACT` | exact divergence in ladder/readout densities (changes numerics) |
| `svd_ema_copy` | `false` | EMA embedding averages the SVD basis element-wise, as falcon does |
| `graph_embedding` | `false` | CUDA graphs of the transformer embedding; crashes on H100, never enabled |
| `compile_embedding`, `compile_mode` | `FAST_COMPILE_EMBED`, `FAST_COMPILE_MODE` | `torch.compile` of the trained transformer embedding |
| `propose_current` | `true` (`FAST_LADDER`) | after a contraction, part of the outer region's proposal draws come from the current marginal flow (falcon `propose_current_frac`, default 0.5), weighted by the prior over the mixture |
| `reuse_mout_draws` | `true` (`FAST_LADDER`) | minting a region reuses the draws of the same round's mass-outside estimate |
| `ess_bail_factor`, `ess_bail_min_draws` | `0.5`, `262144` (`FAST_LADDER`) | minting stops adding draws once the ESS of the mass ratio, extrapolated to `v_max_draws`, stays below `0.5 * v_min_ess` (checked after 262144 draws) |
| `frozen_patience_rounds` | `FROZEN_PATIENCE` | falcon's `RoundTrainer` stops after this many rejected rounds in a row on unchanged data (a full buffer); `patience_rounds` applies as well |

### Before and after

`config_1src.yml` (excerpt, comments removed, mappings in the flow style in which `config.py` writes them):

```yaml
frame: lframe
sim_actors: 2
graph:
  z:
    estimator:
      _target_: falcon.estimators.FlowMatching
      ...
      embedding:
        _target_: embeddings.Concat
        _input_:
          - _target_: fuge.nn.TransformerEmbedding
            ...
          - _target_: falcon.embeddings.DynamicSVD
            n_components: 64
            ...
  s:
    simulator: {_target_: simulator.CleanSignalLframe, signal_padding: 1, chunk: 256}
    ray: {num_sample_gpus: 0.1, num_cpus: 1}
  x:
    simulator: {_target_: simulator.AddNoise, chunk: 256, seed: 0}
    observed: ./data/radler/x_obs_ours_1d.npy
  tokens:
    ray: {num_sample_gpus: 0.1, num_cpus: 1}
```

After `FAST_COMPILE_EMBED=1 FAST_COMPILE_MODE=reduce-overhead OBSERVED=data/injections/injection_013/x_obs.npy
NOISE_SEED=123 python src/config.py config_1src.yml DST` (the other variables unset):

```yaml
# Derived by src/config.py from config_1src.yml (sha256 3a61786b3cc8e4dc).
# Changes: frame lframe (simulator.CleanSignalLframe); estimators (z) -> model.FastFlowMatching / FastDynamicSVD; s, tokens: 2 actors; observed data/injections/injection_013/x_obs.npy; training noise seed 123.
frame: lframe
sim_actors: 2
graph:
  z:
    estimator:
      _target_: model.FastFlowMatching
      ...
      embedding:
        _target_: embeddings.Concat
        _input_:
        - _target_: fuge.nn.TransformerEmbedding
          ...
        - _target_: model.FastDynamicSVD
          n_components: 64
          ...
      cuda_graph: true
      embed_bf16: false
      ladder_exact_divergence: false
      svd_ema_copy: false
      graph_embedding: false
      compile_embedding: true
      compile_mode: reduce-overhead
      propose_current: true
      reuse_mout_draws: true
      ess_bail_factor: 0.5
      ess_bail_min_draws: 262144
      frozen_patience_rounds: 5
  s:
    simulator: {_target_: simulator.CleanSignalLframe, signal_padding: 1, chunk: 256}
    ray: {num_sample_gpus: 0.05, num_cpus: 1}
    num_actors: 2
  x:
    simulator: {_target_: simulator.AddNoise, chunk: 256, seed: 123}
    observed: data/injections/injection_013/x_obs.npy
  tokens:
    ray: {num_sample_gpus: 0.05, num_cpus: 1}
    num_actors: 2
sample:
  ...
ray:
  init: {include_dashboard: false}
```

Nothing else differs. The new estimator keys are appended after the existing ones. With `FRAME=ssb`, `s` would get
`simulator.CleanSignal`. For the multi-source configs every node `z1 .. zN` gets the same estimator changes.

## API reference

- `estimator_nodes(graph: dict) -> list`: the names of the nodes whose mapping has a truthy `estimator`, sorted by
  `(len(name), name)`. That gives `['z']`, or `['z1', 'z2', ..., 'z10']` in numeric order up to two digits. Raises
  `ValueError("no estimator node in the graph")` if there are none.
- `family_of(target: str) -> str`: `"single"` or `"chain"` for one of the four clean-signal targets; `ValueError`
  for any other target.
- `frame_of(target: str) -> str`: `"lframe"` or `"ssb"` of a clean-signal target. `run.Run.frame` uses it.
- `apply_frame(cfg: dict, frame=None) -> str`: step 1 above, in place; returns the change string. Raises
  `ValueError` for a frame other than `lframe` / `ssb`.
- `fast_estimator(est: dict, *, cuda_graph=True, embed_bf16=False, ladder_exact=False, compile_embedding=False,
  compile_mode="default", fast_ladder=True, frozen_patience=5) -> None`: step 2 for one estimator mapping, in place.
  Raises `ValueError` for a non-FlowMatching estimator, or when the embedding does not contain exactly one
  DynamicSVD.
- `derive(cfg: dict, *, frame=None, sim_actors=None, observed=None, noise_seed=None, **fast) -> tuple`: steps 1-6
  on a deep copy; `**fast` are the keyword arguments of `fast_estimator`. Returns `(config, changes)`.
- `main(argv=None)`: the command line. It reads the environment, calls `derive`, and writes and prints the result.
- `_walk(node, fn)`: calls `fn` on every mapping in a nested dict/list tree, depth first, parent before children.
- `_flag(name, default) -> bool`: an environment flag. It is false if the value (or `default` when unset) is one of
  `"0"`, `""`, `"false"`, `"False"`, `"no"`, and true otherwise.

Module constants: `FRAME_TARGETS` (the table in step 1), `SVD_TARGETS = ("falcon.embeddings.DynamicSVD",
"model.FastDynamicSVD")`, `DETERMINISTIC_SIM_NODES = ("s", "tokens")`, `FRAMES = ("lframe", "ssb")`.

## Constants, seeds and environment variables

`main` reads the following variables. The `config.py` default applies when the script is run by hand.
`scripts/pipeline.sh` exports two variables before calling it, and `LOCAL_12GB=1` sets three more:

| variable | parsed as | `config.py` default | `pipeline.sh` | effect |
|---|---|---|---|---|
| `FRAME` | string, empty = unset | config's `frame`, else `lframe` | passed through | training frame (step 1) |
| `SIM_ACTORS` | `int`, empty = unset | config's `sim_actors`, else 2 | `LOCAL_12GB=1`: 1 | actors of `s` and `tokens` (step 3) |
| `OBSERVED` | string, empty = unset | none | set by `submit_injections.sbatch` | `graph.x.observed` (`--observed` wins) |
| `NOISE_SEED` | `int`, empty = unset | none | set by `submit_injections.sbatch` from `meta.json` | `graph.x.simulator.seed` (`--noise-seed` wins) |
| `FAST_GRAPH` | `_flag` | `1` | `LOCAL_12GB=1` with 3 sources: 0 | `cuda_graph` |
| `FAST_EMBED_BF16` | `_flag` | `0` | `LOCAL_12GB=1` with 3 sources: 1 | `embed_bf16` |
| `FAST_LADDER_EXACT` | `_flag` | `0` | - | `ladder_exact_divergence` |
| `FAST_COMPILE_EMBED` | `_flag` | `1` | `1` | `compile_embedding` |
| `FAST_COMPILE_MODE` | string | `reduce-overhead` | `reduce-overhead` | `compile_mode` |
| `FAST_LADDER` | `_flag` | `1` | - | the four ladder options |
| `FROZEN_PATIENCE` | `int(value or 0)` | `5` | - | `frozen_patience_rounds`; 0 or empty = not written |

`config.py` sets no seeds. The training-noise seed it writes is falcon's: `graph.x.simulator.seed`, 0 in the source
configs. Each injection uses its own seed (see [data.md](../data.md)).

## Pitfalls

- **Deriving twice is harmless.** The GPU share of `s` and `tokens` is rescaled by `num_actors_before / k`. Deriving
  an already derived config therefore leaves the shares unchanged. Still, derive from the source config: an
  already-derived one keeps any `FAST_*` keys it has.
- **Flags are permissive.** `_flag` treats every value other than `0`, empty, `false`, `False` and `no` as true. So
  `FAST_GRAPH=off` or `FAST_GRAPH=FALSE` turn the graph on, and an empty `FAST_GRAPH=` turns it off.
- **Turning an option off does not delete a key.** `FAST_LADDER=0` and `FROZEN_PATIENCE=0` only skip writing their
  keys. If the source config (or an already derived one) contains them, they stay. The same applies to `compile_mode`
  when `FAST_COMPILE_EMBED=0`.
- **Same defaults as the pipeline.** Run by hand, `config.py` uses the pipeline's defaults (`FAST_COMPILE_EMBED=1`,
  `FAST_COMPILE_MODE=reduce-overhead`), so a config derived by hand equals the pipeline's.
- **`OVERRIDES` are not in the derived file.** The pipeline passes `OVERRIDES` (including the `LOCAL_12GB` and
  `LAYOUT=2gpu` ones) to `falcon.cli launch` on top of `config_frozen.yml`, so they override the derived values.
  `LAYOUT=2gpu`, for example, resets the GPU shares of `s` and `tokens`. falcon's resolved `<run>/config.yml` holds
  the final values, and `run.py` reads that file first.
- **`sim_actors <= 1` leaves the nodes alone.** Neither `num_actors` nor the GPU shares are touched, but the
  top-level `sim_actors` is still written. No validation rejects 0 or negative values.
- **`x` never gets extra actors.** Its noise stream has one seed, so two actors would produce identical noise.
  Do not add `x` to `DETERMINISTIC_SIM_NODES`.
- **The embedding must contain exactly one DynamicSVD per estimator.** A new embedding without an SVD, or with two,
  fails at stage 0 with `ValueError`.
- **New clean-signal simulators** must be added to `FRAME_TARGETS`, or `family_of` raises. `run.Run.frame` relies on
  the same table.
- **Comments are lost.** The derived YAML has no comments. Read the source config for the documentation of each
  setting.
