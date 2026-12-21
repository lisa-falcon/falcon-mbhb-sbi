# `model.py`

The estimator that falcon trains in stage 1:

- `FastFlowMatching`, a subclass of falcon's `FlowMatching` estimator (a conditional and a marginal flow trained by
  flow matching, with a learned embedding of the data);
- `FastDynamicSVD`, a subclass of falcon's `DynamicSVD` embedding (a streaming PCA basis of the clean signals, with
  a Wiener gain).

Both compute falcon's model; this module makes their training step fast on a GPU. `flows.py` reuses `GraphStep` and
the EMA helpers to train the refinement and Gibbs block flows.

## How it is used

[`config.py`](config.md) writes these classes into the training config `<run>/config_frozen.yml`:

```yaml
graph:
  z:
    estimator:
      _target_: model.FastFlowMatching
      cuda_graph: true
      compile_embedding: true
      ...
      embedding:
        _input_:
          - ...                                  # transformer on the chirp tokens
          - _target_: model.FastDynamicSVD
```

falcon's Ray actors import them from `./src`. Reading a finished run (`run.Run`) also needs `src/` on the import
path, because the saved run names these classes.

## How it works

**`FastFlowMatching`** keeps falcon's loss, region ladder and posterior readout. Its training step:

- uses a fused CUDA AdamW and updates the EMA copies of the networks with a few `torch._foreach` kernels;
- once the embedding is frozen for the round, runs the whole optimisation step of both flows as one CUDA graph
  (`GraphStep`), replayed every step;
- keeps the per-sample caches and the step losses on the device, so a step never waits for the GPU;
- logs epoch means only (`log_every_steps: 0`).

**`FastDynamicSVD`** updates its basis from the eigendecomposition of the small Gram matrix `U Uᵀ` in float64
(576 × 576 for one source), which gives the top singular vectors of the 576 × 17280 data block `U`. The signs of the
basis vectors are aligned from one update to the next, so the basis changes smoothly.

## Options

`config.py` sets them from the `FAST_*` environment variables ([scripts.md](../scripts.md#variables)).

| option | in the pipeline | effect |
|---|---|---|
| `cuda_graph` | on | CUDA graph of the training step (eager on CPU or with `lr_decay_factor < 1`) |
| `compile_embedding`, `compile_mode` | on, `reduce-overhead` | `torch.compile` of the transformer embedding |
| `embed_bf16` | off (on for 3 sources with `LOCAL_12GB=1`) | the transformer in bf16 |
| `ladder_exact_divergence` | off | exact divergence in the region ladder instead of Hutchinson probes |
| `fused_optimizer` | on | fused AdamW |
| `fast_divergence` | off | forward-mode exact divergence for density evaluations |
| `svd_ema_copy` | off | the EMA embedding copies the SVD basis rather than averaging it |
| `log_every_steps` | 0 | per-step metrics every N steps (0 = epoch means only) |
| `graph_embedding` | off | CUDA graphs of the transformer; must stay off (crashes on H100 / torch 2.5.1) |

`compile_embedding`, `embed_bf16`, `ladder_exact_divergence` and `svd_ema_copy` change the numbers slightly
(different random stream or precision); the others do not.

## Main classes and functions

- `FastFlowMatching(**options, **falcon_options)`
- `FastDynamicSVD(n_components, buffer_size, momentum, wiener, fit_on_signal, gram_dtype="float64")`
- `GraphStep(body, enabled=True, warmup=3)`: runs `body` 3 times eagerly, then captures it as a CUDA graph and
  replays it; runs eagerly if the capture fails.
- `fast_ema_update(ema, model, decay)`, `_ema_pairs(ema, model)`: the EMA update.

## Pitfalls

- **`GraphStep` outputs are overwritten** by the next replay: clone them if you keep them.
- **Inside a captured step, update tensors in place.** Replacing a parameter or optimiser tensor makes the graph
  read stale memory without an error.
- **Use the tested falcon** (falcon-sbi 0.6.0a2, README): the training config uses its region-ladder options.
