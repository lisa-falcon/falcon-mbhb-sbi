# `model.py`

`model.py` holds the estimator that falcon trains in stage 1: `FastFlowMatching` and `FastDynamicSVD`. They are
drop-in subclasses of falcon's `falcon.estimators.FlowMatching` and `falcon.embeddings.DynamicSVD`. They keep falcon's
mathematics, graph and settings, and remove overhead from the training step and from the streaming-SVD update. None
of the YAML configs names these classes. [`config.py`](config.md) writes them into the derived training config
(stage 0), and falcon's Ray actors import them from `./src` (`paths.imports`). The module also provides
`GraphStep`, which captures a complete optimisation step as a CUDA graph, and `_ema_pairs`. `flows.py` imports
both to train the refinement and Gibbs block flows. `run.py` loads the trained flows with `falcon.load_posterior(...,
import_dirs=[src])`, so `model.py` must also be importable when a finished run is read (stages 2-5). The only
module of this repository that it imports is `precision.py`, which switches TF32 off in every process that imports
`model.py`.

## Usage

`model.py` has no command line. The source configs name falcon's classes:

```yaml
graph:
  z:                                    # z1, z2, ... in config_2src.yml / config_3src.yml
    estimator:
      _target_: falcon.estimators.FlowMatching   # config.py swaps in model.FastFlowMatching
      ...
      embedding:
        _target_: embeddings.Concat
        _input_:
          - _target_: fuge.nn.TransformerEmbedding
            ...
          - _target_: falcon.embeddings.DynamicSVD   # config.py swaps in model.FastDynamicSVD
            n_components: 64
            ...
```

`config.fast_estimator` rewrites each estimator node to the following (shown with `scripts/pipeline.sh` defaults,
which turn on `FAST_COMPILE_EMBED=1` and `FAST_COMPILE_MODE=reduce-overhead`):

```yaml
      _target_: model.FastFlowMatching
      cuda_graph: true                 # FAST_GRAPH
      embed_bf16: false                # FAST_EMBED_BF16
      ladder_exact_divergence: false   # FAST_LADDER_EXACT
      svd_ema_copy: false
      graph_embedding: false
      compile_embedding: true          # FAST_COMPILE_EMBED
      compile_mode: reduce-overhead    # FAST_COMPILE_MODE (written only when compile_embedding is true)
      propose_current: true            # FAST_LADDER: falcon FlowMatching options, not model.py ones
      reuse_mout_draws: true
      ess_bail_factor: 0.5
      ess_bail_min_draws: 262144
      frozen_patience_rounds: 5        # FROZEN_PATIENCE: a falcon RoundConfig option
      ...
          - _target_: model.FastDynamicSVD
```

`fused_optimizer`, `fast_divergence` and `log_every_steps` are not written by `config.py`, so they keep their
defaults (`True`, `False`, `0`). Override any option on the falcon command line through the pipeline's `OVERRIDES`,
for example `OVERRIDES="graph.z.estimator.cuda_graph=false"`.

Python use outside falcon (`flows.train_flow` uses the same pattern):

```python
import torch
from model import GraphStep, _ema_pairs, FastDynamicSVD

opt = torch.optim.AdamW(net.parameters(), lr=3e-4, fused=True, capturable=True)   # capturable is required
pairs = _ema_pairs(ema_net, net)

def body(idx):                      # a complete step; reads only tensors whose storage persists
    opt.zero_grad(set_to_none=True)
    loss = loss_fn(net, W[idx])
    loss.backward()
    opt.step()
    with torch.no_grad():
        for dst, src in pairs:
            torch._foreach_mul_(dst, 0.995)
            torch._foreach_add_(dst, src, alpha=0.005)
    return (loss.detach(),)

step = GraphStep(body, enabled=True)   # 3 eager steps, then capture and replay
(loss,) = step(idx)                    # loss is overwritten by the next replay: clone it if you keep it

svd = FastDynamicSVD(n_components=64, buffer_size=512, momentum=0.02, fit_on_signal=True, wiener=True)
```

## Inputs and outputs

- **`FastFlowMatching`** has the same inputs and outputs as falcon's `FlowMatching`. Its inputs are the node's
  parameter samples (the `TransformedPrior` of the node, e.g. `falcon.priors.Product` or `priors.MinUniformProduct`)
  and the conditions named in `evidence` and `scaffolds` (`x`, `tokens`, `s`). It produces falcon's network state:
  the EMA conditional flow, the EMA marginal flow and the EMA embedding, saved under `<run>/graph/<node>/`. The state
  dict layout is falcon's, so a falcon run trained with `FastFlowMatching` loads like any other.
- **`train_step`** returns `{"loss": ..., "loss_aux": ...}`: the flow-matching losses of the conditional and the
  marginal flow. They are 0-d device tensors when falcon's `RoundConfig` has a `log_every_steps` field (it does on
  the tested falcon main, 8188f24), and Python floats otherwise.
- **`FastDynamicSVD`** takes `x` of shape (B, 2, 8640), flattened to (B, 17280), and the scaffold `s` of the same
  shape. It returns (B, `n_components`) coefficients. It has the same buffers (`components`, `eigenvalues`, `_R`,
  `_noise_var`) and state dict as `DynamicSVD`.
- **Log lines.** All log lines go through falcon's logger and start with `[fast]`. They report the switches in effect,
  CUDA graph capture, torch.compile setup and bf16 autocast, and any fallback to eager.

## How it works

### What `FastDynamicSVD` changes

falcon's `DynamicSVD` keeps a streaming PCA basis of the clean signals `s` (`fit_on_signal: true`). It projects the
noisy `x` on that basis with a Wiener gain `sqrt(L)/(L + sigma^2)`, and rotates the result with a Procrustes matrix
`R` so that the output coordinates stay stable from one update to the next. Every `buffer_size` rows it updates the
basis with momentum `a`:

```
U = [ sqrt(1-a) diag(sqrt(L_old)) V_old ;  sqrt(a/M) X ]        (k + M) x D
falcon:      torch.linalg.svd(U)  (float32)   ->  V_new = top-k rows of Vt,  L_new = S^2
fast:        G = U U^T  (float64, (k+M) x (k+M)),  G = P diag(S^2) P^T  (eigh)
             V_new = diag(1/S) P^T U  (top k),  L_new = S^2
then (both): R_new = Procrustes(R_old V_old, V_new)
```

The SVD of U and the eigendecomposition of its Gram matrix give the same right singular vectors, so the fast path is
exact up to rounding. For the configs, k + M is 64 + 512 = 576 (one source), 640 (two) or 704 (three), and D = 2 x 8640 =
17280. The fast path therefore replaces a float32 cuSOLVER SVD of a 576 x 17280 matrix with a float64 `eigh` of a
576 x 576 matrix and two GEMMs. The steps of `_svd_update`, in order:

1. The first fit (`components is None`) goes to `DynamicSVD._svd_update`. That fit is already an `eigh` of the
   (M x M) Gram matrix `X X^T / M`, in the input dtype.
2. Build U as above and cast it to `gram_dtype` (default `float64`).
3. `eigh(U U^T)`. Reverse the ascending eigenvalues, keep the top k, and clamp them at 0. S = sqrt(eigenvalues).
4. `V_new = (P^T U) / S`, with S clamped at the smallest positive float of its dtype.
5. **Sign alignment.** Flip every row of `V_new` whose overlap with the same row of the previous `components` is
   negative. Singular-vector signs are arbitrary in both methods. The output is invariant to them because the
   Procrustes rotation absorbs them, but the stored basis is not. Aligning signs makes the basis, and its
   exponential moving average in the EMA embedding, change smoothly.
6. Cast back to the input dtype. Then the Procrustes step: `C = (R_old V_old) V_new^T`, `U2, _, Wt = svd(C)`,
   `R = U2 Wt`. `components`, `eigenvalues` and `_R` are replaced.

`update`, `forward`, `reconstruct`, the noise-variance estimate and the Wiener gain are inherited unchanged.

### What `FastFlowMatching` changes

The model is falcon's `FlowMatching`. A conditional flow `q_c(u | s)` and a marginal flow `q_m(u)` are trained by
flow matching in the whitened latent frame, the embedding is trained jointly for the first `embedding_epochs` epochs
of each round and then frozen, and the evaluated networks are EMAs of the trained ones. `FastFlowMatching` keeps
the loss (`fm_loss_late`), the whitener, the region ladder and the readout. The differences:

| aspect | falcon `FlowMatching` | `FastFlowMatching` |
|---|---|---|
| optimiser | `torch.optim.AdamW` (foreach) | fused CUDA AdamW (`fused_optimizer`); `capturable=True` when a CUDA graph will be used |
| EMA of the velocity nets | `ema_update`: per step, rebuilds name dicts, one `mul_`/`add_` per tensor, then `copy_buffers` | the (ema, model) tensor pairs are grouped once by (device, dtype) (`_ema_pairs`), then two `torch._foreach_*` kernels per group |
| EMA of the embedding | `ema_update` | `fast_ema_update` (the same foreach kernels, then `copy_buffers(skip_float=True)`) |
| step after the embedding freezes | eager | the whole step of both flows (zero_grad, two losses, backward, two grad clips, AdamW, EMA) is one CUDA graph (`GraphStep`), replayed every step |
| loss returned to the trainer | `loss.item()` twice: two device-to-host syncs per step | device tensors (with falcon main), no sync; otherwise one `.tolist()` |
| per-sample caches | `RowCache` with a device-side "have" mask: `bool(missing.any())` syncs per step | `HostRowCache` with the mask on the host; the batch ids are copied to the device once per batch (pinned, non-blocking) |
| fuge's `_frozen` flag | `bool(self._is_frozen.item())`: a sync per forward | cached on the host once it is True (`cache_frozen_flags`) |
| per-step training log | `RoundConfig.log_every_steps` default 1 | the estimator attribute `log_every_steps = 0`: only epoch means are logged, so steps never wait for the GPU |
| step order | losses, then `zero_grad`, backward | `zero_grad` first (required for graph capture), then losses, backward. The result is the same |

Up to float rounding and the order of random draws, these changes leave the numerics unchanged. The options that do
change the numerics are all off by default: `embed_bf16`, `ladder_exact_divergence`, `svd_ema_copy` and
`compile_embedding` (dropout draws from a different random stream), plus `graph_embedding`, which must not be used.

### The lifecycle inside falcon

falcon drives the estimator through `RoundTrainer` (train actor) and `ModelSampler` (sample actor):

1. **`__init__`** stores the extra options, passes the rest to `FlowMatching.__init__`, and sets
   `_tensor_metrics = True` when falcon's `RoundConfig` has a field `log_every_steps`. A `RoundTrainer` with that
   field sums 0-d tensors on the device. Older trainers need floats.
2. **`setup`** calls falcon's `setup`, then replaces the two `RowCache`s with `HostRowCache`s and resets the fast
   state (`_frozen_step`, the EMA pairs, the transformer-graph state).
3. **`build`** calls falcon's `build`, which instantiates the embedding and the two `WhitenedFlow`s. It then swaps
   the class of fuge's adaptive token embedding so that its frozen flag is cached on the host, and with `embed_bf16`
   on CUDA it swaps every `TransformerEmbedding` to a bf16-autocast subclass. Class swaps keep the state dict.
   `_new_flow` builds `FastWhitenedFlow` instead of `WhitenedFlow` when `fast_divergence` is set. This also applies
   to the region flows that the ladder reloads.
4. **`_ensure_training`** runs once, in the train actor, from `on_train_start` or the first `train_step`. It calls
   falcon's version, which deep-copies the trained networks and builds a plain AdamW. On CUDA it then replaces that
   optimiser with a fused AdamW. The new optimiser is `capturable` when a graph will be used. That holds when
   `cuda_graph`, CUDA and `lr_decay_factor >= 1.0` all hold, because the graph keeps the learning rate it was
   captured with. It rebuilds the scheduler, precomputes the EMA pairs of both velocity nets, and wraps `_flow_step`
   in a `GraphStep`. Capture is disabled if the velocity nets ever acquire buffers that would need copying rather
   than averaging. With `compile_embedding`, CUDA and `embedding_epochs != 0`, it `torch.compile`s every
   `TransformerEmbedding` of the trained embedding. It logs one `[fast] ...` line with every switch.
5. **`train_step(batch)`**:
   - It takes the latent `u` from the row cache and whitens it once for each flow.
   - **Embedding epochs** (`_embedding_trains()`): it sets the trained embedding to train mode and runs it. With
     `graph_embedding` it first probes the input shape (see below). Then it runs `_flow_step` eagerly, applies
     `fast_ema_update` to the EMA embedding, optionally `copy_svd_state` (`svd_ema_copy`), and marks the cached
     summaries stale.
   - **Frozen embedding:** it takes the summaries `s` of the EMA embedding from the host-flagged row cache (computed
     once per sample while the EMA embedding does not move) and calls `self._frozen_step(w_c, w_m, s, zeros)`. The
     first 3 calls run eagerly on a side stream, the 4th captures the graph, and later calls replay it.
   - It returns clones of the losses, because the next replay overwrites the graph's static outputs, or floats.
6. Validation, the ladder, the proposal and the readout are falcon's. `_density_kw` forces the exact divergence
   everywhere when `ladder_exact_divergence` is set. Without it, the ladder and readout densities use `div_probes`
   Hutchinson probes and validation uses the exact trace, as in falcon.

The trained flows are the same for every round. falcon's `on_round_start` reloads them with `load_state_dict`,
which copies in place, so the captured graph stays valid across rounds. The whitener refit only changes the graph's
inputs `w_c`, `w_m`.

### Exact divergence in forward mode (`fast_divergence`, off)

falcon's exact divergence for the density ODE takes one vector-Jacobian product per latent dimension (D = 9).
`velocity_and_exact_divergence` instead carries the Jacobian `dv/dw` (n, D, hidden) alongside the activations through
the Linear/SiLU layers, at a cost of about D + 1 forward passes. Only a plain MLP qualifies (`layernorm: false`);
anything else falls back to falcon's autograd version. The class docstring notes that it is no faster on an H100,
which is why it is off. It agrees with falcon's version to rounding: on a small CPU check, the divergence matched to
6e-9 and the velocity exactly.

### CUDA graphs of the transformer embedding (`graph_embedding`, unusable)

During the embedding epochs, `_prepare_embedding_graph` registers a forward pre-hook on every `TransformerEmbedding`
at the first full-size batch. The hook records the module's input. `_finish_embedding_graph` then wraps each
recorded module in `GraphedForward` (`torch.cuda.make_graphed_callables`). `GraphedForward` uses the graphs only for
training-mode, grad-enabled calls whose input matches the captured shape, dtype and `requires_grad`. The class
docstring records why the option is unusable: on an H100 with torch 2.5.1 the capture fails inside the dropout
attention kernel and leaves the CUDA generator in capture state, so the process dies at the next dropout (job
29789407). `config.py` always writes `graph_embedding: false`. The option is also ignored when `embed_bf16` is set.

## API reference

### `class FastFlowMatching(FlowMatching)`

```python
FastFlowMatching(*, cuda_graph=True, fused_optimizer=True, fast_divergence=False, graph_embedding=False,
                 ladder_exact_divergence=False, embed_bf16=False, svd_ema_copy=False, log_every_steps=0,
                 compile_embedding=False, compile_mode="default", **kwargs)
```

All `**kwargs` are falcon `FlowMatching` options, with falcon's meanings and defaults: `max_epochs`, `lr`,
`embedding`, `batch_size`, `embedding_epochs`, the region-ladder options, `frozen_patience_rounds`,
`propose_current`, `reuse_mout_draws`, `ess_bail_factor`, `ess_bail_min_draws`, and so on. See falcon's docstring
and the comments in `config_1src.yml`. The added options:

| option | default | written by `config.py` | effect |
|---|---|---|---|
| `cuda_graph` | `True` | `FAST_GRAPH` (1) | capture the frozen-embedding step as a CUDA graph. Inactive (eager) on CPU or when `lr_decay_factor < 1.0` |
| `fused_optimizer` | `True` | no | fused CUDA AdamW (CUDA only) |
| `fast_divergence` | `False` | no | forward-mode exact divergence (`FastWhitenedFlow`) for all exact-divergence densities |
| `graph_embedding` | `False` | always `false` | CUDA graphs for the transformer's forward/backward in the embedding epochs. Crashes on H100 / torch 2.5.1; do not enable |
| `ladder_exact_divergence` | `False` | `FAST_LADDER_EXACT` (0) | exact divergence in the ladder and readout densities instead of `div_probes` Hutchinson probes. Changes numerics; equivalent to `div_probes: 0` |
| `embed_bf16` | `False` | `FAST_EMBED_BF16` (0) | the transformer half of the embedding (and its EMA copy) under bf16 autocast, output cast to float32 (CUDA only). Changes numerics. `LOCAL_12GB=1` turns it on for 3 sources |
| `svd_ema_copy` | `False` | always `false` | the EMA embedding copies the DynamicSVD basis of the trained one instead of averaging it element-wise. Changes numerics |
| `log_every_steps` | `0` | no | read by falcon's `RoundTrainer` as `RoundConfig.log_every_steps`: per-step metrics every N steps, 0 = epoch means only. Ignored by falcon versions without that field |
| `compile_embedding` | `False` | `FAST_COMPILE_EMBED` (0 in `config.py`, 1 in `pipeline.sh`) | `torch.compile` the trained `TransformerEmbedding`(s), fp32. Dropout draws a different random stream. Falls back to eager if setup or a compiled call fails |
| `compile_mode` | `"default"` | `FAST_COMPILE_MODE` (`default`; `reduce-overhead` in `pipeline.sh`) | torch.compile mode: `"default"`, `"max-autotune-no-cudagraphs"`, `"reduce-overhead"` |

Methods overridden from falcon (all called by falcon, not by user code):

- `setup(simulator_instance, theta_key=None, condition_keys=None)`: falcon's setup, plus host-flagged row caches and
  the fast state.
- `build(init_tree)`: falcon's build, plus `cache_frozen_flags`, and `autocast_transformers` when `embed_bf16` is set
  on CUDA.
- `_new_flow()`: returns a `FastWhitenedFlow` if `fast_divergence` is set, else a `WhitenedFlow`.
- `_density_kw(exact=False)`: falcon's, with `exact` forced by `ladder_exact_divergence`.
- `_ensure_training()`: see step 4 above.
- `_flow_step(w_c, w_m, s, zeros)`: one optimisation step of both flows for given summaries; returns
  `(loss_c, loss_m)` detached. This is the body that `GraphStep` captures.
- `train_step(batch)`: see step 5 above.
- `_embed_train(embedding, conditions)`: the trained embedding's forward. If a compiled transformer raises, it is
  uncompiled (`uncompile`), a warning is logged, and the forward is retried eagerly. Without compiled modules the
  exception propagates.
- `_prepare_embedding_graph(batch_len)`, `_finish_embedding_graph()`: the `graph_embedding` probe and capture. State
  `_emb_graph`: `None` (not tried), `"probing"`, `"done"`, `"off"`.
- `_ids_pair(batch)`: `(ids as int64 numpy, ids on the device)`, cached on the batch object as `_fast_ids`;
  `(None, None)` if the batch has no `_ids`.
- `_latent(batch)`, `_fixed_summary(batch)`: falcon's, through `HostRowCache`. `_fixed_summary` clears its cache
  when `_summary_stale` is set (falcon sets it in `import_state` / `restore`; `train_step` sets it after every
  embedding update).
- `_on_cuda` (property): `torch.device(self.device).type == "cuda"`.

### `class FastDynamicSVD(DynamicSVD)`

```python
FastDynamicSVD(*args, gram_dtype: str = "float64", **kwargs)
```

The arguments are `DynamicSVD`'s: `n_components`, `buffer_size` (default `4 * n_components`), `momentum`, `wiener`,
`whitener`, `fit_on_signal`. `gram_dtype` names a `torch` dtype for the Gram matrix and its `eigh`. It is not set
by `config.py`. Only `_svd_update()` is overridden (see "How it works"). The state dict layout is that of
`DynamicSVD`.

### `class GraphStep`

```python
GraphStep(body, enabled: bool = True, warmup: int = 3, name: str = "step")
step(*inputs) -> tuple of tensors
```

This class runs `body(*inputs)` eagerly for `warmup` calls on a side stream, as PyTorch's whole-network capture
recipe requires. These warm-up calls are real steps. On the next call it clones the inputs into static tensors,
synchronises, captures `body` in a `torch.cuda.CUDAGraph` (global capture mode), and replays the graph. Every later
call copies its inputs into the static tensors and replays. The contract on `body`:

- it must start with `optimizer.zero_grad(set_to_none=True)`;
- it must return a tuple of tensors;
- every other tensor it reads must keep its storage between calls (in-place updates or `load_state_dict`);
- the optimiser must be `capturable=True`.

If the capture raises, the step runs eagerly from then on: `enabled` becomes `False`, `error` holds the message,
and a warning is logged. A call whose input shape or dtype differs from the captured one runs eagerly once. The
graph is only active when `enabled` is true and CUDA is available. `captured` (property) says whether a graph exists.
The returned tensors are the graph's static outputs, which the next replay overwrites.

### `class FastWhitenedFlow(WhitenedFlow)`

`log_prob(u, s, steps=32, divergence="exact", n_probe=4, chunk=16384)` is falcon's `WhitenedFlow.log_prob` with
`cnf_logprob_fast` in place of `cnf_logprob`. It returns float64, with NaN mapped to `-inf`. The state dict is the
same.

### `class HostRowCache`

A per-sample row cache keyed by buffer sample id. The rows are on the device and the "have" flags in a numpy array.
- `get(ids_np, ids, compute)`: returns the rows for `ids`. `compute(missing)` receives a boolean device mask over the
  batch and must return the missing rows. Storage grows to `max(max id + 1, 2 x current size)`.
- `clear()`: marks every row missing and keeps the storage.

### Functions

- `fast_ema_update(ema, model, decay, copy_rest=True)` (no grad): sets `ema <- decay * ema + (1 - decay) * model`
  for the parameters and for the floating buffers of equal shape and dtype, with foreach kernels. With `copy_rest`
  it then copies the remaining buffers, creating those `ema` lacks (falcon's `copy_buffers(skip_float=True)`).
- `_ema_pairs(ema, model)`: a list of `(ema tensors, model tensors)` lists, grouped by `(device, dtype)`. These are
  exactly the tensors falcon's `ema_update` averages. `model` tensors are detached. Also used by `flows.train_flow`.
- `copy_svd_state(ema, model) -> int` (no grad): for every `DynamicSVD` submodule present in both, copies the lazy
  buffers (`components`, `eigenvalues`, `_R`, `_noise_var`) from `model` to `ema`. It sets them to `None`, clones
  them, or copies them in place, as needed, and returns the number of modules. Rationale (docstring): the basis is a
  fitted statistic, so averaging it element-wise while it rotates gives no valid basis.
- `_needs_buffer_copy(ema, model) -> bool`: True if `copy_buffers(ema, model, skip_float=True)` would change
  anything.
- `velocity_and_exact_divergence(net, w, t, s)` (no grad): `(v, tr dv/dw)` of a falcon `VelocityField`. Uses forward
  mode for a plain Linear/SiLU MLP (`_plain_mlp`), otherwise falcon's `_velocity_and_divergence(..., "exact", 0)`.
- `cnf_logprob_fast(net, w, s, steps, divergence="exact", n_probe=4)`: falcon's `cnf_logprob` (Euler, backward
  from t = 1 to 0, standard-normal base) with the forward-mode divergence. Non-exact divergence delegates to
  falcon.
- `autocast_transformers(module, class_name="TransformerEmbedding") -> int`: swaps every submodule of that class
  name to a cached subclass `BF16<name>`. The subclass's `forward` runs under `torch.autocast("cuda", bfloat16)` and
  returns `.float()`. Returns the count.
- `compile_transformers(module, mode="default", class_name="TransformerEmbedding") -> list`: raises
  `torch._dynamo.config.cache_size_limit` to at least 32, then calls `m.compile(dynamic=False, mode=...)` on every
  matching submodule. `"default"`, `""` or `None` map to `mode=None`. Returns the compiled modules.
  `uncompile(mods)` sets `_compiled_call_impl = None` on each.
- `class GraphedForward(module, sample)`: replaces `module.forward` with a dispatcher between the graphed callable
  and the original forward (see "How it works").
- `cache_frozen_flags(module) -> int`: for every submodule with an `_is_frozen` buffer and a `_frozen` property that
  has not already been swapped (fuge's `AdaptiveChirpTokenEmbedding` family), swaps the class to `Cached<name>`.
  There, `_frozen` reads the GPU flag until it is True and then returns a host-side cached `True`. The cache is
  dropped in `_load_from_state_dict`, because a loaded state may predate the freeze.

`__all__` = `FastDynamicSVD`, `FastFlowMatching`, `FastWhitenedFlow`, `GraphStep`, `HostRowCache`,
`fast_ema_update`, `velocity_and_exact_divergence`, `cnf_logprob_fast`.

## Constants, seeds and environment variables

- `GraphStep` warm-up: 3 eager steps before capture (`warmup=3`).
- `FastDynamicSVD`: eigenvalue clamp `1e-12` before the square root of the old eigenvalues (as in falcon); singular
  values clamped at `torch.finfo(dtype).tiny` in the division; `gram_dtype="float64"`.
- `compile_transformers`: `torch._dynamo.config.cache_size_limit >= 32`.
- Module-level registries `_AUTOCAST_CLASSES` and `_CACHED_FROZEN_CLASSES`: one generated subclass per original class.
- `model.py` reads no environment variables and sets no seeds. Its switches arrive as config options, which
  `config.py` sets from `FAST_*` variables. Importing `precision` applies that module's settings, including
  `FALCON_ALLOW_TF32`, `FALCON_DETERMINISTIC` and `FALCON_SEED`.

## Pitfalls

- **`cuda_graph` turns itself off silently.** With `lr_decay_factor < 1.0` the step stays eager, because the
  captured graph would keep the learning rate it was captured with. The `[fast] ... cuda_graph=...` log line shows
  the effective value. `FAST_GRAPH=0` is the 12 GB setting for three sources.
- **Static outputs.** Tensors returned by a `GraphStep` are overwritten by the next replay. `train_step` clones them.
  Do the same in new code.
- **New tensors inside a graphed body.** Anything the body reads besides its inputs must keep its storage. Replacing
  a parameter or optimiser-state tensor, rather than copying into it, makes the replayed graph use stale memory
  without raising an error.
- **`graph_embedding: true` kills the process** on H100 / torch 2.5.1 (see above). Leave it off.
- **Options that change the numbers:** `embed_bf16`, `ladder_exact_divergence`, `svd_ema_copy` and
  `compile_embedding` (dropout random stream). The paper's 3-source 12 GB runs used `FAST_EMBED_BF16=1`.
- **Per-step logs are gone.** `log_every_steps` defaults to 0 here, whereas falcon's `RoundConfig` defaults to 1. Set
  `graph.<node>.estimator.log_every_steps=N` to get them back, at the cost of host syncs on those steps.
- **falcon version.** `config.py` writes `propose_current`, `reuse_mout_draws`, `ess_bail_factor`,
  `ess_bail_min_draws` and `frozen_patience_rounds`, which `FastFlowMatching` passes to `FlowMatching.__init__`. A
  falcon without these keyword arguments raises `TypeError`. Use the tested falcon (`huifang-lyu/falcon` main).
- **Reading runs needs `model.py`.** A saved run names `model.FastFlowMatching`, so `falcon.load_posterior` needs
  `src/` on its import path. `run.Run.posterior` passes `import_dirs=[src]`.
- **Sign alignment is per row index.** If two nearly degenerate components swap order between updates, the overlap
  test compares different directions. The output does not change, because the Procrustes rotation absorbs it, but
  the element-wise EMA of the basis is then a blend of two directions. `svd_ema_copy` exists for this case.
- **`fast_divergence`** is off because it was not faster on an H100. It only affects exact-divergence densities, and
  it falls back to autograd for `layernorm: true`.
