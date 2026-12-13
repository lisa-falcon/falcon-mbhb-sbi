# `embeddings.py`

`embeddings.py` provides the two pieces of the falcon graph's data summary that are not in falcon or fuge:

- `FugeMultiChannelChirpTokenizer`, the simulator of the graph node `tokens`, which turns the whitened A/E data `x`
  into a fixed-size set of chirp tokens;
- `Concat`, the module that joins the two halves of each estimator's embedding.

The two halves are a fuge transformer on the tokens and the streaming SVD of `x` (`model.FastDynamicSVD`). Both
classes are referenced by `_target_` in `config_1src.yml`, `config_2src.yml` and `config_3src.yml`. They run inside
falcon's Ray actors during training (stage 1), and again when `run.py` rebuilds the tokenizer from a run's config to
tokenize the observation for the refinement, Gibbs and reconstruction stages. The only module of this repository
that `embeddings.py` imports is `precision.py`, which switches TF32 off in every process that imports it. The
tokenizer itself is `fuge.spectral.DyadicMultiChannelChirpTokenizer`, imported lazily in the constructor.

## Usage

The module has no command line. In the configs (one source shown; every estimator node of the multi-source configs
has the same embedding block):

```yaml
graph:
  z:
    evidence: [x, tokens]
    scaffolds: [s]
    estimator:
      embedding:
        _target_: embeddings.Concat
        _input_:
          - _target_: fuge.nn.TransformerEmbedding        # (B, 11 * 6 = 66)
            d_model: 128
            ...
            _input_:
              _target_: fuge.spectral.AdaptiveMultiChannelChirpTokenEmbedding
              n_updates: 8
              _input_: [tokens]
          - _target_: falcon.embeddings.DynamicSVD        # (B, n_components); config.py -> model.FastDynamicSVD
            n_components: 64
            _input_: [x, s]
  tokens:
    parents: [x]
    sample_chunk_size: 256
    simulator:
      _target_: embeddings.FugeMultiChannelChirpTokenizer
      n_channels: 2
      k_min: 32
      k_max: 2048
      n_tokens: 192
      n_peaks: 1
      n_dlnf: 10
      dlnf_max: 0.4
      f_min: 1.0e-3
      f_max: 3.0e-1
    ray:
      num_sample_gpus: 0.1      # > 0: the tokenizer runs on the GPU
```

The tokenizer settings of the three configs differ only in the number of peaks and tokens:

| config | `n_peaks` | `n_tokens` | SVD `n_components` | embedding width (66 + SVD) |
|---|---|---|---|---|
| `config_1src.yml` | 1 | 192 | 64 | 130 |
| `config_2src.yml` | 2 | 256 | 128 | 194 |
| `config_3src.yml` | 3 | 320 | 192 | 258 |

All three use `k_min: 32`, `k_max: 2048`, `n_dlnf: 10`, `dlnf_max: 0.4`, `f_min: 1e-3`, `f_max: 0.3`, and leave
`momentum` and `calibrate` at their defaults.

From Python (this is what `run.Run.tokens` does with the config's `tokens.simulator` block):

```python
import numpy as np
from embeddings import FugeMultiChannelChirpTokenizer

tok = FugeMultiChannelChirpTokenizer(n_channels=2, k_min=32, k_max=2048, n_tokens=192, n_peaks=1,
                                     n_dlnf=10, dlnf_max=0.4, f_min=1e-3, f_max=0.3)
x_obs = np.load("data/radler/x_obs_ours_1d.npy")          # (2, 8640)
tokens = tok.simulate_batch(1, x_obs[None])               # (1, 192, 13) float32
```

## Inputs and outputs

- **`FugeMultiChannelChirpTokenizer.simulate_batch(_batch_size, x)`.** The input `x` is whitened data of shape
  `(rows, C, N)`, as a numpy array or tensor. Here C = 2 (A, E) and N = 8640 samples at 10 s. A single `(C, N)`
  sample is accepted and treated as one row. The output is a numpy `float32` array `(rows, n_tokens, 5 + 4 C)`,
  i.e. `(rows, n_tokens, 13)` for C = 2. The field layout is fuge's `ChirpTokens`:

  ```
  0 score   1 t_start   2 t_end   3 f_start   4 f_end
  5..4+C   A_start[c]     5+C..4+2C  A_end[c]     5+2C..4+3C  phase_start[c]     5+3C..4+4C  phase_end[c]
  ```

  Times are in sample indices and frequencies in cycles per sample. At the 10 s cadence, `f_min = 1e-3` and
  `f_max = 0.3` are 1e-4 Hz and 0.03 Hz. Phases are unwrapped. Tokens are sorted by score in descending order. Rows
  with fewer than `n_tokens` tokens are zero-padded, and a zero score marks padding, which fuge's adaptive embedding
  leaves out when it calibrates its harmonic banks. The first argument is ignored: the number of rows comes from `x`.
- **`Concat.forward(*inputs)`.** The inputs are tensors `(B_i, ..., d_i)`. The output is their concatenation along
  the last dimension, `(B, ..., sum d_i)`.
- **`calibrate_from(noise)`** returns a dict `{k: (min, median, n_bins_below_1e-12, n_bins)}` of the fitted noise
  standard deviation per scale k, for channel 0.

## How it works

### The tokenizer node

1. **Construction.** The constructor builds one `fuge.spectral.DyadicMultiChannelChirpTokenizer` with the given
   `n_channels`, `k_min`, `k_max`, `n_peaks`, `n_dlnf`, `dlnf_max`, `f_min`, `f_max`, and with `momentum` as fuge's
   `noise_momentum`. It moves the tokenizer to CUDA if `torch.cuda.is_available()`, otherwise to the CPU.
   `dlnf_min` is not passed and keeps fuge's default, 0.0. `n_tokens` is not passed to fuge either. fuge deprecates
   that argument and warns about it, so the wrapper does the cut itself (step 4).
2. **Input.** On each call, `x` is converted to float32 on the tokenizer's device, a 2-D input gets a batch axis,
   and NaN/±inf are replaced by 0.
3. **Optional calibration** (`calibrate > 0`, first call only). For `calibrate` iterations, a batch of 8 white-noise
   series of standard deviation `calibrate_sigma`, drawn from a CPU generator with the fixed seed 20260714, updates
   the noise model of every channel at every scale. The fixed seed makes all Ray actors agree. Once the noise models
   are calibrated, fuge whitens every STFT bin by its noise model, and the token score becomes the combined SNR
   `sqrt(sum_c SNR_c^2)`. The configs use `calibrate = 0`: the noise models stay empty and the score is the
   root-sum-square of the raw amplitudes.
4. **Tokenize.** fuge runs one multi-channel tokenizer per dyadic window length `k_min, 2 k_min, ..., k_max`; the
   configs use 7 scales, 32 to 2048 samples. Each one forms de-chirped STFTs over `n_dlnf` chirp-rate planes in
   `[0, dlnf_max]`, finds peaks on the joint A/E detection surface (one token per peak, with shared
   score/time/frequency and per-channel amplitude and phase), and merges all scales sorted by score. For N = 8640
   the merged pool has 1058 tokens per `n_peaks` (measured on the CPU for the configs' settings). The wrapper keeps
   the first `n_tokens` and zero-pads when the pool is shorter.
5. **Output.** The result is copied to the host as float32 numpy, which falcon stores in its buffer.

The tokenizer is deterministic: no random stream, unless `calibrate > 0`, and that stream is seeded. This is why
`config.py` lists `tokens` among the nodes that may get several Ray actors (`SIM_ACTORS`).

### The embedding glue

The estimator embedding is `Concat(TransformerEmbedding(AdaptiveMultiChannelChirpTokenEmbedding(tokens)),
DynamicSVD(x, s))`:

- **Transformer half.** fuge's adaptive token embedding watches the token maxima for its first `n_updates = 8`
  training forwards and returns zeros, then freezes its harmonic banks. The transformer then pools the token set
  with 11 learned queries of 6 outputs each, giving 66 numbers.
- **SVD half.** The Wiener-gain PCA coefficients of `x`, in a basis fitted on the clean signals `s` (`s` is a
  training scaffold and is not needed at inference); see [`model.py`](model.md).
- **`Concat`** concatenates the halves along the last axis. A batch-1 input is first expanded to the largest batch
  size among the inputs, so a stream whose shared observation collapsed to one row can be joined with a per-row
  stream. Any other batch mismatch raises in `torch.cat`.

## API reference

### `class Concat(nn.Module)`

```python
Concat()
forward(*inputs: torch.Tensor) -> torch.Tensor
```

`Concat` has no parameters and no constructor arguments. `forward` takes `B = max(t.shape[0])`, expands every input
with `shape[0] == 1` to `B` when `B > 1`, and returns `torch.cat(inputs, dim=-1)`. `expand` makes a view, so nothing
is copied before the concatenation.

### `class FugeMultiChannelChirpTokenizer`

```python
FugeMultiChannelChirpTokenizer(n_channels=2, k_min=256, k_max=1024, n_peaks=1, n_dlnf=5, dlnf_max=0.1,
                               momentum=0.99, n_tokens=96, f_min=1e-3, f_max=3e-1, calibrate=0,
                               calibrate_sigma=1.0)
```

This is a plain falcon simulator node (not an `nn.Module`). The arguments:

| argument | default | configs | meaning |
|---|---|---|---|
| `n_channels` | 2 | 2 | channels C of the input (A, E) |
| `k_min`, `k_max` | 256, 1024 | 32, 2048 | smallest and largest STFT window, in samples. `k_min` must be divisible by 4 and `k_max / k_min` must be a power of 2 (fuge asserts both) |
| `n_peaks` | 1 | 1 / 2 / 3 | peaks per window per scale |
| `n_dlnf` | 5 | 10 | number of chirp-rate planes `dlnf = ln(f_end / f_start)` per token, from 0 to `dlnf_max` |
| `dlnf_max` | 0.1 | 0.4 | the largest chirp rate, the same at every scale |
| `momentum` | 0.99 | default | EMA momentum of fuge's noise models (used only by calibration) |
| `n_tokens` | 96 | 192 / 256 / 320 | fixed number of output tokens: cut or zero-padded |
| `f_min`, `f_max` | 1e-3, 0.3 | same | analysis band in cycles per sample |
| `calibrate` | 0 | 0 | number of 8-row white-noise batches for the noise models at the first call; 0 = none (raw amplitude scores) |
| `calibrate_sigma` | 1.0 | default | standard deviation of the calibration noise |

Attributes: `n_channels`, `n_tokens`, `_device`, `_tok` (the fuge tokenizer), `_calibrate`, `_calibrate_sigma`,
`_calibrated`.

Methods:

- `simulate_batch(_batch_size, x) -> np.ndarray`: the node's simulator call. falcon calls it with the batch size
  and the parent value `x`. See "How it works" for the steps. The fuge call runs under `torch.no_grad()`.
- `calibrate_from(noise) -> dict`: updates every scale's noise models, all channels, from given noise-only series
  `(B, C, N)` or `(C, N)`, and marks the tokenizer calibrated so that the seeded calibration is skipped. Returns the
  per-scale report for channel 0 described above. Use it to feed real noise instead of synthetic white noise.
  Nothing in this repository calls it.
- `_run_calibration(n_samples)`: the seeded calibration of step 3.

## Constants, seeds and environment variables

- Calibration seed `20260714` (`torch.Generator().manual_seed`), calibration batch of 8 rows. Used only when
  `calibrate > 0`.
- The device is CUDA whenever `torch.cuda.is_available()`. Ray makes the GPU visible to the actor only when
  `ray.num_sample_gpus > 0`, which is why the configs give the node a GPU share.
- The module reads no environment variables itself. Importing `precision` applies that module's settings
  (`FALCON_ALLOW_TF32`, `FALCON_DETERMINISTIC`, `FALCON_SEED`, `FALCON_PRECISION_QUIET`).

## Pitfalls

- **The scores are raw amplitudes, not SNRs.** With `calibrate = 0` the noise models are never fitted, and the score
  is the root-sum-square of the raw per-channel amplitudes. Changing `calibrate` or calling `calibrate_from` changes
  the token ordering and the cut. A trained network then sees different inputs, and the token settings must match
  between training and any later tokenization of the observation (`run.py` takes them from the run's config).
- **The cut is by global score.** fuge deprecates its own `n_tokens` for this reason (fuge issue #33): the redundant
  halo of a loud signal across scales and neighbouring windows can push weaker, independent detections out of the
  kept set. This matters most for overlapping sources. The multi-source configs keep more peaks and tokens.
- **Changing tokenizer parameters changes the data the embedding sees.** That includes `n_tokens`, which changes the
  token-set length but not the embedding width (the transformer pools). Retrain after any such change; a trained run
  cannot be re-tokenized differently.
- **Non-finite input is silently zeroed** (`nan_to_num`). A broken simulation turns into a stretch of zeros rather
  than an error.
- **`calibrate_from` reports channel 0 only**, although it updates all channels.
- **`Concat` only broadcasts batch size 1.** Other mismatched batch sizes raise in `torch.cat`.
