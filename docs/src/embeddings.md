# `embeddings.py`

The data summary of the falcon graph. The module has two pieces:

- `FugeMultiChannelChirpTokenizer`, the simulator of the graph node `tokens`: it turns the whitened A/E data `x`
  into a fixed-size set of chirp tokens;
- `Concat`, which joins the two halves of each estimator's embedding: a fuge transformer on the tokens and the
  streaming SVD of `x` ([`model.FastDynamicSVD`](model.md)).

Importing the module also imports [`precision.py`](precision.md) (TF32 off).

## How it is used

The configs name both classes by `_target_` (one source shown; every estimator node of the multi-source configs has
the same embedding):

```yaml
graph:
  z:
    estimator:
      embedding:
        _target_: embeddings.Concat
        _input_:
          - _target_: fuge.nn.TransformerEmbedding      # 11 queries x 6 outputs = 66 numbers
            _input_:
              _target_: fuge.spectral.AdaptiveMultiChannelChirpTokenEmbedding
              _input_: [tokens]
          - _target_: falcon.embeddings.DynamicSVD      # config.py swaps in model.FastDynamicSVD
            _input_: [x, s]
  tokens:
    parents: [x]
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
```

The three configs differ only in `n_peaks` / `n_tokens` / SVD `n_components`: 1 / 192 / 64 (`config_1src.yml`),
2 / 256 / 128 (`config_2src.yml`) and 3 / 320 / 192 (`config_3src.yml`).

The tokenizer runs inside falcon's Ray actors during training. [`run.py`](run.md) rebuilds it from a run's config to
tokenize the observation. From Python:

```python
import numpy as np
from embeddings import FugeMultiChannelChirpTokenizer

tok = FugeMultiChannelChirpTokenizer(n_channels=2, k_min=32, k_max=2048, n_tokens=192, n_peaks=1,
                                     n_dlnf=10, dlnf_max=0.4, f_min=1e-3, f_max=0.3)
x_obs = np.load("data/radler/x_obs_ours_1d.npy")          # (2, 8640)
tokens = tok.simulate_batch(1, x_obs[None])               # (1, 192, 13) float32
```

## How it works

**Tokenizer.** It wraps fuge's `DyadicMultiChannelChirpTokenizer`, on the GPU when one is visible:

1. Non-finite values in `x` are set to 0; a single `(C, N)` sample gets a batch axis.
2. fuge runs one tokenizer per window length `k_min, 2 k_min, ..., k_max` (7 scales in the configs). Each forms
   de-chirped STFTs over `n_dlnf` chirp-rate planes in `[0, dlnf_max]` and finds peaks on the joint A/E surface:
   one token per peak, with a shared score, time and frequency, and per-channel amplitude and phase.
3. The tokens of all scales are sorted by score. The wrapper keeps the first `n_tokens` and zero-pads when there
   are fewer. A zero score marks padding.

Each token has `5 + 4 C = 13` fields (fuge's `ChirpTokens`): score, `t_start`, `t_end`, `f_start`, `f_end`, then
per channel the start and end amplitude and the start and end phase. Times are in samples and frequencies in cycles
per sample (`f_min = 1e-3` and `f_max = 0.3` are 1e-4 Hz and 0.03 Hz at the 10 s cadence). With the configs'
`calibrate = 0` the score is the root-sum-square of the raw channel amplitudes. The tokenizer has no random stream,
so [`config.py`](config.md) may give the `tokens` node several Ray actors.

**Embedding.** fuge's adaptive token embedding feeds a transformer that pools the token set into 66 numbers. The SVD
half gives the Wiener-gain PCA coefficients of `x` in a basis fitted on the clean signals `s` (`s` is needed only
in training). `Concat` joins the two along the last axis.

## Main classes and functions

- `FugeMultiChannelChirpTokenizer(n_channels, k_min, k_max, n_peaks, n_dlnf, dlnf_max, momentum, n_tokens, f_min,
  f_max, calibrate=0, calibrate_sigma=1.0)`: a falcon simulator node (not an `nn.Module`).
  - `simulate_batch(_batch_size, x)`: `(rows, C, N)` data to `(rows, n_tokens, 5 + 4 C)` float32 numpy tokens.
    The first argument is ignored; the number of rows comes from `x`.
  - `calibrate_from(noise)`: fits fuge's per-scale noise models on given noise-only series, so that scores become
    SNRs. Optional; the pipeline does not use it.
- `Concat()`: `forward(*inputs)` concatenates along the last dimension. Inputs with batch size 1 are expanded to
  the largest batch size first.

## Pitfalls

- **Tokenizer settings are part of the trained network.** Changing any of them (including `n_tokens` or
  `calibrate`) changes the inputs the embedding sees: retrain. `run.py` reads them from the run's config.
- **The cut is by global score.** Redundant tokens of a loud signal can push weaker detections out of the kept set.
  This matters most for overlapping sources; the multi-source configs keep more peaks and tokens.
- **Non-finite input is silently zeroed.** A broken simulation becomes a stretch of zeros, not an error.
- **The node needs a GPU share.** Ray shows the GPU to an actor only when `ray.num_sample_gpus > 0` (0.1 in the
  configs); otherwise the tokenizer runs on the CPU.
