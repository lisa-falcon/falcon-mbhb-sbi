"""The data summary of the falcon graph: the chirp tokenizer node and the embedding glue.

    x (rows, 2, 8640) --> tokens = FugeMultiChannelChirpTokenizer(x)          (graph node ``tokens``)
    embedding(x, s, tokens) = Concat(TransformerEmbedding(tokens),          (fuge.nn, on fuge's adaptive
                                     DynamicSVD(x, s))                       chirp-token embedding)

The tokenizer wraps fuge.spectral.DyadicMultiChannelChirpTokenizer: chirplet peaks are found on the joint SNR surface
of both channels (one token per multi-channel peak, shared score/time/frequency, per-channel amplitude and phase)
over a dyadic ladder of window lengths k_min..k_max. Its output has a fixed shape (rows, n_tokens, 5 + 4 C): the
score-sorted pool is cut to n_tokens and zero-padded when shorter. The DynamicSVD half (model.FastDynamicSVD) is a
running PCA of the clean signals s applied to x, with a Wiener gain.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

import precision  # noqa: F401  (TF32 off in the trainer process, which imports this module)


class Concat(nn.Module):
    """Concatenate embedding outputs along the last dimension. Batch-1 inputs are expanded to the largest batch, so
    a stream whose shared observation collapsed to one row can be joined with a per-row stream."""

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        B = max(t.shape[0] for t in inputs)
        inputs = tuple(t.expand(B, *t.shape[1:]) if t.shape[0] == 1 and B > 1 else t for t in inputs)
        return torch.cat(inputs, dim=-1)


class FugeMultiChannelChirpTokenizer:
    """falcon node: (rows, C, N) whitened data -> (rows, n_tokens, 5 + 4 C) float32 chirp tokens.

    calibrate > 0: calibrate the per-(window, dlnf plane, frequency) noise models of every scale on ``calibrate``
    batches of white noise of std ``calibrate_sigma`` at the first call (fixed seed, so all Ray actors agree);
    calibrate_from() calibrates on given noise series instead. The configs use calibrate = 0 (raw amplitude scores).
    """

    def __init__(self, n_channels: int = 2, k_min: int = 256, k_max: int = 1024, n_peaks: int = 1, n_dlnf: int = 5,
                 dlnf_max: float = 0.1, momentum: float = 0.99, n_tokens: int = 96, f_min: float = 1e-3,
                 f_max: float = 3e-1, calibrate: int = 0, calibrate_sigma: float = 1.0):
        from fuge.spectral import DyadicMultiChannelChirpTokenizer
        self.n_channels = n_channels
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._tok = DyadicMultiChannelChirpTokenizer(
            n_channels=n_channels, k_min=k_min, k_max=k_max, n_peaks=n_peaks, n_dlnf=n_dlnf, dlnf_max=dlnf_max,
            noise_momentum=momentum, f_min=f_min, f_max=f_max).to(self._device)
        self.n_tokens = int(n_tokens)
        self._calibrate = int(calibrate)
        self._calibrate_sigma = float(calibrate_sigma)
        self._calibrated = False

    def _run_calibration(self, n_samples: int) -> None:
        gen = torch.Generator().manual_seed(20260714)
        with torch.no_grad():
            for _ in range(self._calibrate):
                nse = (torch.randn(8, self.n_channels, n_samples, generator=gen) * self._calibrate_sigma).to(self._device)
                for scale_tok in self._tok.tokenizers:
                    for c in range(self.n_channels):
                        scale_tok.noise_models[c].update(nse[:, c])
        self._calibrated = True

    def calibrate_from(self, noise) -> dict:
        """Calibrate every scale's noise model on noise-only series (B, C, N); returns per-scale
        (min, median, number of bins below 1e-12, number of bins) of the fitted noise std."""
        n = torch.as_tensor(noise, dtype=torch.float32).to(self._device)
        if n.ndim == 2:
            n = n[None]
        report = {}
        with torch.no_grad():
            for scale_tok in self._tok.tokenizers:
                for c in range(self.n_channels):
                    scale_tok.noise_models[c].update(n[:, c])
                s = scale_tok.noise_models[0].noise_std
                report[int(scale_tok.k)] = (float(s.min()), float(s.median()), int((s < 1e-12).sum()), int(s.numel()))
        self._calibrated = True
        return report

    def simulate_batch(self, _batch_size: int, x) -> np.ndarray:
        x_t = torch.as_tensor(x, dtype=torch.float32).to(self._device)
        if x_t.ndim == 2:                                    # one sample (C, N) -> (1, C, N)
            x_t = x_t.unsqueeze(0)
        x_t = torch.nan_to_num(x_t, nan=0.0, posinf=0.0, neginf=0.0)
        if self._calibrate and not self._calibrated:
            self._run_calibration(x_t.shape[-1])
        with torch.no_grad():
            tokens = self._tok(x_t)                          # ChirpTokens (B, N_pool, 5 + 4 C), score-sorted
        d, n = tokens.data, self.n_tokens
        d = d[:, :n] if d.shape[1] >= n else torch.cat([d, d.new_zeros(d.shape[0], n - d.shape[1], d.shape[2])], 1)
        return d.cpu().numpy().astype(np.float32)
