# The code in `src/`

The map of `src/`: what each module does and which other modules it imports. Each module has its own page in
[`src/`](src/) with usage, inputs and outputs, how it works, the API and the pitfalls.

## Dependencies

Each line lists the modules of `src/` that a module imports.

```
coordinates      (none)
precision        (none)
config           (none)
simulator        coordinates
priors           coordinates
report           coordinates
embeddings       precision
model            precision
data             coordinates, simulator
likelihood       coordinates, simulator
run              coordinates, priors, config
flows            model, report, run
reconstruction   coordinates, run, likelihood, report
plot             coordinates, report, run, simulator
refine           coordinates, run, flows, likelihood, report, simulator, plot
gibbs            coordinates, run, flows, likelihood, priors, report, simulator, refine
```

## Modules

| module | what it does |
|---|---|
| [`coordinates.py`](src/coordinates.md) | parameter layout (11 columns per source), L-frame ↔ SSB, multi-source blocks, LDC header → z, the import of mbhb_ns |
| [`precision.py`](src/precision.md) | turns TF32 off, so every GPU computes in true float32 |
| [`simulator.py`](src/simulator.md) | whitened A/E data on top of mbhb_ns (PhenomD + LISA response, noise) in batched JAX; the falcon simulator nodes; offline data sets |
| [`priors.py`](src/priors.md) | `OrderedTc` (falcon's t_c order constraint for N sources), the prior of a run, the Gibbs prior |
| [`embeddings.py`](src/embeddings.md) | the `tokens` node (chirp tokenizer) and `Concat` of the transformer and SVD summaries |
| [`model.py`](src/model.md) | `FastFlowMatching` / `FastDynamicSVD`: falcon's estimator with a fast GPU training step |
| [`config.py`](src/config.md) | stage 0: config → training config `<run>/config_frozen.yml` |
| [`data.py`](src/data.md) | builds the observations in `data/` ([data.md](data.md)) |
| [`likelihood.py`](src/likelihood.md) | Whittle likelihood marginalised over phi0 and psi on a grid; N sources |
| [`run.py`](src/run.md) | reads a finished falcon run: config, prior, observation, draws, trained flows |
| [`report.py`](src/report.md) | ESS, PSIS k-hat, split R-hat, autocorrelation, quantiles, summary tables |
| [`flows.py`](src/flows.md) | flows outside falcon: sampling with log q, the qcflat proposal, training a fresh flow |
| [`refine.py`](src/refine.md) | stage 2, one source: refinement + NIS |
| [`gibbs.py`](src/gibbs.md) | stage 3, N sources: block flows + i-SIR Gibbs sampling |
| [`reconstruction.py`](src/reconstruction.md) | posterior waveform bands for the final figure |
| [`plot.py`](src/plot.md) | falcon corners, the final figure, the injection report |
| `paper_figures.py` | stand-alone script: the paper figures from a package of posterior samples |
| `mystyle.mplstyle` | matplotlib style of the figures |

## Conventions

- **Frames.** falcon trains in the L-frame by default; truths, likelihoods, summaries and plots use the SSB frame.
- **Latent.** Every prior maps a standard-normal latent u (9 columns per source) to z; N(u; 0, I) is the prior
  density in the importance weights.
- **Seeds.** All seeds are fixed; each module's page lists its own.
