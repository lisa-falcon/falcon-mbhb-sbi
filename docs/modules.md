# The code in `src/`

This page is the map: what each module is for, who uses it, and how they depend on each other. The full explanation
of every module is in [`docs/src/`](src/): one page per file, covering usage, inputs and outputs, how it works, the
API, the constants and seeds, and the pitfalls. Every module also begins with a docstring. A module that needs another one imports it.
Nothing is duplicated.

## Dependencies

```
coordinates  <- everything (parameter layout, frames, multi-source layout, the only bridge to mbhb_ns)
precision    <- model, embeddings (TF32 off in every process that touches a network)

simulator    <- coordinates                  physics + falcon simulator nodes + offline datasets
priors       <- coordinates                  min-of-uniforms node prior, joint chain prior, Gibbs prior
embeddings   <- precision                    tokenizer node + Concat (falcon graph)
model        <- precision                    FastFlowMatching / FastDynamicSVD (falcon estimator)
config       (yaml only)                     stage 0: derived training config
data         <- coordinates, simulator       the observations (CPU)

likelihood   <- coordinates, simulator       phi0/psi-marginal Whittle likelihood, N sources
run          <- coordinates, priors, config  a finished falcon run: config, prior, observation, draws, flows
report       <- coordinates                  ESS, k-hat, R-hat, autocorrelation, quantiles, summary tables
flows        <- model, report, run           sampling with log q, qcflat proposal, training a fresh flow

refine       <- run, flows, simulator, likelihood, report, plot       single source, stage 2
gibbs        <- run, flows, simulator, likelihood, priors, report, refine   N sources, stage 3
reconstruction <- run, likelihood, report                           stage 4 (N sources), stage 3 (one source)
plot         <- run, coordinates, report, simulator                   corners and the comparison figure
```

## What is in each module

| module | role | main entry points |
|---|---|---|
| [`coordinates.py`](src/coordinates.md) | the 11-column z, the FREE columns, L-frame <-> SSB, the multi-source chain layout (`t_ck = t_c(k-1) + v_k (hi - t_c(k-1))`), z <-> mbhb_ns theta, the LDC header -> z | `lframe_to_ssb_z`, `ssb_to_lframe_z`, `chain_to_joint`, `joint_to_chain`, `z_to_theta11`, `ldc_params_to_z`, `import_mbhb_ns` |
| [`simulator.py`](src/simulator.md) | the observation chain on top of mbhb_ns (PhenomD + LISA response, whitening, noise) in batched JAX, and the falcon nodes of the configs | `ObservationPipeline`, `pipeline()`, `CleanSignal[Lframe]`, `CleanSignalChain[Lframe]`, `AddNoise`, `simulate_dataset`, `whiten_ldc_window` |
| [`priors.py`](src/priors.md) | the node priors of the multi-source configs and the joint view of them | `MinUniformProduct`, `ChainPrior`, `block_product_prior`, `from_spec` |
| [`embeddings.py`](src/embeddings.md) | the `tokens` node (fuge chirp tokenizer) and `Concat` of the transformer and SVD summaries | `FugeMultiChannelChirpTokenizer`, `Concat` |
| [`model.py`](src/model.md) | falcon's FlowMatching / DynamicSVD with the overhead removed (fused optimiser, CUDA-graph step, float64 Gram SVD) | `FastFlowMatching`, `FastDynamicSVD`, `GraphStep` |
| [`precision.py`](src/precision.md) | TF32 off, true float32 everywhere (H100 and desktop GPUs give the same numbers) | import it |
| [`config.py`](src/config.md) | stage 0: config -> training config (frame, fast estimator, observation, noise seed, actors) | `derive`, CLI `src dst` |
| [`data.py`](src/data.md) | the observations, see [data.md](data.md) | `--radler`, `--injections N`, `--sources N` |
| [`likelihood.py`](src/likelihood.md) | log L marginalised over phi0, psi on a 5760² grid (rank-6 GEMM); N sources by importance sampling of the outer angles; the per-row pieces of the Gibbs sampler | `MarginalLogL`, `.direct`, `.quadratic`, `.brute_force` (checks) |
| [`run.py`](src/run.md) | reads a falcon run directory: nodes, frame, prior (latent <-> z), SSB box, observation, falcon's draws, the trained flows with the embedded observation | `Run` |
| [`flows.py`](src/flows.md) | flows outside falcon: RK4 sampling with exact log q, reverse log q, the qcflat proposal, training a fresh flow on offline simulations | `sample_logq`, `logq_reverse`, `qcflat_proposal`, `train_flow`, `load_flow` |
| [`report.py`](src/report.md) | diagnostics and text output | `weight_diagnostics`, `autocorr_time`, `split_rhat`, `summary_table` |
| [`refine.py`](src/refine.md) | single-source stage 2: qcflat refinement + NIS, falcon-flow NIS, selection by ESS | CLI `--run-dir` |
| [`gibbs.py`](src/gibbs.md) | multi-source stage 3: block flows + i-SIR Gibbs | CLI `--run-dir` |
| [`reconstruction.py`](src/reconstruction.md) | posterior waveform bands (SBI with Gibbs or NIS) | CLI `--run-dir` |
| [`plot.py`](src/plot.md) | corner plots, the final figure of every pipeline | CLI `falcon`, `compare` |

`mystyle.mplstyle` is the matplotlib style of the paper figures (`plot.paper_style`).

## Conventions worth knowing

- **Frames.**
  - Training runs in the L-frame by default: `config.py` picks the `...Lframe` simulator.
  - Truths, likelihoods, reports and plots are in the SSB frame.
  - `Run.falcon_draws(ssb=True)` converts falcon's draws, and `run.frame` says which frame the flows live in.
- **Latent.** Every prior maps a standard-normal latent u (9 columns per source) to z. N(u; 0, I) is the prior
  density in the latent, which is what the importance weights use.
- **Multi-source nodes.** Node 1 holds the absolute `t_c1`; node k > 1 holds `v_k` in [0, 1].
  `coordinates.chain_to_joint` gives the ordered absolute merger times.
- **Seeds.** All seeds are fixed, so reruns are reproducible on the same hardware:
  - refinement: 7919, with simulation noise 1000 + seed;
  - Gibbs: 20261209, with the block simulations of source k at noise seed 1000 + seed + 100 k;
  - data: see [data.md](data.md).
- **Import order.** Import mbhb_ns only through `coordinates.import_mbhb_ns()` (see [data.md](data.md)).
