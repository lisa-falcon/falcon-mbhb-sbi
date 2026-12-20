# The four pipelines

Each pipeline analyses one observation on one GPU, from the falcon config to the final figure. A `submit_*.sbatch`
file chooses the config and the observation, then hands over to `scripts/pipeline.sh` ([scripts.md](scripts.md)).
The run commands are in the [README](../README.md).

| pipeline   | observation (`data/`)       | config            | sbatch                     | final result                                         |
|------------|-----------------------------|-------------------|----------------------------|------------------------------------------------------|
| Radler     | `radler/`                   | `config_1src.yml` | `submit_radler.sbatch`     | `<run>/compare_1src.png`, `<run>/refine/summary.txt` |
| injections | `injections/injection_NNN/` | `config_1src.yml` | `submit_injections.sbatch` | the same per injection, and `report.pdf` over all    |
| 2 sources  | `two_source_ovl/`           | `config_2src.yml` | `submit_2src.sbatch`       | `<run>/compare_2src.png`, `<run>/gibbs/summary.txt`  |
| 3 sources  | `three_source_ovl/`         | `config_3src.yml` | `submit_3src.sbatch`       | `<run>/compare_3src.png`, `<run>/gibbs/summary.txt`  |

`<run>` is `output/<yymmdd-HHMMSS>-<job id>-<tag>_<unix time>/`; injection runs go to `output/injections/`. Slurm
logs go to `output/slurm/`. One injection run takes ~1.2 GB and ~5000 files (100 runs: ~120 GB).

## Stages

```
0  src/config.py            config_*.yml -> <run>/config_frozen.yml
1  falcon launch            sequential training, then 5000 posterior draws  -> <run>/samples/posterior/
   one source:
2  src/refine.py            refinement + NIS                                -> <run>/refine/
3  src/reconstruction.py    posterior waveforms, SBI and SBI + NIS          -> <run>/recon.npz
4  src/plot.py compare      final figure                                    -> <run>/compare_1src.png
5  src/plot.py report       injections only: all finished injection runs    -> <OUTPUT_BASE>/report.pdf, report.csv
   N sources:
2  src/plot.py falcon       corner plots of falcon's draws                  -> <run>/plots/
3  src/gibbs.py             Gibbs (i-SIR) block sampling                    -> <run>/gibbs/
4  src/reconstruction.py    posterior waveforms, SBI and Gibbs              -> <run>/recon.npz
5  src/plot.py compare      final figure                                    -> <run>/compare_<N>src.png
```

### Stage 0: the training config

`src/config.py` copies the config into the run and sets:

- the frame of the clean-signal node: `lframe` (the LISA frame, default) or `ssb`;
- the estimator classes `model.FastFlowMatching` and `model.FastDynamicSVD` ([src/model.md](src/model.md));
- the number of Ray actors of the simulator nodes `s` and `tokens`;
- for an injection, its observation and its training-noise seed.

The training buffer holds 64000 simulations for one source (`buffer.max_samples`; 96000 for injections 2, 61 and
68, set by `submit_injections.sbatch`) and 128000 for N sources, kept in host memory.

Details: [src/config.md](src/config.md).

### Stage 1: falcon

falcon trains the posterior estimator in rounds. In each round the current flow proposes parameters in a region
around the observation, the simulator nodes make data for them, and the flow trains on the growing buffer. The flow
models the 9 free parameters of a source (phi0 and psi are marginalised). It is conditioned on two summaries of the
data: a transformer over chirp tokens and a Wiener-filtered SVD projection.

Training stops after `TIMEOUT` seconds, after 10 rounds without improvement, after 5 rejected rounds on an unchanged
full buffer, or after 200 rounds. falcon then writes 5000 posterior draws.

**N sources.** The config has one estimator node per source, `z1 .. zN`, all trained on the same simulations of the
summed signal. Column 5 of every node is the absolute merger time t_c of its source, uniform on ±6 h
(`graph.s.simulator.tc_param: absolute`). The top-level `constraint: priors.OrderedTc` makes falcon drop every
latent draw whose t_c are out of order before it is simulated, so source k is the k-th merger (this needs falcon
tag `mbhb-sbi-v1`). Each node learns the marginal posterior of its own source; stage 3 gives the joint posterior.

### Stage 2, one source: refinement + NIS

1. **Proposal (qcflat).** falcon's conditional flow at the observation, widened by a factor 2 and flattened above
   its 30 % density quantile. For a run trained in the SSB frame, the proposal is a 12-component Gaussian mixture
   fitted to falcon's draws, widened and flattened the same way.
2. **Simulations.** 2 M noisy data sets at proposal draws, projected on a 64-component SVD basis.
3. **Flow.** A fresh flow (512 wide, 6 blocks), trained for at most 800k steps or 45 min.
4. **Importance sampling (NIS).** 5000 draws of the fresh flow, weighted by likelihood × prior / q. The likelihood is
   the exact Whittle likelihood marginalised over phi0 and psi ([src/likelihood.md](src/likelihood.md)).
5. **Selection.** The same NIS with falcon's flow as the proposal. The result with the larger ESS is kept.

`<run>/refine/` holds `nis_weights.npz` (the selected result), `summary.txt` / `summary.json` (medians, 90 %
intervals, the truth's quantile, ESS, PSIS k-hat) and `corner_nis_vs_sbi.png`. Details: [src/refine.md](src/refine.md).

### Stage 3, N sources: Gibbs block sampling

The joint posterior of all 9 N parameters is sampled by Gibbs sampling with independence-SIR moves:

1. **Block flows.** For each source k, a fresh single-source flow is trained on 1 M simulations (at most 400k steps
   or 20 min) drawn from a qcflat proposal around falcon's node k.
2. **Sweeps.** 512 chains start from falcon's draws. In each sweep, for every source k in turn:
   - the residual r = x − (signals of the other sources) is formed;
   - K − 1 = 7 candidates are drawn from block flow k given r; with the current state, one of the K is picked by
     weight L(r | θ_k) N(u_k) / q_k(u_k | r). Candidates outside the prior box or the t_c order get weight 0;
   - phi0_k and psi_k are drawn exactly from their grid conditional.
3. **Length.** 300 sweeps, of which 60 are burn-in. A chain whose likelihood stays far below the others is
   restarted from a healthy chain at the end of the burn-in.

`<run>/gibbs/` holds `draws.npz` (post-burn-in states, SSB frame), `summary.txt` / `result.json` (per-source MCMC
ESS, split R-hat, block IS ESS) and the block flows `block_<k>.pt`. Details: [src/gibbs.md](src/gibbs.md).

### Waveforms and final figure

- `src/reconstruction.py` simulates the whitened signal for 500 draws of each method (SBI = falcon; NIS resampled by
  weight, or Gibbs), with the angles drawn from their grid conditional. It stores pointwise bands of h and of
  h − h_inj in `<run>/recon.npz` ([src/reconstruction.md](src/reconstruction.md)).
- `src/plot.py compare` draws the corner of SBI against SBI + NIS (one source) or Gibbs (N sources) with the ESS,
  and the A/E waveform panels ([src/plot.md](src/plot.md)).
- Injections: `src/plot.py report` collects the latest finished run of every injection into `report.pdf` (ESS
  against SNR, a table of SNR, ESS and k-hat, every final figure) and `report.csv`. Every array task rewrites it.

Both waveform stages need the observation's `components.npz` (the injected signal; [data.md](data.md)).

## Run times (H100)

| pipeline           | training (`TIMEOUT` cap) | after training      | whole job          | Slurm time limit |
|--------------------|--------------------------|---------------------|--------------------|------------------|
| Radler / injection | ~1 h (4 h)               | refine + NIS ~20 min | ~1.3 h (1–2.5 h)  | 6.5 h            |
| 2 sources          | ~7 h (16 h)              | Gibbs ~2 h          | ~9 h               | 22 h             |
| 3 sources          | ~14 h (16 h)             | Gibbs ~3 h          | ~17 h              | 22 h             |
