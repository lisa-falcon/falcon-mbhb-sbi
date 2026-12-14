# Documentation

| page | contents |
|---|---|
| [pipelines.md](pipelines.md) | the four pipelines (Radler, injections, 2 and 3 sources): stages, how to run them, options, run times |
| [data.md](data.md) | the observations in `data/`: formats, how `src/data.py` builds them, reproducibility |
| [scripts.md](scripts.md) | `scripts/pipeline.sh` (the pipeline every sbatch file runs) and `scripts/preflight.py` (GPU check) |
| [modules.md](modules.md) | map of `src/`: what each module does and how they depend on each other |
| [src/](src/) | one page per module of `src/` |

Pages of [`src/`](src/), in pipeline order:

| stage | module | page |
|---|---|---|
| conventions | `coordinates.py` | [src/coordinates.md](src/coordinates.md) |
| physics | `simulator.py` | [src/simulator.md](src/simulator.md) |
| data | `data.py` | [src/data.md](src/data.md) |
| priors | `priors.py` | [src/priors.md](src/priors.md) |
| falcon graph | `embeddings.py`, `model.py`, `precision.py` | [src/embeddings.md](src/embeddings.md), [src/model.md](src/model.md), [src/precision.md](src/precision.md) |
| stage 0 | `config.py` | [src/config.md](src/config.md) |
| after training | `run.py`, `flows.py`, `likelihood.py`, `report.py` | [src/run.md](src/run.md), [src/flows.md](src/flows.md), [src/likelihood.md](src/likelihood.md), [src/report.md](src/report.md) |
| one source | `refine.py` | [src/refine.md](src/refine.md) |
| after training | `gibbs.py`, `reconstruction.py` | [src/gibbs.md](src/gibbs.md), [src/reconstruction.md](src/reconstruction.md) |
| figures | `plot.py`, `mystyle.mplstyle` | [src/plot.md](src/plot.md) |
