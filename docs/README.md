# Documentation

Installation and run commands are in the repository [README](../README.md).

| page | contents |
|---|---|
| [pipelines.md](pipelines.md) | the four pipelines: what each stage does, what it produces, run times |
| [scripts.md](scripts.md) | `scripts/pipeline.sh` and `scripts/preflight.py`; all environment variables |
| [data.md](data.md) | the observations in `data/`: format, contents, seeds |
| [modules.md](modules.md) | map of `src/`: one line per module and their imports |

One page per module of `src/`, in pipeline order:

| part | pages |
|---|---|
| conventions and physics | [coordinates](src/coordinates.md), [simulator](src/simulator.md), [likelihood](src/likelihood.md) |
| data | [data](src/data.md) |
| falcon graph | [priors](src/priors.md), [embeddings](src/embeddings.md), [model](src/model.md), [precision](src/precision.md) |
| stage 0 | [config](src/config.md) |
| reading a run | [run](src/run.md), [flows](src/flows.md), [report](src/report.md) |
| one source, stage 2 | [refine](src/refine.md) |
| N sources, stage 3 | [gibbs](src/gibbs.md) |
| waveforms and figures | [reconstruction](src/reconstruction.md), [plot](src/plot.md) |
