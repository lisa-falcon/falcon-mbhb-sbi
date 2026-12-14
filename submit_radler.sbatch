#!/bin/bash
#SBATCH --job-name=falcon_radler
#SBATCH --account=gisr98614
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus=1
#SBATCH --mem=115G
#SBATCH --time=06:30:00
#SBATCH --signal=B:INT@900
#SBATCH --output=output/slurm/radler_%j.out
#SBATCH --error=output/slurm/radler_%j.out
#
# Radler (LDC1-1 MBHB, one day): falcon training (4 h) -> refinement + NIS -> final figure. Submit from the repository
# root (the log path above is relative to it); adapt --account / --partition to your cluster:
#
#     python src/data.py --radler                 # once: data/radler/ (CPU, ~1 min; README: the two LDC files)
#     sbatch submit_radler.sbatch
#     export FRAME=ssb; sbatch --export=ALL submit_radler.sbatch       # options: export them, then --export=ALL
#     export SMOKE=1; sbatch --export=ALL --time=00:45:00 submit_radler.sbatch     # plumbing test of all stages
#     bash submit_radler.sbatch                                         # a GPU machine without Slurm
#
# Options: the environment variables of scripts/pipeline.sh (TIMEOUT, FRAME, OVERRIDES, EXISTING_RUN, ...).
# Result: output/<date>-<job>-radler_<stamp>/compare_1src.png (corner + waveforms, as in the paper) and
#         refine/summary.txt (+ nis_weights.npz, corner_nis_vs_sbi.png).
set -uo pipefail
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
[ -f "$REPO/scripts/pipeline.sh" ] || { echo "FATAL: submit from the repository root" >&2; exit 1; }
[ -f "$REPO/data/radler/x_obs_ours_1d.npy" ] || { echo "FATAL: no Radler data: python src/data.py --radler" >&2; exit 1; }
export CONFIG="${CONFIG:-config_1src.yml}" TAG="${TAG:-radler${FRAME:+_$FRAME}}" TIMEOUT="${TIMEOUT:-14400}"
exec bash "$REPO/scripts/pipeline.sh"
