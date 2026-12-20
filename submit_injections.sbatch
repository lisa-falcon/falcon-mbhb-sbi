#!/bin/bash
#SBATCH --job-name=falcon_inj
#SBATCH --account=gisr98614
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus=1
#SBATCH --mem=115G
#SBATCH --time=06:30:00
#SBATCH --signal=B:INT@900
#SBATCH --array=0-99%24
#SBATCH --output=output/slurm/inj_%A_%a.out
#SBATCH --error=output/slurm/inj_%A_%a.out
#
# The injection campaign: one injection per GPU as a Slurm array, the array index is the injection number (task 13
# runs data/injections/injection_013). Each task: falcon training (4 h) -> refinement + NIS -> final figure, with the
# Radler config (config_1src.yml) and the injection's own observation and training-noise seed (meta.json);
# injections 2, 61 and 68 with buffer.max_samples=96000, as in the paper.
#
#     python src/data.py --injections 100          # once: data/injections/ (CPU, < 1 min)
#     sbatch submit_injections.sbatch          # all 100, at most 24 at a time
#     sbatch --array=13,80 submit_injections.sbatch                     # selected injections
#     INJECTION=13 bash submit_injections.sbatch                        # one injection without Slurm
#
# Options: the environment variables of scripts/pipeline.sh. The runs go to output/injections/ (a run is ~1.2 GB and
# ~5000 files, 100 runs ~120 GB: check the quota of the disk, or export OUTPUT_BASE=<a scratch folder>).
# Result per injection: <OUTPUT_BASE>/<date>-<job>-injNNN_<stamp>/compare_1src.png, refine/summary.txt
# (+ nis_weights.npz). All injections: <OUTPUT_BASE>/report.pdf (+ report.csv), rewritten by every task when it finishes.
set -uo pipefail
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
[ -f "$REPO/scripts/pipeline.sh" ] || { echo "FATAL: submit from the repository root" >&2; exit 1; }
IDX="${INJECTION:-${SLURM_ARRAY_TASK_ID:-}}"
[ -n "$IDX" ] || { echo "FATAL: not an array task: sbatch --array=... or set INJECTION" >&2; exit 1; }
NNN="$(printf %03d "$((10#$IDX))")"
INJ="$REPO/data/injections/injection_$NNN"
[ -f "$INJ/x_obs.npy" ] && [ -f "$INJ/meta.json" ] || {
    echo "FATAL: no injection $NNN ($INJ): python src/data.py --injections 100" >&2; exit 1; }
OUTPUT_BASE="${OUTPUT_BASE:-$REPO/output/injections}"
NOISE_SEED="$(sed -n 's/.*"training_noise_seed": *\([0-9]*\).*/\1/p' "$INJ/meta.json")"
# the paper trained injections 2, 61 and 68 with a 96000-row buffer (config_1src.yml: 64000)
case "$NNN" in 002|061|068) OVERRIDES="buffer.max_samples=96000${OVERRIDES:+ $OVERRIDES}" ;; esac
export OUTPUT_BASE CONFIG="${CONFIG:-config_1src.yml}" OBSERVED="$INJ/x_obs.npy" NOISE_SEED TRUTH="$INJ/z_true.npy" OVERRIDES="${OVERRIDES:-}"
export TAG="${TAG:-inj$NNN${FRAME:+_$FRAME}}" TIMEOUT="${TIMEOUT:-14400}"
echo "[$(date +%T)] injection $NNN (training noise seed $NOISE_SEED) -> $OUTPUT_BASE"
exec bash "$REPO/scripts/pipeline.sh"
