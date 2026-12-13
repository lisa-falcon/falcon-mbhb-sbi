#!/bin/bash
#SBATCH --job-name=falcon_3src
#SBATCH --account=gisr98614
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus=1
#SBATCH --mem=115G
#SBATCH --time=11:00:00
#SBATCH --signal=B:INT@900
#SBATCH --output=output/slurm/3src_%j.out
#SBATCH --error=output/slurm/3src_%j.out
#
# 3 overlapping MBHB signals in one day (data/three_source_ovl: Radler + injection(s), mergers 30 min apart), the
# whole pipeline in one job (config_3src.yml: one estimator node per source, ordered by t_c):
#   1. falcon training + posterior sampling (TIMEOUT 23400 s)
#   2. falcon corners             -> <run>/plots/
#   3. Gibbs (i-SIR) sampling      -> <run>/gibbs/ (one fresh flow per source, 512 chains x 120 sweeps; MCMC ESS)
#   4. posterior waveforms        -> <run>/recon.npz
#   5. FINAL FIGURE               -> <run>/compare_3src.png (SBI vs Gibbs corner + waveform reconstruction)
#
#     python src/data.py --sources 3            # once: data/three_source_ovl/ (CPU, ~1 min)
#     sbatch submit_3src.sbatch
#     export SMOKE=1; sbatch --export=ALL --time=01:00:00 submit_3src.sbatch             # plumbing test
#     export EXISTING_RUN=output/<run>; sbatch --export=ALL --time=03:00:00 submit_3src.sbatch   # stages 2-5 only
#
# Options: the environment variables of scripts/pipeline.sh (GIBBS_ARGS, COMPARE_ARGS, LOCAL_12GB, ...).
set -uo pipefail
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
[ -f "$REPO/scripts/pipeline.sh" ] || { echo "FATAL: submit from the repository root" >&2; exit 1; }
[ -f "$REPO/data/three_source_ovl/x_obs.npy" ] || { echo "FATAL: no observation: python src/data.py --sources 3" >&2; exit 1; }
export CONFIG="${CONFIG:-config_3src.yml}" TAG="${TAG:-3src_ovl${FRAME:+_$FRAME}}" TIMEOUT="${TIMEOUT:-23400}"
exec bash "$REPO/scripts/pipeline.sh"
