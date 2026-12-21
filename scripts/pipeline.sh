#!/bin/bash
# The whole pipeline for ONE observation on one GPU. The submit_*.sbatch files call it; it also runs directly with
# bash on a GPU machine without Slurm.
#
#   0. training config     src/config.py derives <run>/config_frozen.yml from CONFIG (frame, fast estimator,
#                          observation, noise seed)
#   1. falcon training     python -m falcon.cli launch ... --timeout TIMEOUT, then falcon samples the posterior
#   one source (config_1src.yml: Radler, injections):
#   2. refinement + NIS    src/refine.py             -> <run>/refine/ (summary.txt, nis_weights.npz, corner_nis_vs_sbi.png)
#   3. waveforms           src/reconstruction.py     -> <run>/recon.npz (SBI and SBI + NIS; needs components.npz)
#   4. final figure        src/plot.py compare       -> <run>/compare_1src.png
#   5. injections only     src/plot.py report        -> OUTPUT_BASE/report.pdf (all finished injection runs)
#   N sources (config_2src.yml, config_3src.yml):
#   2. falcon corners      src/plot.py falcon        -> <run>/plots/
#   3. Gibbs (i-SIR)       src/gibbs.py              -> <run>/gibbs/ (summary.txt, draws.npz, MCMC ESS)
#   4. waveforms           src/reconstruction.py     -> <run>/recon.npz
#   5. final figure        src/plot.py compare       -> <run>/compare_<N>src.png
#
# Environment (all optional):
#   CONFIG          config_1src.yml | config_2src.yml | config_3src.yml (default config_1src.yml = Radler)
#   OBSERVED        observation .npy replacing the config's graph.x.observed (an injection's x_obs.npy)
#   NOISE_SEED      falcon's training-noise seed (graph.x.simulator.seed; an injection's training_noise_seed)
#   TRUTH           .npy with the true SSB parameters, for the plots (default: the z_true next to the observation)
#   OUTPUT_BASE     where the run directory goes (default <repo>/output; Slurm logs: <repo>/output/slurm)
#   TAG             run name (a timestamp is appended)
#   TIMEOUT         falcon training time [s] (default 14400; the sbatch files set their own)
#   FRAME           lframe | ssb training frame (default: the config's `frame`, lframe)
#   OVERRIDES       falcon config overrides, e.g. "graph.z.estimator.max_rounds=50"
#   SMOKE           1 = plumbing test of every stage: TIMEOUT 900, refine.py --smoke / gibbs.py --smoke, small recon
#   EXISTING_RUN    a finished falcon run directory: skip stages 0-1 and run the rest on it
#   EXISTING_RUN_JOB  Slurm job id of a training job (SKIP_POST=1): EXISTING_RUN = its run directory in OUTPUT_BASE
#   SKIP_POST       1 = stop after falcon training
#   MAX_RESUMES     relaunches of a crashed falcon training on its per-round checkpoints (3); RESUME_MIN_LEFT (300 s)
#   GIBBS_ARGS      extra src/gibbs.py arguments (e.g. "--chains 256", "--reuse-flows <dir>")
#   COMPARE_ARGS    extra src/plot.py compare arguments (e.g. "--ns ns.npz --ns-recon ns_recon.npz")
#   LAYOUT          1gpu | 2gpu (2gpu: train + proposal on one GPU, simulators + tokenizer on the other)
#   LOCAL_12GB      1 = memory settings of the 12 GB workstation runs (smaller chunks, buffer in host memory, one
#                   actor per simulator node; 3 sources also FAST_GRAPH=0 FAST_EMBED_BF16=1)
#   FALCON_PREFLIGHT_ONLY  1 = only check torch + JAX on the GPU
#   FALCON_PY       python of the environment (default: python on PATH)
#   FALCON_SRC      a falcon source directory put first on PYTHONPATH (default: the falcon-sbi installed in the
#                   environment)
#   FALCON_CUDNN_LIB  directory with libcudnn.so.9 (>= 9.8) put in front of LD_LIBRARY_PATH (JAX 0.10 needs it)
#   speed switches of src/config.py: FAST_COMPILE_EMBED (1), FAST_COMPILE_MODE (reduce-overhead), FAST_LADDER (1),
#   FROZEN_PATIENCE (5), SIM_ACTORS (2), FAST_GRAPH (1), FAST_EMBED_BF16 (0), FAST_LADDER_EXACT (0)
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 1                                   # falcon resolves ./src and ./data/... against the CWD
PY="${FALCON_PY:-$(command -v python)}"
FALCON_SRC="${FALCON_SRC:-}"
OUTPUT_BASE="${OUTPUT_BASE:-$REPO/output}"; [[ "$OUTPUT_BASE" = /* ]] || OUTPUT_BASE="$REPO/$OUTPUT_BASE"
CONFIG="${CONFIG:-config_1src.yml}"; [[ "$CONFIG" = /* ]] || CONFIG="$REPO/$CONFIG"
TIMEOUT="${TIMEOUT:-14400}"
OVERRIDES="${OVERRIDES:-}"
SMOKE="${SMOKE:-0}"
[ "$SMOKE" = "1" ] && TIMEOUT=900
TAG="${TAG:-run}$([ "$SMOKE" = "1" ] && echo _smoke)_$(date +%s)"
export FAST_COMPILE_EMBED="${FAST_COMPILE_EMBED:-1}" FAST_COMPILE_MODE="${FAST_COMPILE_MODE:-reduce-overhead}"

[ -x "$PY" ] || { echo "FATAL: no python at '$PY' -- activate the environment or export FALCON_PY" >&2; exit 1; }
if [ -n "$FALCON_SRC" ]; then
    [ -f "$FALCON_SRC/falcon/estimators/flow_matching.py" ] || {
        echo "FATAL: no falcon (with estimators/flow_matching.py) under FALCON_SRC=$FALCON_SRC" >&2; exit 1; }
fi
[ -f "$CONFIG" ] || { echo "FATAL: no config $CONFIG" >&2; exit 1; }
export PYTHONPATH="$FALCON_SRC" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
"$PY" -c "import falcon.estimators.flow_matching" 2>/dev/null || {
    echo "FATAL: $PY cannot import falcon: pip install --no-deps falcon-sbi==0.6.0a2 (README.md, Installation)" >&2; exit 1; }
FALCON_VERSION="$("$PY" -c 'import falcon; print(falcon.__version__)' 2>/dev/null)"
[ "$FALCON_VERSION" = "0.6.0a2" ] || echo "WARNING: falcon $FALCON_VERSION, not the tested falcon-sbi 0.6.0a2" \
    "(pip install --no-deps falcon-sbi==0.6.0a2)" >&2
if [ -n "${FALCON_CUDNN_LIB:-}" ]; then
    [ -f "$FALCON_CUDNN_LIB/libcudnn.so.9" ] || { echo "FATAL: no libcudnn.so.9 in FALCON_CUDNN_LIB=$FALCON_CUDNN_LIB" >&2; exit 1; }
    export LD_LIBRARY_PATH="$FALCON_CUDNN_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
mkdir -p "$OUTPUT_BASE" "$REPO/output/slurm"
stamp() { date +%T; }

# number of sources = number of estimator nodes of the config (z | z1, z2, ...)
n_sources() {
    "$PY" -c "import sys, yaml; sys.path.insert(0, 'src'); import config
print(len(config.estimator_nodes(yaml.safe_load(open(sys.argv[1]))['graph'])))" "$1"
}

# 12 GB GPU: the post-training stages (refine.py, gibbs.py) simulate in chunks of 64 rows and do the SVD's eigh on the
# CPU (the JAX workspace of larger chunks plus cuSOLVER's eigh workspace do not fit next to the flows)
if [ "${LOCAL_12GB:-0}" = "1" ]; then
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
    export REFINE_SIM_CHUNK="${REFINE_SIM_CHUNK:-64}" REFINE_EIGH_CPU="${REFINE_EIGH_CPU:-1}"
fi

if [ -n "${EXISTING_RUN_JOB:-}" ] && [ -z "${EXISTING_RUN:-}" ]; then
    EXISTING_RUN="$(ls -d "$OUTPUT_BASE"/*-"$EXISTING_RUN_JOB"-* 2>/dev/null | tail -1)"
    [ -n "$EXISTING_RUN" ] || { echo "FATAL: no run directory of Slurm job $EXISTING_RUN_JOB in $OUTPUT_BASE" >&2; exit 1; }
fi
if [ -n "${EXISTING_RUN:-}" ]; then
    RUNDIR="$EXISTING_RUN"; [[ "$RUNDIR" = /* ]] || RUNDIR="$REPO/$RUNDIR"
    ls "$RUNDIR"/samples/posterior/*.npz >/dev/null 2>&1 || {
        echo "FATAL: EXISTING_RUN=$EXISTING_RUN is not a finished falcon run (no samples/posterior/*.npz)" >&2; exit 1; }
    TRAIN_CONFIG="$RUNDIR/config_frozen.yml"; [ -f "$TRAIN_CONFIG" ] || TRAIN_CONFIG="$RUNDIR/config.yml"
    NSRC="$(n_sources "$TRAIN_CONFIG")" || exit 1
    echo "[$(stamp)] EXISTING_RUN: stages 0-1 skipped; $NSRC source(s), run $RUNDIR"
else
    NSRC="$(n_sources "$CONFIG")" || { echo "FATAL: cannot read the estimator nodes of $CONFIG" >&2; exit 1; }
    # ---- local 12 GB GPU profile (the workstation runs of the paper) ----------------------------------------------
    if [ "${LOCAL_12GB:-0}" = "1" ]; then
        export SIM_ACTORS="${SIM_ACTORS:-1}"
        if [ "$NSRC" = "1" ]; then
            OVERRIDES="graph.z.estimator.cache_on_device=false $OVERRIDES"
        else
            if [ "$NSRC" -ge 3 ]; then vb=512; ec=64; fc=2048; tc=32; export FAST_GRAPH="${FAST_GRAPH:-0}" FAST_EMBED_BF16="${FAST_EMBED_BF16:-1}"
            else vb=1024; ec=128; fc=4096; tc=64; fi
            node_opts=""
            for k in $(seq 1 "$NSRC"); do
                node_opts="$node_opts graph.z$k.estimator.cache_on_device=false graph.z$k.estimator.val_batch_size=$vb"
                node_opts="$node_opts graph.z$k.estimator.embed_chunk=$ec graph.z$k.estimator.eval_chunk=$fc"
            done
            OVERRIDES="graph.s.simulator.chunk=32 graph.tokens.sample_chunk_size=$tc$node_opts $OVERRIDES"
        fi
    fi
    if [ "${LAYOUT:-1gpu}" = "2gpu" ]; then
        OVERRIDES="$OVERRIDES graph.z.ray.num_train_gpus=0.5 graph.z.ray.num_sample_gpus=0.5 \
graph.z.ray.num_train_cpus=12 graph.z.ray.num_sample_cpus=8 \
graph.s.ray.num_sample_gpus=0.34 graph.x.ray.num_sample_gpus=0.33 graph.tokens.ray.num_sample_gpus=0.33"
    fi

    # ---- 0. training config ---------------------------------------------------------------------------------------
    RUNDIR="$OUTPUT_BASE/$(date +%y%m%d-%H%M%S)-${SLURM_JOB_ID:-x}-$TAG"
    TRAIN_CONFIG="$RUNDIR/config_frozen.yml"
    mkdir -p "$RUNDIR"
    "$PY" src/config.py "$CONFIG" "$TRAIN_CONFIG" || {
        rm -f -- "$TRAIN_CONFIG"; rmdir -- "$RUNDIR" 2>/dev/null
        echo "FATAL: could not derive the training config" >&2; exit 1; }

    # ---- 1. falcon training ---------------------------------------------------------------------------------------
    export XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
    export TMPDIR="/tmp/h${SLURM_JOB_ID:-$$}" RAY_TMPDIR="/tmp/r${SLURM_JOB_ID:-$$}"   # Ray: AF_UNIX paths <= 107 bytes
    # library caches (wandb, torch hub; nothing the pipeline needs to keep) go to the job's scratch, not to $HOME
    export XDG_CACHE_HOME="$TMPDIR/cache" WANDB_CACHE_DIR="$TMPDIR/cache/wandb" TORCH_HOME="$TMPDIR/cache/torch"
    mkdir -p "$XDG_CACHE_HOME" "$WANDB_CACHE_DIR" "$TORCH_HOME" "$TMPDIR" "$RAY_TMPDIR"
    # both temp folders are removed when the pipeline exits; after a failure Ray's (often GB-sized) logs are kept for
    # debugging the actors. A SIGKILL (e.g. Slurm's hard time limit) skips this.
    cleanup_tmp() {
        local status=$?
        case "$TMPDIR" in /tmp/h?*) rm -rf -- "$TMPDIR" ;; esac
        if [ "$status" -eq 0 ]; then
            case "$RAY_TMPDIR" in /tmp/r?*) rm -rf -- "$RAY_TMPDIR" ;; esac
        else
            echo "[$(stamp)] exit status $status: Ray logs kept in $RAY_TMPDIR (delete them when done)" >&2
        fi
    }
    trap cleanup_tmp EXIT
    echo "[$(stamp)] config $CONFIG ($NSRC source(s)) -> $TRAIN_CONFIG"
    echo "[$(stamp)] run dir $RUNDIR; timeout ${TIMEOUT}s; overrides: ${OVERRIDES:-none}"
    echo "[$(stamp)] falcon $("$PY" -c 'import falcon; print(falcon.__version__, falcon.__file__)' 2>/dev/null)"
    nvidia-smi -L || true
    "$PY" scripts/preflight.py || { echo "FATAL: GPU preflight failed" >&2; exit 1; }
    [ "${FALCON_PREFLIGHT_ONLY:-0}" = "1" ] && { echo "[$(stamp)] preflight passed."; exit 0; }

    # Stopping: falcon's --timeout ends training gracefully and then samples the posterior. A SIGINT/TERM/USR1 (Slurm's
    # --signal) is forwarded ONCE: a second SIGINT would kill falcon during posterior sampling.
    FALCON_PID=""; STOPPED=0
    graceful() {
        [ "$STOPPED" = "1" ] && return
        STOPPED=1
        echo "[$(stamp)] GRACEFUL STOP: SIGINT -> falcon pid $FALCON_PID (posterior sampling starts now)"
        [ -n "$FALCON_PID" ] && kill -INT "$FALCON_PID" 2>/dev/null
    }
    trap graceful INT TERM USR1
    # Auto-resume: falcon writes graph/<node>/best_state.npz after every round that changed it, and a launch on the
    # same run directory continues from it (a fresh buffer is drawn from the saved proposals). A crashed launch (e.g.
    # CUDA OOM) is relaunched in this job with the training time left, at most MAX_RESUMES times.
    DEADLINE=$(( $(date +%s) + TIMEOUT )); TRY=0
    has_ckpt() { ls "$RUNDIR"/graph/z*/best_state.npz >/dev/null 2>&1; }
    while :; do
        left=$(( DEADLINE - $(date +%s) ))
        # shellcheck disable=SC2086
        "$PY" -m falcon.cli launch --no-interactive -c "$RUNDIR/config_frozen.yml" -o "$RUNDIR" --timeout "$left" $OVERRIDES &
        FALCON_PID=$!
        while kill -0 "$FALCON_PID" 2>/dev/null; do sleep 15; done    # poll: a trap would make `wait` return early
        wait "$FALCON_PID"; FALCON_STATUS=$?
        [ "$FALCON_STATUS" -eq 0 ] && break
        left=$(( DEADLINE - $(date +%s) ))
        if [ "$STOPPED" = "1" ] || ! has_ckpt || [ "$TRY" -ge "${MAX_RESUMES:-3}" ] || [ "$left" -lt "${RESUME_MIN_LEFT:-300}" ]; then
            break
        fi
        TRY=$((TRY + 1))
        echo "[$(stamp)] AUTO-RESUME $TRY/${MAX_RESUMES:-3}: falcon exited with status $FALCON_STATUS; relaunching on" \
             "the per-round checkpoints with ${left}s of training left"
        export RAY_TMPDIR="/tmp/r${SLURM_JOB_ID:-$$}_$TRY"; mkdir -p "$RAY_TMPDIR"
        sleep 30                                                       # let the crashed actors release the GPU
        [ "$STOPPED" = "1" ] && break
    done
    # training stopped without posterior samples (e.g. a stop signal after a crash): sample from the checkpoints
    if ! ls "$RUNDIR"/samples/posterior/*.npz >/dev/null 2>&1 && has_ckpt; then
        echo "[$(stamp)] no posterior samples after training: sampling from the checkpoints"
        "$PY" -m falcon.cli sample posterior -c "$RUNDIR/config_frozen.yml" -o "$RUNDIR" $OVERRIDES && FALCON_STATUS=0
    fi
    trap - INT TERM USR1
    echo "[$(stamp)] falcon exited with status $FALCON_STATUS; posterior files: $(ls "$RUNDIR"/samples/posterior/*.npz 2>/dev/null | wc -l)"
    grep -ah "ACCEPTED\|REJECTED" "$RUNDIR"/graph/z*/train/output.log 2>/dev/null | tail -3 | sed 's/^/    /'
    if [ "$FALCON_STATUS" -ne 0 ] || ! ls "$RUNDIR"/samples/posterior/*.npz >/dev/null 2>&1; then
        echo "FATAL: falcon training failed (status $FALCON_STATUS)" >&2; exit 1
    fi
fi
[ "${SKIP_POST:-0}" = "1" ] && { echo "[$(stamp)] SKIP_POST=1: done, $RUNDIR"; exit 0; }

# ---- truth for the plots: TRUTH, else the z_true next to the observation ------------------------------------------
obs="$(sed -n 's/^ *observed: *//p' "$RUNDIR/config_frozen.yml" 2>/dev/null | head -1 | tr -d "'\"")"
[[ -z "$obs" || "$obs" = /* ]] || obs="$REPO/$obs"
if [ -z "${TRUTH:-}" ]; then
    for cand in "$(dirname "$obs")/z_true.npy" "$(dirname "$obs")/z_true_1d.npy"; do
        [ -n "$obs" ] && [ -f "$cand" ] && { TRUTH="$cand"; break; }
    done
fi
echo "[$(stamp)] truth: ${TRUTH:-none}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=8

if [ "$NSRC" = "1" ]; then
    # ---- 2. refinement + NIS (single source) ----------------------------------------------------------------------
    RDIR="$RUNDIR/refine"; RARGS=""
    [ "$SMOKE" = "1" ] && { RDIR="$RUNDIR/refine_smoke"; RARGS="--smoke --out $RDIR"; }
    echo "[$(stamp)] stage 2: refinement + NIS (src/refine.py) -> $RDIR"
    # shellcheck disable=SC2086
    "$PY" -B src/refine.py --run-dir "$RUNDIR" ${TRUTH:+--truth "$TRUTH"} $RARGS || {
        echo "FATAL: refinement failed; the falcon run is complete: $RUNDIR" >&2; exit 1; }
    # ---- 3-4. waveform reconstruction and final figure (need the data set's components.npz: src/data.py) ---------
    RECON="$RUNDIR/recon.npz"; RECON_ARGS=""; FIG="$RUNDIR/compare_1src.png"
    [ "$SMOKE" = "1" ] && { RECON="$RUNDIR/recon_smoke.npz"; RECON_ARGS="--n 40 --batch 20"; FIG="$RUNDIR/compare_1src_smoke.png"; }
    if [ -n "${obs:-}" ] && [ ! -f "$(dirname "$obs")/components.npz" ]; then
        echo "WARNING: no $(dirname "$obs")/components.npz (the injected signal; python src/data.py --radler or" \
             "--injections builds it): no waveform reconstruction and final figure. Results: $RDIR" >&2
        exit 0
    fi
    echo "[$(stamp)] stage 3: posterior waveform reconstruction (src/reconstruction.py) -> $RECON"
    for try in 1 2; do                                 # a rare JAX/torch start-up hang: bounded, retried once
        # shellcheck disable=SC2086
        timeout 1800 "$PY" -B src/reconstruction.py --run-dir "$RUNDIR" --refine-dir "$RDIR" --out "$RECON" $RECON_ARGS \
            && break
        echo "WARNING: reconstruction attempt $try failed" >&2
    done
    echo "[$(stamp)] stage 4: final figure (src/plot.py compare ${COMPARE_ARGS:-}) -> $FIG"
    # shellcheck disable=SC2086
    "$PY" -B src/plot.py compare --run-dir "$RUNDIR" --refine-dir "$RDIR" --recon "$RECON" --out "$FIG" ${COMPARE_ARGS:-} \
        || echo "WARNING: final figure failed; the refinement results are complete: $RDIR" >&2
    # ---- 5. injections: the campaign report over every finished injection run in OUTPUT_BASE ---------------------
    if [ "$SMOKE" != "1" ] && [ -n "${obs:-}" ] && [ -f "$(dirname "$obs")/meta.json" ]; then
        echo "[$(stamp)] stage 5: injection report (src/plot.py report) -> $OUTPUT_BASE/report.pdf"
        "$PY" -B src/plot.py report --runs "$OUTPUT_BASE" || echo "WARNING: injection report failed" >&2
    fi
    echo "[$(stamp)] done: $RDIR/summary.txt, $FIG"
    exit 0
fi

# ---- 2-5. multi-source: falcon corners -> Gibbs -> waveforms -> figure ---------------------------------------------
echo "[$(stamp)] stage 2: falcon posterior corners (src/plot.py falcon)"
"$PY" -B src/plot.py falcon --run-dir "$RUNDIR" ${TRUTH:+--truth "$TRUTH"} || echo "WARNING: falcon corners failed" >&2
GDIR="$RUNDIR/gibbs"; GARGS=""; RECON_ARGS=""; FIG="$RUNDIR/compare_${NSRC}src.png"; RECON="$RUNDIR/recon.npz"
if [ "$SMOKE" = "1" ]; then
    GDIR="$RUNDIR/gibbs_smoke"; GARGS="--smoke"; RECON="$RUNDIR/recon_smoke.npz"
    RECON_ARGS="--n 40 --batch 20"; FIG="$RUNDIR/compare_${NSRC}src_smoke.png"
fi
echo "[$(stamp)] stage 3: Gibbs (i-SIR) block sampling (src/gibbs.py $GARGS ${GIBBS_ARGS:-}) -> $GDIR"
# shellcheck disable=SC2086
"$PY" -B src/gibbs.py --run-dir "$RUNDIR" --out "$GDIR" $GARGS ${GIBBS_ARGS:-} || {
    echo "FATAL: Gibbs sampling failed; the falcon run is complete: $RUNDIR" >&2; exit 1; }
echo "[$(stamp)] stage 4: posterior waveform reconstruction (src/reconstruction.py) -> $RECON"
for try in 1 2; do                                     # a rare JAX/torch start-up hang: bounded, retried once
    # shellcheck disable=SC2086
    timeout 1800 "$PY" -B src/reconstruction.py --run-dir "$RUNDIR" --gibbs-dir "$GDIR" --out "$RECON" $RECON_ARGS && break
    echo "WARNING: reconstruction attempt $try failed" >&2
done
echo "[$(stamp)] stage 5: comparison figure (src/plot.py compare ${COMPARE_ARGS:-}) -> $FIG"
# shellcheck disable=SC2086
"$PY" -B src/plot.py compare --run-dir "$RUNDIR" --gibbs-dir "$GDIR" --recon "$RECON" --out "$FIG" ${COMPARE_ARGS:-} || {
    echo "FATAL: comparison figure failed" >&2; exit 1; }
cat "$GDIR/summary.txt" 2>/dev/null
echo "[$(stamp)] done: $FIG"
