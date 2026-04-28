#!/bin/bash
# =============================================================================
# submit_build_full_catalog.sh — submit build_full_catalog.sh to SLURM
#
# Wraps the per-institution build loop in a SLURM job. The build is
# single-process serial. With Phase 2C's dask-backed load+rechunk retry,
# ZEP003-affected groups (Ai2 day, Google day, ArchesWeather Gen-V2
# aimip-era5-p2k day — ~53 groups) take ~1–2 min each instead of failing,
# so total cold walltime is ~3 hours.
#
# Memory: an earlier shared-partition run with 16 GB OOM'd because the
# retry path's eager loadable_variables materialised whole 4D variables
# into RAM. After the dask-backed rewrite + skipping the kerchunk JSON
# sidecar for ZEP003 groups, peak RSS for Ai2 day drops to ~2 GB. Still
# we now run on compute exclusive (256 GB / 128 cores) for safety
# margin and to let dask use multiple workers if needed.
# Resubmits are safe: build_full_catalog.sh passes --resume by default.
#
# Usage:
#   bash submit_build_full_catalog.sh                      # submit
#   bash submit_build_full_catalog.sh --dry-run            # show sbatch cmd
#   bash submit_build_full_catalog.sh -- --no-resume       # force full rebuild
#   bash submit_build_full_catalog.sh -- --emit-prod       # also emit s3 YAMLs
#   bash submit_build_full_catalog.sh -- --institutions Ai2,DLESyM
#
# Env overrides:
#   PARTITION       SLURM partition (default: compute, exclusive)
#   TIME_LIMIT      walltime (default: 04:00:00; ~3 h cold run + buffer)
#   ACCOUNT         SLURM account (default: ab0995)
#   CONDA_ENV       env to activate (default: aimip-virt)
#   CONDA_BASE      mambaforge root (default: /work/ab0995/a270088/mambaforge)
#   DEPENDENCY      e.g. afterok:JOBID — submit chained after another job
# =============================================================================

set -euo pipefail

# --- Config -----------------------------------------------------------------
PARTITION="${PARTITION:-compute}"
TIME_LIMIT="${TIME_LIMIT:-04:00:00}"
ACCOUNT="${ACCOUNT:-ab0995}"
CONDA_ENV="${CONDA_ENV:-aimip-virt}"
CONDA_BASE="${CONDA_BASE:-/work/ab0995/a270088/mambaforge}"

# --- Paths ------------------------------------------------------------------
WORK_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_SCRIPT="${WORK_DIR}/build_full_catalog.sh"
LOG_DIR="${WORK_DIR}/logs"

# --- Parse flags ------------------------------------------------------------
DRY_RUN=false
PASSTHROUGH=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) DRY_RUN=true; shift ;;
        --) shift; PASSTHROUGH=("$@"); break ;;
        -h|--help)
            sed -n '2,/^# ===/p' "$0" | sed 's/^# \?//'
            exit 0
            ;;
        *) echo "Unknown argument: $1 (use '-- <args>' to pass through to build_full_catalog.sh)"; exit 1 ;;
    esac
done

# --- Validate ---------------------------------------------------------------
if [[ ! -f "$BUILD_SCRIPT" ]]; then
    echo "ERROR: build script not found: $BUILD_SCRIPT" >&2
    exit 1
fi
mkdir -p "$LOG_DIR"

JOB_NAME="aimip_build"
LOG_OUT="${LOG_DIR}/${JOB_NAME}_%j.out"
LOG_ERR="${LOG_DIR}/${JOB_NAME}_%j.err"

SLURM_OPTS=(
    --partition="$PARTITION"
    --account="$ACCOUNT"
    --nodes=1
    --ntasks-per-node=128
    --exclusive
    --time="$TIME_LIMIT"
    --mail-type=FAIL
    --job-name="$JOB_NAME"
    --output="$LOG_OUT"
    -e "$LOG_ERR"
)

# Optional dependency: DEPENDENCY=JOBID or DEPENDENCY=afterok:JOBID[:JOBID...]
if [[ -n "${DEPENDENCY:-}" ]]; then
    if [[ "$DEPENDENCY" == *:* ]]; then
        SLURM_OPTS+=(--dependency="$DEPENDENCY")
    else
        SLURM_OPTS+=(--dependency="afterok:$DEPENDENCY")
    fi
fi

# Pass-through args go to build_full_catalog.sh (e.g. --no-resume, --emit-prod)
PASS_ARGS="${PASSTHROUGH[*]:-}"

WRAP_CMD="set -euo pipefail; \
source ${CONDA_BASE}/etc/profile.d/conda.sh && \
conda activate ${CONDA_ENV} && \
bash ${BUILD_SCRIPT} ${PASS_ARGS}"

if $DRY_RUN; then
    echo "[DRY-RUN] sbatch ${SLURM_OPTS[*]} --wrap=\"${WRAP_CMD}\""
else
    sbatch "${SLURM_OPTS[@]}" --wrap="$WRAP_CMD"
fi

# --- Summary ----------------------------------------------------------------
echo
echo "=============================="
if $DRY_RUN; then
    echo "DRY RUN — no job submitted"
fi
echo "Partition:      $PARTITION (exclusive, 128 cores, ~256 GB)"
echo "Time limit:     $TIME_LIMIT"
echo "Conda env:      $CONDA_ENV"
echo "Build script:   $BUILD_SCRIPT"
echo "Log directory:  $LOG_DIR"
echo "Passthrough:    ${PASS_ARGS:-<none>}"
echo "=============================="
