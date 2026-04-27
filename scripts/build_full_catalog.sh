#!/usr/bin/env bash
# Build the full AIMIP catalog (icechunk + kerchunk JSON for AI; NetCDFSource
# entries for reference). Designed to be safe to re-run: passes --resume so
# already-built groups are skipped (per the 4-condition validity check in
# aimip_catalog.cli.is_valid_resume).
#
# Cold-build estimate (no resume, all 239 AI stores + 39 reference files):
# ~3 hours on a node with normal S3 access to s3.eu-dkrz-1.dkrz.cloud.
# Of that, ~95 min for the bulk of fully-virtual groups + ~60-90 min for
# the ~53 ZEP003-affected groups (Ai2 day, Google day, etc.) that
# Phase 2C builds via load+rechunk (uses dask, takes ~1-2 min/group).
# Re-runs after `mc mirror` are typically minutes (only changed groups rebuild).
#
# Usage:
#   bash scripts/build_full_catalog.sh
#   bash scripts/build_full_catalog.sh --no-resume      # force full rebuild
#   bash scripts/build_full_catalog.sh --emit-prod      # also re-emit YAMLs
#                                                       #   with s3:// URLs
#                                                       #   for production use
#
# Environment overrides (defaults match the project layout):
#   MIRROR_ROOT      raw NetCDFs (default: /work/ab0995/a270088/AIMIP/minio_copy/ai-mip)
#   CATALOG_ROOT     output catalog (default: $MIRROR_ROOT/catalog)
#   ENV_NAME         mamba env (default: aimip-virt)
#   S3_CATALOG_ROOT  prod URL root for --emit-prod (default: s3://ai-mip/catalog)
#   S3_REF_ROOT      prod URL root for reference data (default: s3://ai-mip)
#
# This script does NOT push to S3. After a successful local build, run mc
# mirror manually (see docs/known_limitations.md § Update workflow).

set -euo pipefail

# ---- defaults --------------------------------------------------------------

MIRROR_ROOT="${MIRROR_ROOT:-/work/ab0995/a270088/AIMIP/minio_copy/ai-mip}"
CATALOG_ROOT="${CATALOG_ROOT:-$MIRROR_ROOT/catalog}"
ENV_NAME="${ENV_NAME:-aimip-virt}"
S3_CATALOG_ROOT="${S3_CATALOG_ROOT:-s3://ai-mip/catalog}"
S3_REF_ROOT="${S3_REF_ROOT:-s3://ai-mip}"

RESUME_FLAG="--resume"
EMIT_PROD=0
INSTITUTIONS=(Ai2 ArchesWeather DLESyM Google NVIDIA UMD-PARETO)

# ---- arg parse -------------------------------------------------------------

while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-resume)  RESUME_FLAG=""; shift ;;
        --emit-prod)  EMIT_PROD=1; shift ;;
        --institutions)
            shift
            IFS=',' read -ra INSTITUTIONS <<< "$1"
            shift
            ;;
        -h|--help)
            sed -n '2,/^$/p' "$0"
            exit 0
            ;;
        *)
            echo "unknown arg: $1" >&2
            exit 2
            ;;
    esac
done

# ---- pre-flight ------------------------------------------------------------

if ! command -v mamba > /dev/null; then
    echo "mamba not on PATH; aborting" >&2
    exit 1
fi

for var in AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN; do
    if [[ -n "${!var:-}" ]]; then
        echo "WARN: \$${var} is set; build expects anonymous S3 reads." >&2
        echo "       Unset it if unintentional." >&2
    fi
done

mkdir -p "$CATALOG_ROOT"

echo "============================================================"
echo "AIMIP full-catalog build"
echo "  mirror_root      : $MIRROR_ROOT"
echo "  catalog_root     : $CATALOG_ROOT"
echo "  env              : $ENV_NAME"
echo "  resume           : ${RESUME_FLAG:-(no resume — full rebuild)}"
echo "  institutions     : ${INSTITUTIONS[*]}"
echo "  emit_prod_yamls  : ${EMIT_PROD}"
echo "============================================================"

t_start_total=$(date +%s)

# ---- AI catalog: per-institution serial build ------------------------------
# Per-institution loop, not one big run, so a failure in one institution doesn't
# block the others — each get_resume continues from where it left off on rerun.

for inst in "${INSTITUTIONS[@]}"; do
    echo
    echo "----- $inst -----"
    t_inst=$(date +%s)
    mamba run -n "$ENV_NAME" aimip-build \
        --scope ai \
        --filter "$inst" \
        --mirror-root "$MIRROR_ROOT" \
        --catalog-root "$CATALOG_ROOT" \
        --store-url-root "file://$CATALOG_ROOT" \
        $RESUME_FLAG \
        || echo "WARN: aimip-build returned non-zero for $inst (some groups failed; check ${CATALOG_ROOT}/_build_log.jsonl)"
    echo "  $inst elapsed: $(( $(date +%s) - t_inst )) s"
done

# ---- Reference catalog (ERA5 + GPCP-SG) -----------------------------------

echo
echo "----- reference (ERA5 + GPCP-SG) -----"
mamba run -n "$ENV_NAME" aimip-build \
    --scope reference \
    --mirror-root "$MIRROR_ROOT" \
    --catalog-root "$CATALOG_ROOT" \
    --store-url-root "file://$MIRROR_ROOT"

# ---- Optional: re-emit YAMLs pointing at production s3:// URLs -------------

if [[ "$EMIT_PROD" -eq 1 ]]; then
    echo
    echo "----- re-emit YAMLs with production s3:// URLs -----"
    mamba run -n "$ENV_NAME" aimip-build \
        --scope ai \
        --emit-only \
        --mirror-root "$MIRROR_ROOT" \
        --catalog-root "$CATALOG_ROOT" \
        --store-url-root "$S3_CATALOG_ROOT"

    mamba run -n "$ENV_NAME" aimip-build \
        --scope reference \
        --mirror-root "$MIRROR_ROOT" \
        --catalog-root "$CATALOG_ROOT" \
        --store-url-root "$S3_REF_ROOT"
fi

# ---- Summary ---------------------------------------------------------------

t_total=$(( $(date +%s) - t_start_total ))
echo
echo "============================================================"
echo "build complete."
echo "  total elapsed: ${t_total} s ($(( t_total / 60 )) min)"
echo "  catalog at:    $CATALOG_ROOT"
echo "  build log:     $CATALOG_ROOT/_build_log.jsonl"
echo
if [[ -f "$CATALOG_ROOT/_build_log.jsonl" ]]; then
    failed=$(grep -c '"status": "failed"' "$CATALOG_ROOT/_build_log.jsonl" 2>/dev/null || echo 0)
    echo "  failed groups (cumulative across all runs): $failed"
    if [[ "$failed" -gt 0 ]]; then
        echo "  inspect with: jq 'select(.status==\"failed\")' $CATALOG_ROOT/_build_log.jsonl"
    fi
fi
echo
echo "next steps:"
echo "  - inspect with: tree -L 4 $CATALOG_ROOT/CMIP6 | head -40"
echo "  - sanity-check one store: see docs/usage.md"
if [[ "$EMIT_PROD" -ne 1 ]]; then
    echo "  - to emit production-URL YAMLs:"
    echo "      bash $0 --emit-prod"
fi
echo "  - to publish to s3://ai-mip/catalog/ (requires write creds):"
echo "      mc mirror $CATALOG_ROOT/ <alias>/ai-mip/catalog/ --overwrite --remove"
echo "============================================================"
