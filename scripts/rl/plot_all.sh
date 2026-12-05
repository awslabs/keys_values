#!/usr/bin/env bash
# Sync the dense vs H2O GRPO run data from S3 (read only, checkpoints
# excluded) and regenerate every figure, table and CAPTIONS.md.
#
#   BUCKET=s3://<bucket>/<prefix> scripts/rl/plot_all.sh <out_dir> [data_dir]
#   scripts/rl/plot_all.sh --no-sync <out_dir> [data_dir]
#
# data_dir defaults to <out_dir>/data. Environment:
#   BUCKET (required unless --no-sync): S3 prefix holding one directory per
#     run, named as in the specs.
#   SYNC_PREFIXES (optional): space-separated sub-prefixes of BUCKET that are
#     synced whole first, for runs grouped below BUCKET (e.g. "groupA groupB").
#   PYTHON (default <repo>/keyval_venv/bin/python).
# The AWS CLI uses its usual credential and region resolution (AWS_PROFILE,
# AWS_REGION, ~/.aws/config).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SYNC=1
if [[ "${1:-}" == "--no-sync" ]]; then
  SYNC=0
  shift
fi
if [[ $# -lt 1 ]]; then
  sed -n '2,15p' "$0"
  exit 2
fi
OUT="$1"
DATA="${2:-$OUT/data}"
PYTHON="${PYTHON:-$REPO/keyval_venv/bin/python}"
SPECS=("$REPO/scripts/rl/plot_spec_p5b.json" "$REPO/scripts/rl/plot_spec_l40s.json")
if [[ $SYNC -eq 1 ]]; then
  if [[ -z "${BUCKET:-}" ]]; then
    echo "BUCKET is not set (e.g. BUCKET=s3://<bucket>/<prefix>); or pass --no-sync." >&2
    exit 2
  fi
  BUCKET="${BUCKET%/}"
  if ! aws sts get-caller-identity >/dev/null 2>&1; then
    echo "AWS credentials are not valid; refresh them and retry." >&2
    exit 1
  fi
  mkdir -p "$DATA"
  SNAP="$(date -u +%Y-%m-%dT%H:%MZ)"
  for prefix in ${SYNC_PREFIXES:-}; do
    aws s3 sync "$BUCKET/$prefix/" "$DATA/$prefix/" --exclude '*.pt' \
      --only-show-errors
  done
  # Every run named in the specs (training runs and eval-only jobs) that was
  # not just synced under one of SYNC_PREFIXES, if it exists in S3. Runs at
  # the top level are re-synced (incrementally) on every invocation.
  NAMES="$("$PYTHON" - "${SPECS[@]}" <<'EOF'
import json, sys
names = []
for path in sys.argv[1:]:
    for exp in json.load(open(path))["experiments"]:
        for arm in exp["arms"]:
            names += [r["name"] for r in arm.get("runs", [])]
        names += [x["run"] for x in exp.get("extra_evals", [])]
print("\n".join(dict.fromkeys(names)))
EOF
)"
  while IFS= read -r name; do
    [[ -z "$name" ]] && continue
    in_prefix=0
    for prefix in ${SYNC_PREFIXES:-}; do
      if [[ -d "$DATA/$prefix/$name" ]]; then
        in_prefix=1
        break
      fi
    done
    [[ $in_prefix -eq 1 ]] && continue
    if aws s3 ls "$BUCKET/$name/" >/dev/null 2>&1; then
      aws s3 sync "$BUCKET/$name/" "$DATA/$name/" --exclude '*.pt' \
        --only-show-errors
    else
      echo "note: $BUCKET/$name/ not in S3 (yet)"
    fi
  done <<< "$NAMES"
  echo "$SNAP" > "$DATA/SNAPSHOT"
  echo "synced to $DATA (snapshot $SNAP)"
fi
ARGS=()
for s in "${SPECS[@]}"; do
  ARGS+=(--spec "$s")
done
"$PYTHON" "$REPO/scripts/rl/plot_runs.py" --data "$DATA" --out "$OUT" "${ARGS[@]}"
