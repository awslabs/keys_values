#!/usr/bin/env bash
# Sync the dense vs H2O GRPO run data from S3 (read only, checkpoints
# excluded) and regenerate every figure, table and CAPTIONS.md.
#
#   scripts/rl/plot_all.sh <out_dir> [data_dir]      # sync, then plot
#   scripts/rl/plot_all.sh --no-sync <out_dir> [data_dir]
#
# data_dir defaults to <repo>/.agents/plots/data. Environment:
#   AWS_PROFILE (default mjerge-Admin), AWS_REGION (default us-east-2),
#   PYTHON (default <repo>/keyval_venv/bin/python), BUCKET (default
#   s3://keys-values-rl-results/runs).
# If the AWS credentials have expired, run `mwinit` and rerun.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SYNC=1
if [[ "${1:-}" == "--no-sync" ]]; then
  SYNC=0
  shift
fi
if [[ $# -lt 1 ]]; then
  sed -n '2,13p' "$0"
  exit 2
fi
OUT="$1"
DATA="${2:-$REPO/.agents/plots/data}"
PYTHON="${PYTHON:-$REPO/keyval_venv/bin/python}"
BUCKET="${BUCKET:-s3://keys-values-rl-results/runs}"
SPECS=("$REPO/scripts/rl/plot_spec_p5b.json" "$REPO/scripts/rl/plot_spec_l40s.json")

if [[ $SYNC -eq 1 ]]; then
  unset AWS_BEARER_TOKEN_BEDROCK
  export AWS_PROFILE="${AWS_PROFILE:-mjerge-Admin}"
  export AWS_REGION="${AWS_REGION:-us-east-2}"
  if ! aws sts get-caller-identity >/dev/null 2>&1; then
    echo "AWS credentials for profile $AWS_PROFILE are not valid; run mwinit and retry." >&2
    exit 1
  fi
  mkdir -p "$DATA"
  SNAP="$(date -u +%Y-%m-%dT%H:%MZ)"
  # p5b boxes: one directory per run, plus gpumon_b.csv.
  for box in a b; do
    aws s3 sync "$BUCKET/p5b/$box/" "$DATA/p5b/$box/" --exclude '*.pt' \
      --region "$AWS_REGION" --only-show-errors
  done
  # Every other run named in the specs (L40S runs, eval-only jobs, relaunches
  # that land at the top level), if it exists in S3.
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
    if [[ -d "$DATA/p5b/a/$name" || -d "$DATA/p5b/b/$name" ]]; then
      continue
    fi
    if aws s3 ls "$BUCKET/$name/" --region "$AWS_REGION" >/dev/null 2>&1; then
      aws s3 sync "$BUCKET/$name/" "$DATA/$name/" --exclude '*.pt' \
        --region "$AWS_REGION" --only-show-errors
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
