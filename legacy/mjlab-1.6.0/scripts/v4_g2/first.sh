set -eu
stage=$1/S100
date -Is
uv run --no-sync python -u scripts/v4_g2/train.py "$stage" 4 >"$stage/train.log" 2>&1
date -Is
touch "$stage/trained"
