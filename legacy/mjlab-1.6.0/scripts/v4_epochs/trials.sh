#!/bin/bash
set -euo pipefail
root=$1
d=scripts/v4_epochs
export TZ=Asia/Taipei PATH="$HOME/.local/bin:$PATH" PYTHONPATH="$d:scripts:scripts/tools:scripts/v4_g2"
trap 'echo "$(date -Is) status=$?"' EXIT
echo "$(date -Is) shared evaluation"
STEP_DIR=$root/shared uv run --no-sync python -u "$d/eval.py" >"$root/shared/eval.log" 2>&1
for e in 1 2 3 4 5; do
 echo "$(date -Is) train E$e"
 s=$root/E$e
 mkdir "$s"
 mkdir -p "$s/level/input"
 cp "$root/shared/level/input/source.pt" "$s/level/input/source.pt"
 uv run --no-sync python -u "$d/train.py" "$s" "$e" >"$s/train.log" 2>&1
 sha256sum "$s"/level/*_E*/model_*.pt >"$s/checkpoints.sha256"
done
echo "$(date -Is) TRAIN_DONE"
