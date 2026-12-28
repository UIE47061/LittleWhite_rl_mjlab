#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."
export PATH="$HOME/.local/bin:$PATH"
export TZ=Asia/Taipei
root=logs/v4_phase1a
mkdir -p "$root"
exec 9>"$root/lock"
flock -n 9
name="phase1a_$(date +%Y%m%d_%H%M%S)"
out="$root/$name"
mkdir "$out"
echo "$out" >"$root/current"
models=logs/little_white_v4_overnight/20261213_005602/little_white_v4_go2_tracking
echo "$(date -Is) starting $name"
uv run --no-sync python -u scripts/train_v4_phase1a.py --name "$name" >"$out/train.log" 2>&1 &
pid=$!
evaluate_step() {
  local step="$1"
  local paths=("$models"/*_"$name"/model_"$step".pt)
  uv run --no-sync python scripts/tools/evaluate_little_white_v4_go2_flat.py "${paths[0]}" --motor-task Tracking --high-speed --output "$out/$step.json" >"$out/$step.log" 2>&1
}
for step in 5500 6000 6500 7000 7500; do
  while kill -0 "$pid" 2>/dev/null && ! grep -aq "Learning iteration $((step+1))/" "$out/train.log"; do sleep 8; done
  evaluate_step "$step" || echo "retry $step after training"
done
wait "$pid"
for step in 5500 6000 6500 7000 7500 7999; do
  if [[ ! -s "$out/$step.json" ]]; then evaluate_step "$step"; fi
done
echo "$(date -Is) completed $name"
