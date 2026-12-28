#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."
export PATH="$HOME/.local/bin:$PATH"
export TZ=Asia/Taipei
mkdir -p logs/v4_level
exec 9>logs/v4_level/queue.lock
flock -n 9
root=logs/v4_level/$(date +%Y%m%d_%H%M%S)
mkdir "$root"
echo "$root" >logs/v4_level/current
stages=(C2A C2B C2C D1 D2)
depths=(2 4 8 8 8)
for i in 0 1 2 3 4; do
  name=${stages[i]}
  echo "$(date -Is) training $root $name"
  uv run --no-sync python -u scripts/train_v4_level.py "$root" "$i" >"$root/$name.log" 2>&1
  checkpoint=$(ls -t "$root"/level/*_"$name"/model_*.pt | head -1)
  echo "$(date -Is) evaluating $checkpoint"
  uv run --no-sync python scripts/tools/evaluate_v4_level.py "$checkpoint" "${depths[i]}" >"$root/$name.eval.log" 2>&1
  echo "$(date -Is) completed $name"
done
