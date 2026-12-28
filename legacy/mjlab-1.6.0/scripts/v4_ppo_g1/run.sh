#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/../.."
export PATH="$HOME/.local/bin:$PATH" TZ=Asia/Taipei
d=scripts/v4_ppo_g1
export PYTHONPATH=scripts:scripts/tools:$d
src=${1:-logs/v4_distill/flat_baseline.pt}
root=logs/v4_ppo/G1_$(date +%Y%m%d_%H%M%S)
mkdir -p logs/v4_ppo
mkdir "$root"
mkdir -p "$root/level/input"
echo "$root"
exec >"$root/queue.log" 2>&1
trap 'echo "$(date -Is) exit=$?"' EXIT
date -Is
readlink -f "$src"
if [ $# = 0 ]; then
  echo "342cb2ae06d280b7b159e083190e4688d468660bd308a5362df00a0c312ba076  $src" | sha256sum -c -
fi
cp "$src" "$root/level/input/model_4500.pt"
sha256sum "$root/level/input/model_4500.pt" >"$root/input.sha256"
git rev-parse HEAD >"$root/git.txt"
git status --short >"$root/changes.txt"
uv pip freeze >"$root/packages.txt"
{ date -Is; uv --version; uv run --no-sync python -V; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv; } >"$root/machine.txt"
tar --exclude='__pycache__' -czf "$root/source.tar.gz" pyproject.toml uv.lock scripts/v4_ppo_g1 scripts/*v4*py scripts/*v4*sh scripts/tools/*v4*py src/mjlab/tasks/velocity/config/little_white_v4 src/mjlab/asset_zoo/robots/little_white_v4 src/mjlab/tasks/velocity/config/little_white_v3
sha256sum "$root/source.tar.gz"
echo "$(date -Is) TRAIN"
uv run --no-sync python -u "$d/train.py" "$root" >"$root/train.log" 2>&1
folder=$(echo "$root"/level/*_G1)
sha256sum "$folder"/model_*.pt >"$root/checkpoints.sha256"
for n in 5000 5500 6000 6499; do
  echo "$(date -Is) FLAT $n"
  uv run --no-sync python -u scripts/tools/evaluate_v4_level.py "$folder/model_$n.pt" 8 >"$root/flat_$n.log" 2>&1
done
for seed in 75031 75032 75033 85041; do
  echo "$(date -Is) PUSH $seed"
  uv run --no-sync python -u "$d/check.py" "$seed" "$root/level/input/model_4500.pt" "$folder" "$root" >"$root/push_$seed.log" 2>&1
done
echo "$(date -Is) DONE"
