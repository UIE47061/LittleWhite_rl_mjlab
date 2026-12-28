#!/usr/bin/env bash
set -euo pipefail
d=scripts/v4_epochs
root=logs/v4_ppo/epochs_$(date +%Y%m%d_%H%M%S)
export PATH="$HOME/.local/bin:$PATH" TZ=Asia/Taipei PYTHONPATH="$d:scripts:scripts/tools:scripts/v4_g2"
export EPOCH_ROOT=$root/shared
echo "$root"
mkdir -p logs/v4_ppo
mkdir "$root"
mkdir -p "$root/shared/level/input"
cp "$1" "$root/shared/level/input/source.pt"
echo "342cb2ae06d280b7b159e083190e4688d468660bd308a5362df00a0c312ba076  $root/shared/level/input/source.pt"|sha256sum -c -
uv run --no-sync python -u $d/train.py "$root/shared" 0 >"$root/shared/log" 2>&1
bash "$d/trials.sh" "$root" >"$root/trials.log" 2>&1
bash "$d/post.sh" "$root" >"$root/post.log" 2>&1
