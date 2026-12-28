#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH" TZ=Asia/Taipei PYTHONPATH=scripts:scripts/tools:scripts/v4_g2
root=logs/v4_ppo/G2_$(date +%Y%m%d_%H%M%S)
d=scripts/v4_g2
mkdir -p logs/v4_ppo
mkdir "$root"
echo "$root"
mkdir -p "$root/S100/level/input"
cp "$1" "$root/S100/level/input/source.pt"
sha256sum "$root/S100/level/input/source.pt" >"$root/start.sha256"
bash "$d/first.sh" "$root" >"$root/first.log" 2>&1
bash "$d/run.sh" "$root" >"$root/queue.log" 2>&1
