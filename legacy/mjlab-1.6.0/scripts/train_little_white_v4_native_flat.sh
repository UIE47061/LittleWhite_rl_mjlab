#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."
export TZ=Asia/Taipei
out=logs/little_white_v4_flat
mkdir -p "$out"
exec 9>"$out/queue.lock"
flock -n 9
printf '%s training started\n' "$(date -Is)"
run_name="native_flat_seed11_$(date +%H%M%S)"
.venv/bin/train Mjlab-Velocity-Flat-Little-White-V4 --env.scene.num-envs 256 \
  --agent.max-iterations 1000 --agent.seed 11 --agent.run-name "$run_name" >"$out/train.log" 2>&1
run=(logs/rsl_rl/little_white_v4_flat/*_"$run_name")
checkpoint="${run[0]}/model_999.pt"
test -s "$checkpoint"
printf '%s held-out evaluation started\n' "$(date -Is)"
.venv/bin/python -B scripts/tools/evaluate_little_white_v4_flat.py "$checkpoint" >"$out/eval.log" 2>&1
printf '%s complete %s\n' "$(date -Is)" "$checkpoint"
