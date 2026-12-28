#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."
export TZ=Asia/Taipei
out=logs/little_white_v4_go2_flat
mkdir -p "$out"
exec 9>"$out/queue.lock"
flock -n 9
name="go2_flat_seed11_$(date +%Y%m%d_%H%M%S)"
printf '%s training started %s\n' "$(date -Is)" "$name"
.venv/bin/train Mjlab-Velocity-Go2-Flat-Little-White-V4 --env.scene.num-envs 256 \
  --agent.max-iterations 10001 --agent.seed 11 --agent.run-name "$name" >"$out/train.log" 2>&1 &
trainer=$!
for step in 1000 5000; do
    while kill -0 "$trainer" 2>/dev/null; do
        checkpoints=(logs/rsl_rl/little_white_v4_go2_flat/*_"$name"/model_"$step".pt)
        if [[ -s "${checkpoints[0]}" ]] && grep -qaE "Learning iteration +$((step+1))/" "$out/train.log"; then
            printf '%s evaluating model_%s\n' "$(date -Is)" "$step"
            if ! .venv/bin/python -B scripts/tools/evaluate_little_white_v4_go2_flat.py "${checkpoints[0]}" >"$out/eval_$step.log" 2>&1; then
                printf '%s intermediate evaluation %s failed, see eval_%s.log\n' "$(date -Is)" "$step" "$step"
            fi
            break
        fi
        sleep 15
    done
done
wait "$trainer"
checkpoints=(logs/rsl_rl/little_white_v4_go2_flat/*_"$name"/model_10000.pt)
test -s "${checkpoints[0]}"
printf '%s final held-out evaluation started\n' "$(date -Is)"
.venv/bin/python -B scripts/tools/evaluate_little_white_v4_go2_flat.py "${checkpoints[0]}" >"$out/eval_final.log" 2>&1
printf '%s complete %s\n' "$(date -Is)" "${checkpoints[0]}"
