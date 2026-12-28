#!/usr/bin/env bash
set -eu
cd "$(dirname "$(realpath "$0")")/.."
export TZ=Asia/Taipei
export PATH="$HOME/.local/bin:$PATH"
root=logs/little_white_v4_overnight
mkdir -p "$root"
exec 9>"$root/queue.lock"
flock -n 9
batch="$root/$(date +%Y%m%d_%H%M%S)"
mkdir "$batch"
echo "$batch" > "$root/current"
echo "$(date -Is) start $batch"
for seed in 11 42; do
  for variant in Motor Tracking; do
    name="${variant}_seed${seed}"
    task="Mjlab-Velocity-Go2-${variant}-Flat-Little-White-V4"
    log="$batch/$name.log"
    echo "$(date -Is) training $name"
    uv run --no-sync train "$task" --env.scene.num-envs 256 --agent.seed "$seed" \
      --agent.run-name "$name" --log-root "$batch" >"$log" 2>&1 &
    pid=$!
    for step in $(seq 500 500 10000); do
      while kill -0 "$pid" 2>/dev/null && ! grep -aq "Learning iteration $((step+1))/" "$log"; do
        sleep 10
      done
      models=("$batch"/little_white_v4_go2_*/*_"$name"/model_"$step".pt)
      model=${models[0]}
      if [[ ! -s "$model" ]]; then break; fi
      echo "$(date -Is) evaluating $name $step"
      if ! uv run --no-sync python scripts/tools/evaluate_little_white_v4_go2_flat.py "$model" \
        --motor-task "$variant" >"$batch/$name.$step.eval.log" 2>&1; then
        echo "$(date -Is) retry $name $step after training"
      fi
    done
    if ! wait "$pid"; then
      echo "$(date -Is) training failed $name"
      continue
    fi
    for model in "$batch"/little_white_v4_go2_*/*_"$name"/model_*.pt; do
      if [[ "$model" == */model_0.pt || -s "${model%.pt}_commands.json" ]]; then continue; fi
      uv run --no-sync python scripts/tools/evaluate_little_white_v4_go2_flat.py "$model" \
        --motor-task "$variant" >"$model.retry.log" 2>&1 || echo "evaluation failed $model"
    done
    echo "$(date -Is) finished $name"
  done
done
echo "$(date -Is) queue ended"
