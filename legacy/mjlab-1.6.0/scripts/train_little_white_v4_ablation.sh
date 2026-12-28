#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."
export TZ=Asia/Taipei
uv="$HOME/.local/bin/uv"
root=logs/little_white_v4_ablation
mkdir -p "$root"
exec 9>"$root/queue.lock"
flock -n 9
stamp=$(date +%Y%m%d_%H%M%S)
for variant in B C D; do
    name="ablation_${variant}_seed11_${stamp}"
    echo "$(date -Is) starting $name"
    "$uv" run --no-sync python -u scripts/tools/train_little_white_v4_ablation.py "$variant" "$name" >"$root/$name.train.log" 2>&1
    checkpoints=("$root"/runs/little_white_v4_go2_flat/*_"$name"/model_1000.pt)
    test -s "${checkpoints[0]}"
    eval_options=()
    if [[ "$variant" != C ]]; then eval_options+=(--no-action-clip); fi
    "$uv" run --no-sync python -B scripts/tools/evaluate_little_white_v4_go2_flat.py "${checkpoints[0]}" "${eval_options[@]}" >"$root/$name.eval.log" 2>&1
    echo "$(date -Is) completed $variant ${checkpoints[0]}"
done
echo "$(date -Is) ablation complete"
