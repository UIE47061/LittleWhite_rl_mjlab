#!/bin/bash
set -euo pipefail
root=$1
d=scripts/v4_epochs
export TZ=Asia/Taipei PATH="$HOME/.local/bin:$PATH" PYTHONPATH="$d:scripts:scripts/tools:scripts/v4_g2"
trap 'echo "$(date -Is) exit=$?"' EXIT
py(){ uv run --no-sync python -u "$@"; }
while ! grep -q TRAIN_DONE "$root/trials.log"; do
 if grep -q status= "$root/trials.log";then tail "$root/trials.log";exit 1;fi
 sleep 5
done
for n in 4599 4525 4550 4575;do
 echo "$(date -Is) evaluate $n"
 stage=$root/$n
 mkdir "$stage"
 models=("$root"/shared/level/input/source.pt "$root"/E[1-5]/level/*_E*/model_"$n".pt)
 [[ ${#models[@]} == 6 ]]
 sha256sum "${models[@]}" >"$stage/inputs.sha256"
 py "$d/collect.py" "$stage" "${models[@]}"
 STEP_DIR=$stage py "$d/eval.py" >"$stage/eval.log" 2>&1
 py "$d/summary.py" "$root"
 if [[ "$n" == 4599 ]];then
  py "$d/sim.py" "$stage" "${models[@]}" >"$stage/sim.log" 2>&1
  py "$d/report.py" "$stage" base E1 E2 E3 E4 E5 >"$stage/gait.log" 2>&1
 fi
done
for e in 1 2 3 4 5;do
 echo "$(date -Is) flat E$e"
 py scripts/tools/evaluate_v4_level.py "$root/E$e"/level/*_E*/model_4599.pt 8 >"$root/E$e/flat.log" 2>&1
done
(cd "$root"; find . -type f \( -name '*.json' -o -name '*.log' -o -name '*.csv' -o -name '*.yaml' -o -name '*.sha256' \) ! -name 'post.log' -print0 | tar -czf results.tar.gz --null -T -)
echo "$(date -Is) DONE"
