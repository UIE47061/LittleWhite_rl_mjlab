#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH" TZ=Asia/Taipei PYTHONPATH=scripts:scripts/tools:scripts/v4_g2
root=$1
d=scripts/v4_g2
trap 'echo "$(date -Is) exit=$?"' EXIT
py(){ uv run --no-sync python -u "$@"; }
while [[ ! -f "$root/S100/trained" ]]; do
 kill -0 "$(cat "$root/pid")" || exit 1
 sleep 3
done
src=$root/S100/level/input/source.pt
for steps in 4 3 2 1 0; do
 stage=$root/S$((steps*25))
 if (( steps<4 )); then
  mkdir "$stage"
  mkdir -p "$stage/level/input"
  cp "$src" "$stage/level/input/source.pt"
  echo "$(date -Is) start $steps from $src"
  py "$d/train.py" "$stage" "$steps" >"$stage/train.log" 2>&1
  touch "$stage/trained"
 fi
 folder=$(echo "$stage"/level/*_G2_*)
 mapfile -t files < <(find "$folder" -maxdepth 1 -name 'model_*.pt'|sort -V)
 [[ ${#files[@]} -ge 4 ]]
 sha256sum "$stage/level/input/source.pt" "${files[@]}" >"$stage/checkpoints.sha256"
 ids=()
 for f in "${files[@]}";do
  n=${f##*_}; n=${n%.pt}; ids+=("$n")
  echo "$(date -Is) flat $stage $n"
  py scripts/tools/evaluate_v4_level.py "$f" 8 >"$stage/flat_$n.log" 2>&1
 done
 echo "$(date -Is) gait $stage"
 py "$d/sim.py" "$stage" "${files[@]}" >"$stage/sim.log" 2>&1
 py "$d/report.py" "$stage" "${ids[@]}" >"$stage/report.log" 2>&1
 py "$d/gate.py" "$stage" screen "${files[@]}"
 mapfile -t short <"$stage/shortlist"
 if (( ${#short[@]}>0 )); then
  for seed in 75031 75032 75033 85041; do
   echo "$(date -Is) push $stage $seed"
   py "$d/push.py" "$seed" "$stage" "${short[@]}" >"$stage/push_$seed.log" 2>&1
  done
 fi
 py "$d/gate.py" "$stage" final "${files[@]}"
 if [[ ! -s "$stage/selected" ]];then
  echo "$(date -Is) HOLD $stage retained $src"
  echo "$src" >"$root/retained"
  break
 fi
 src=$(cat "$stage/selected")
 echo "$src" >"$root/retained"
 echo "$(date -Is) PASS $stage $src"
done
(cd "$root"; find . -type f \( -name '*.log' -o -name '*.json' -o -name '*.sha256' -o -name '*.csv' -o -name '*.yaml' -o -name 'selected' -o -name 'retained' \) ! -name 'queue.log' -print0 | tar -czf results.tar.gz --null -T -)
echo "$(date -Is) DONE"
