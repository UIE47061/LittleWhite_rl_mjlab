#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH" TZ=Asia/Taipei
root=$1
d=scripts/v4_ppo_g1
export PYTHONPATH=scripts/tools:scripts:$d
while ! grep -q ' DONE$' "$root/queue.log"; do
  if grep -q 'exit=' "$root/queue.log"; then tail "$root/queue.log"; exit 1; fi
  sleep 15
done
date -Is
uv run --no-sync python -u "$d/gait_sim.py" "$root"
uv run --no-sync python -u "$d/gait_report.py" "$root"
uv run --no-sync python -u "$d/summarize.py" "$root"
date -Is
echo GAIT_DONE
