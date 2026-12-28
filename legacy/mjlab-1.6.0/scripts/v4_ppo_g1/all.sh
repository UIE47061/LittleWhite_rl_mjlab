#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/../.."
d=scripts/v4_ppo_g1
log=$(mktemp)
bash "$d/run.sh" "$@" | tee "$log"
root=$(head -1 "$log")
bash "$d/finish.sh" "$root" >"$root/gait.log" 2>&1
echo "Results $root/summary.csv"
bash scripts/v4_ppo_g1/archive.sh "$root"
