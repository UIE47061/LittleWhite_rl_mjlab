set -eu
d=scripts/v4_g2
b=logs/v4_ppo/AB_20261213_210940
r=$1/previous
models=(logs/v4_distill/flat_baseline.pt "$b"/B/level/*_AB_B/model_{4700,5000}.pt "$b"/C/level/*_AB_C/model_5000.pt)
sha256sum "${models[@]}" >"$r/checkpoints.sha256"
uv run --no-sync python -u "$d/sim.py" "$r" "${models[@]}"
uv run --no-sync python "$d/report.py" "$r" base B4700 B5000 C5000
