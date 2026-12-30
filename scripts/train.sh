#!/bin/bash
# Train the V3 Pro in the background. Closing the terminal or laptop does not stop it.
#
#   scripts/train.sh start            new training
#   scripts/train.sh status           how far, how long still, main numbers
#   scripts/train.sh pause            stop at once; at most SAVE_EVERY iterations are lost
#   scripts/train.sh resume [RUN]     go on from the newest checkpoint of RUN (or the last run)
#   scripts/train.sh from FILE        go on from a checkpoint file of another task
#
# Slopes to 48 degrees and stairs to 22 cm, from a checkpoint of the normal task:
#   STEEP=1 ITERATIONS=30000 scripts/train.sh from <model_XXXX.pt>
# STEEP=1 is needed for status, pause and resume of that training, too.
#
# Settings can be given in front, e.g.  NUM_ENVS=2048 scripts/train.sh start
# and mjlab options behind,        e.g.  scripts/train.sh start --agent.seed 7
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -n "${STEEP:-}" ]; then
  TASK=Mjlab-Velocity-RoboGauge-LittleWhite-V3-Pro-Steep-CTS-MoE
  RUNS=logs/rsl_rl/little_white_v3_pro_steep
  SESSION=littlewhite_v3pro_steep
else
  TASK=Mjlab-Velocity-RoboGauge-LittleWhite-V3-Pro-CTS-MoE
  RUNS=logs/rsl_rl/little_white_v3_pro_robogauge
  SESSION=littlewhite_v3pro
fi
NUM_ENVS=${NUM_ENVS:-4096}
ITERATIONS=${ITERATIONS:-20000}
SAVE_EVERY=${SAVE_EVERY:-250}

running() { tmux has-session -t "=$SESSION" 2>/dev/null; }

launch() {
  if running; then echo "already running; see: scripts/train.sh status"; exit 1; fi
  local others
  others=$(nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader)
  if [ -n "$others" ] && [ -z "${SHARE_GPU:-}" ]; then
    echo "The GPU is in use:"; echo "$others"
    echo "Ask its owner first. To run beside it anyway: SHARE_GPU=1 $0 ..."
    exit 1
  fi
  mkdir -p logs
  local log
  log=logs/train_$(date +%Y-%m-%d_%H-%M-%S).log
  ln -sfn "$(basename "$log")" logs/latest.log
  printf '%q ' .venv/bin/train "$TASK" --env.scene.num-envs "$NUM_ENVS" \
    --agent.save-interval "$SAVE_EVERY" "$@" > "${log%.log}.command"
  tmux new-session -d -s "$SESSION" \
    "bash -c 'set -o pipefail; bash \"${log%.log}.command\" 2>&1 | tee \"$log\"; echo \"exit code \$?\" | tee -a \"$log\"'"
  echo "started in tmux session $SESSION, log: $log"
}

newest_checkpoint() { ls "$1" | sed -n 's/^model_\([0-9]*\)\.pt$/\1/p' | sort -n | tail -1; }

case "${1:-}" in
  from)
    file=${2:?which checkpoint file?}
    last=$(basename "$file" | sed -n "s/^model_\\([0-9]*\\)\\.pt$/\\1/p")
    [ -n "$last" ] || { echo "not a model_XXXX.pt file: $file"; exit 1; }
    # The name sorts before the dated runs, so it never counts as the newest one.
    run=0000_from_$last
    mkdir -p "$RUNS/$run"
    cp -n "$file" "$RUNS/$run/"
    shift 2
    exec "$0" resume "$run" "$@"
    ;;
  start)
    shift
    launch --agent.max-iterations "$ITERATIONS" "$@"
    ;;
  resume)
    run=${2:-$(ls "$RUNS" | tail -1)}
    shift $(( $# > 1 ? 2 : 1 ))
    last=$(newest_checkpoint "$RUNS/$run")
    if [ -z "$last" ]; then echo "no checkpoint in $RUNS/$run"; exit 1; fi
    left=$(( ITERATIONS - last - 1 ))
    if [ "$left" -le 0 ]; then echo "$run already reached $ITERATIONS iterations"; exit 1; fi
    echo "going on from $run/model_$last.pt, $left iterations left"
    launch --agent.max-iterations "$left" --agent.resume True \
      --agent.load-run "$run" --agent.load-checkpoint "model_$last.pt" "$@"
    ;;
  pause)
    running || { echo "not running"; exit 1; }
    tmux send-keys -t "=$SESSION:" C-c
    for _ in $(seq 60); do running || { echo "stopped"; exit 0; }; sleep 1; done
    echo "still closing down; look with: tmux attach -t $SESSION"
    ;;
  status)
    if running; then echo "running (tmux attach -t $SESSION; leave with Ctrl-b d)"; else echo "not running"; fi
    [ -f logs/latest.log ] || exit 0
    awk '/Learning iteration/ { block = "" } { block = block $0 "\n" } END { printf "%s", block }' logs/latest.log |
      grep -E "Learning iteration|Mean reward|Mean episode length|Iteration time|ETA|terrain_levels/mean|achieved_ratio|lin_vel_x_max|time_out|base_contact|bad_orientation|touchdown_air_time_mean|exit code|Error" || tail -5 logs/latest.log
    [ -d "$RUNS" ] && run=$(ls "$RUNS" | tail -1) && echo "newest run: $RUNS/$run, checkpoint: $(newest_checkpoint "$RUNS/$run")"
    ;;
  *)
    sed -n '2,17p' "$0"; exit 1
    ;;
esac
