"""Run the guided V4 curriculum and promote only evaluated checkpoints."""

import fcntl
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path("logs/v4_distill")
STAGES = [
  ("small", 2, 1, 1500),
  ("middle", 4, 1, 1500),
  ("deep", 8, 1, 2000),
  ("mixed", 8, 2, 2500),
]


def run(script, arguments, log):
  with log.open("w") as out:
    subprocess.run(
      [sys.executable, "-u", script, *map(str, arguments)],
      stdout=out,
      stderr=subprocess.STDOUT,
      check=True,
    )


def score(path):
  result = json.loads(path.with_suffix(".level.json").read_text())
  cases = result["cases"]
  heights = [v for k, v in cases.items() if k.startswith("height_")]
  normal = list(cases.values())[len(heights) : len(heights) + 13]
  passes = sum(v["velocity_passes"] for v in normal)
  resets = sum(v["resets"] for v in normal + heights)
  err = max(v["height_mae_mm"] for v in heights)
  tilt = max(max(v["pitch_roll_abs_deg"]) for v in heights)
  diff = result["front_rear_travel_difference_mm"]
  contact = min(v["four_contact"] for v in heights)
  core = min(cases[k]["velocity_passes"] for k in ["Forward 0.4", "Forward 1.0"])
  print(path, passes, resets, err, tilt, diff, contact, flush=True)
  if (
    passes < 352
    or core < 29
    or resets
    or err > 5
    or tilt > 1
    or diff > 5
    or contact < 0.99
  ):
    return None
  extra = sum(
    v["velocity_passes"]
    for k, v in cases.items()
    if k.startswith(("mixed_", "fast_", "reverse_"))
  )
  return passes, extra, -err


def main():
  stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
  batch = ROOT / stamp
  batch.mkdir()
  (ROOT / "current").write_text(str(batch))
  source = ROOT / "level/transfer/model_0.pt"
  for label, depth, walk, count in STAGES:
    name = f"{stamp}_{label}"
    print(datetime.now(), "training", name, source, flush=True)
    run(
      "scripts/train_v4_guided.py",
      [name, source, depth, walk, count],
      batch / f"{label}.log",
    )
    folder = next((ROOT / "level").glob("*_" + name))
    checkpoints = sorted(folder.glob("model_*.pt"), key=lambda p: p.stat().st_mtime_ns)
    candidates = []
    for p in checkpoints[-3:]:
      run(
        "scripts/tools/evaluate_v4_level.py",
        [p, depth],
        batch / f"{label}_{p.stem}.log",
      )
      ranking = score(p)
      if ranking is not None:
        candidates.append((ranking, p))
    if not candidates:
      print(datetime.now(), "paused: no checkpoint passed", label, flush=True)
      return
    source = max(candidates)[1]
    (batch / f"{label}.selected").write_text(str(source))
    print(datetime.now(), "selected", source, flush=True)
  print(datetime.now(), "finished", flush=True)


if __name__ == "__main__":
  with (ROOT / "queue.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    main()
