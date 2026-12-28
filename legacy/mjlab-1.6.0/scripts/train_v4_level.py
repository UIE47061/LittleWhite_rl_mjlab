import argparse
from dataclasses import replace
from pathlib import Path

from train_v4_phase1b import TASK, speed_tracking
from train_v4_phase1c import transfer

from mjlab.scripts.train import TrainConfig, launch_training
from mjlab.tasks.velocity.config.little_white_v4.level import configure

STAGES = [
  ("C2A", 2, 0, 2000),
  ("C2B", 4, 0, 2000),
  ("C2C", 8, 0, 3000),
  ("D1", 8, 1, 3000),
  ("D2", 8, 2, 5000),
]

if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("root", type=Path)
  parser.add_argument("stage", type=int)
  parser.add_argument("--smoke", action="store_true")
  args = parser.parse_args()
  name, depth, walk, count = STAGES[args.stage]
  cfg = replace(TrainConfig.from_task(TASK), log_root=str(args.root))
  configure(cfg.env, depth, walk)
  cfg.env.scene.num_envs = 256
  cfg.env.rewards["track_linear_velocity"].func = speed_tracking
  a = cfg.agent
  a.experiment_name = "level"
  a.algorithm.learning_rate = 0.0001
  a.algorithm.schedule = "fixed"
  a.seed = 11 + args.stage
  a.resume = True
  folder = args.root / "level"
  if args.stage == 0:
    source = folder / "transfer/model_0.pt"
    transfer(source)
  else:
    previous = STAGES[args.stage - 1][0]
    source = max(
      folder.glob(f"*_{previous}/model_*.pt"), key=lambda p: int(p.stem.split("_")[1])
    )
  a.load_run = source.parent.name
  a.load_checkpoint = source.name
  a.run_name = name
  a.max_iterations = 3 if args.smoke else count
  launch_training(TASK, cfg)
