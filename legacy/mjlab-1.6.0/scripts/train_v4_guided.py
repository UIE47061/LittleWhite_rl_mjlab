"""Train one height curriculum stage from an explicitly selected checkpoint."""

import argparse
from dataclasses import replace
from pathlib import Path

from train_v4_phase1b import TASK, speed_tracking

from mjlab.scripts.train import TrainConfig, launch_training
from mjlab.tasks.velocity.config.little_white_v4 import guided

if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("name")
  parser.add_argument("source", type=Path)
  parser.add_argument("depth", type=int, choices=(2, 4, 8))
  parser.add_argument("walk", type=int, choices=(0, 1, 2))
  parser.add_argument("iterations", type=int)
  args = parser.parse_args()
  cfg = replace(TrainConfig.from_task(TASK), log_root="logs/v4_distill")
  guided.configure(cfg.env, args.depth, args.walk)
  cfg.env.scene.num_envs = 256
  cfg.env.rewards["track_linear_velocity"].func = speed_tracking
  a = cfg.agent
  a.experiment_name = "level"
  a.algorithm.class_name = guided.__name__ + ":GuidedPPO"
  a.algorithm.learning_rate = 0.0001
  a.algorithm.schedule = "fixed"
  a.save_interval = 250
  a.seed = 11
  a.resume = True
  a.load_run = args.source.parent.name
  a.load_checkpoint = args.source.name
  a.run_name = args.name
  a.max_iterations = args.iterations
  launch_training(TASK, cfg)
