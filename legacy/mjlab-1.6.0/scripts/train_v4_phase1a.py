"""Resume the Tracking policy with a fixed command mixture."""

import argparse
from dataclasses import replace

from mjlab.scripts.train import TrainConfig, launch_training
from mjlab.tasks.velocity.config.little_white_v4.mixed_command import (
  MixedVelocityCommandCfg,
)

TASK = "Mjlab-Velocity-Go2-Tracking-Flat-Little-White-V4"
ROOT = "logs/little_white_v4_overnight/20261213_005602"


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--name", required=True)
  parser.add_argument("--iterations", type=int, default=3000)
  args = parser.parse_args()
  cfg = replace(TrainConfig.from_task(TASK), log_root=ROOT)
  cfg.env.scene.num_envs = 256
  cfg.env.curriculum.clear()
  cfg.env.commands["twist"] = MixedVelocityCommandCfg(
    entity_name="robot",
    resampling_time_range=(3.0, 8.0),
    heading_command=False,
    rel_heading_envs=0.0,
    ranges=MixedVelocityCommandCfg.Ranges(
      lin_vel_x=(-1.0, 2.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0)
    ),
  )
  cfg.agent.seed = 11
  cfg.agent.resume = True
  cfg.agent.load_run = "2026-12-13_02-15-38_Tracking_seed11"
  cfg.agent.load_checkpoint = "model_5000.pt"
  cfg.agent.run_name = args.name
  cfg.agent.max_iterations = args.iterations
  launch_training(TASK, cfg)


if __name__ == "__main__":
  main()
