"""Resume the Tracking policy with a fixed command mixture."""

import argparse
from dataclasses import replace

from mjlab.scripts.train import TrainConfig, launch_training
from mjlab.tasks.velocity.config.little_white_v4.mixed_command import (
  MixedVelocityCommandCfg,
)

TASK = "Mjlab-Velocity-Go2-Tracking-Flat-Little-White-V4"
ROOT = "logs/little_white_v4_overnight/20261213_005602"


def speed_tracking(env, std):
  command = env.command_manager.get_command("twist")[:, :2]
  velocity = env.scene["robot"].data.root_link_lin_vel_b
  error = (velocity[:, :2] - command).square().sum(1)
  error = error + 2 * velocity[:, 2].square()
  ramp = (command.norm(dim=1) - 1.0).clamp(0, 1)
  # Increase the penalty for high-speed error without raising the maximum return.
  return 1 - (1 + 0.5 * ramp) * (1 - (-error / std**2).exp())


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--name", required=True)
  parser.add_argument("--iterations", type=int, default=2000)
  args = parser.parse_args()
  cfg = replace(TrainConfig.from_task(TASK), log_root=ROOT)
  cfg.env.scene.num_envs = 256
  cfg.env.curriculum.clear()
  cfg.env.rewards["track_linear_velocity"].func = speed_tracking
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
  cfg.agent.load_run = "2026-12-13_11-32-26_phase1a_20261213_113223"
  cfg.agent.load_checkpoint = "model_6000.pt"
  cfg.agent.run_name = args.name
  cfg.agent.max_iterations = args.iterations
  launch_training(TASK, cfg)


if __name__ == "__main__":
  main()
