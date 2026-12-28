from dataclasses import replace

from mjlab.scripts.train import TrainConfig, launch_training

TASK = "Mjlab-Velocity-Go2-Flat-Little-White-V4"
VARIANTS = {"B": (1.0, None), "C": (0.18, 1.0), "D": (0.18, None)}

if __name__ == "__main__":
  import argparse

  parser = argparse.ArgumentParser(description="Train one V4 Go2 Flat ablation.")
  parser.add_argument("variant", choices=VARIANTS)
  parser.add_argument("run_name")
  parser.add_argument("--iterations", type=int, default=1001)
  args = parser.parse_args()
  std, clip = VARIANTS[args.variant]
  cfg = TrainConfig.from_task(TASK)
  cfg = replace(cfg, log_root="logs/little_white_v4_ablation/runs")
  cfg.env.scene.num_envs = 256
  cfg.agent.seed = 11
  cfg.agent.run_name = args.run_name
  cfg.agent.max_iterations = args.iterations
  cfg.agent.clip_actions = clip
  cfg.agent.actor.distribution_cfg["init_std"] = std
  launch_training(TASK, cfg)
