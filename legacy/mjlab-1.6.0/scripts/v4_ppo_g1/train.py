import argparse
from dataclasses import replace
from pathlib import Path
from mjlab.scripts.train import TrainConfig, launch_training
from mjlab.managers import RewardTermCfg
from mjlab.tasks.velocity.config.little_white_v4 import guided
from train_v4_phase1b import TASK, speed_tracking
from v4_pure import GaitCfg, style, ramp_push

if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("root", type=Path)
  p.add_argument("--iterations", type=int, default=2000)
  args = p.parse_args()
  cfg = replace(TrainConfig.from_task(TASK), log_root=str(args.root))
  e = cfg.env
  guided.configure(e, 8, 2)
  e.scene.num_envs = 256
  e.commands["twist"] = GaitCfg(**vars(e.commands["twist"]))
  e.rewards["track_linear_velocity"].func = speed_tracking
  e.rewards["joint_acc_l2"].weight = -2.75e-7
  e.rewards["foot_slip"].weight = -0.28
  for name, weight in dict(bounce=-0.045, width=-0.12, swing=-0.32, sync=-0.10).items():
    e.rewards["g1_" + name] = RewardTermCfg(
      func=style,
      weight=weight,
      params={
        "mode": name,
        "asset_cfg": e.rewards["foot_clearance"].params["asset_cfg"],
      },
    )
  push = e.events["push_robot"]
  push.func = ramp_push
  push.interval_range_s = (4.0, 6.0)
  a = cfg.agent
  a.experiment_name = "level"
  a.algorithm.class_name = "v4_pure:ResumePPO"
  a.algorithm.learning_rate = 3e-5
  a.algorithm.schedule = "fixed"
  a.save_interval = 100
  a.seed = 47
  a.resume = True
  a.load_run = "input"
  a.load_checkpoint = "model_4500.pt"
  a.run_name = "G1"
  a.max_iterations = args.iterations
  launch_training(TASK, cfg)
