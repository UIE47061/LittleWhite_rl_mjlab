"""G2: isolate the effect of reducing the number of imitation steps."""
import argparse, os
from pathlib import Path
from dataclasses import replace
from train_v4_phase1b import TASK, speed_tracking
from mjlab.scripts.train import TrainConfig, launch_training
from mjlab.tasks.velocity.config.little_white_v4 import guided

if __name__=="__main__":
  p=argparse.ArgumentParser()
  p.add_argument("stage",type=Path)
  p.add_argument("epochs",type=int,choices=range(6))
  args=p.parse_args()
  os.environ['G2_STEPS']="4"
  cfg=replace(TrainConfig.from_task(TASK), log_root=str(args.stage))
  guided.configure(cfg.env,8,2)
  cfg.env.scene.num_envs=256
  cfg.env.rewards["track_linear_velocity"].func=speed_tracking
  a=cfg.agent
  a.experiment_name="level"
  a.algorithm.class_name="g2_algo:Guided" if args.epochs else "epoch_fork:Fork"
  a.algorithm.num_learning_epochs=args.epochs or 5
  a.algorithm.learning_rate=1e-5
  a.algorithm.schedule="fixed"
  a.seed=47
  a.save_interval=25
  a.resume=True
  a.load_run="input"
  a.load_checkpoint="source.pt"
  a.run_name=f"E{args.epochs}"
  a.max_iterations=100 if args.epochs else 1
  launch_training(TASK,cfg)
