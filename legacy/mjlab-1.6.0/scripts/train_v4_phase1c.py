from dataclasses import replace
from pathlib import Path
import argparse
import torch

from mjlab.scripts.train import TrainConfig, launch_training
from mjlab.tasks.velocity.config.little_white_v4.height import configure
from train_v4_phase1b import speed_tracking, TASK, ROOT

SOURCE = (
  Path(ROOT)
  / "little_white_v4_go2_tracking/2026-12-13_12-16-32_phase1b_20261213_121629/model_6500.pt"
)


def transfer(dest):
  data = torch.load(SOURCE, map_location="cpu", weights_only=False)
  for key, width in (("actor_state_dict", 47), ("critic_state_dict", 74)):
    state = data[key]
    weight = state["mlp.0.weight"]
    assert weight.shape[1] == width
    for name, value in (
      ("mlp.0.weight", 0.0),
      ("obs_normalizer._mean", 0.0),
      ("obs_normalizer._var", 1.0),
      ("obs_normalizer._std", 1.0),
    ):
      state[name] = torch.nn.functional.pad(state[name], (0, 1), value=value)
    x = torch.randn(32, width)
    torch.testing.assert_close(
      x @ weight.T, torch.nn.functional.pad(x, (0, 1)) @ state["mlp.0.weight"].T
    )
  opt = data["optimizer_state_dict"]
  opt["state"].clear()
  for group in opt["param_groups"]:
    group["lr"] = 0.0001
  data["iter"] = 0
  data["infos"] = {}
  dest.parent.mkdir(parents=True, exist_ok=True)
  torch.save(data, dest)


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("name")
  parser.add_argument("--iterations", type=int, default=2000)
  args = parser.parse_args()
  root = Path("logs/v4_phase1c") / args.name
  cfg = replace(TrainConfig.from_task(TASK), log_root=str(root))
  configure(cfg.env)
  cfg.env.scene.num_envs = 256
  cfg.env.rewards["track_linear_velocity"].func = speed_tracking
  cfg.agent.experiment_name = "height"
  cfg.agent.algorithm.learning_rate = 0.0001
  cfg.agent.algorithm.schedule = "fixed"
  cfg.agent.seed = 11
  cfg.agent.resume = True
  cfg.agent.load_run = "transfer"
  cfg.agent.load_checkpoint = "model_0.pt"
  cfg.agent.run_name = args.name
  cfg.agent.max_iterations = args.iterations
  transfer(root / "height/transfer/model_0.pt")
  launch_training(TASK, cfg)
