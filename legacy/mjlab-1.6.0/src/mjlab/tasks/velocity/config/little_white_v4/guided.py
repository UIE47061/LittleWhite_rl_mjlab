"""Guided PPO for the V4 level task. Teachers are used only during training."""

from copy import deepcopy
from pathlib import Path

import torch
from rsl_rl.algorithms import PPO

from mjlab.managers import RewardTermCfg

from . import level

STAND = Path(
  "logs/v4_level/20261213_131946/level/2026-12-13_13-55-36_C2C/model_6997.pt"
)
WALK = Path("logs/v4_distill/level/transfer/model_0.pt")


class GuidedPPO(PPO):
  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)

    def frozen(path):
      teacher = deepcopy(self.get_policy())
      weights = torch.load(path, map_location=self.device, weights_only=False)
      teacher.load_state_dict(weights["actor_state_dict"])
      return teacher.eval().requires_grad_(False)

    self.walk = frozen(WALK)
    self.stand = frozen(STAND)

  def update(self):
    # Keep the rollout before PPO resets the storage cursor.
    obs = self.storage.observations.flatten(0, 1)
    x = obs["actor"]
    assert x.shape[1] == 48
    moving = x[:, 6:9].norm(dim=1) > 0.10
    nominal = moving & (x[:, -1].abs() < 0.001)
    stationary = x[:, 6:9].norm(dim=1) < 0.01
    with torch.no_grad():
      target = torch.where(stationary[:, None], self.stand(obs), self.walk(obs))
    log = super().update()
    # Each teacher sees its own frozen observation normalization.
    for _ in range(4):
      mse = (self.get_policy()(obs) - target).square().mean(1)
      walking = (mse * nominal).sum() / nominal.sum().clamp_min(1)
      standing = (mse * stationary).sum() / stationary.sum().clamp_min(1)
      loss = walking + 0.35 * standing
      self.optimizer.zero_grad()
      loss.backward()
      torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
      self.optimizer.step()
    log.update(
      walk_imitation=walking.item(),
      stand_imitation=standing.item(),
      nominal_fraction=nominal.float().mean().item(),
    )
    return log


def height(env):
  cmd = level.twist(env)
  # At nominal walking height let the teacher's natural vertical motion dominate.
  gain = 0.04 + 0.21 * (cmd.offset.abs() / 0.02).clamp(max=1)
  return level.corners(env) * torch.where(level.still(env), 1.0, gain)


def orientation(env):
  return level.level(env) * torch.where(level.still(env), 1.0, 0.12)


def posture(env):
  return level.pose(env) * torch.where(level.still(env), 1.0, 0.2)


def unloading(env):
  # Use the smoothed share of vertical load to allow a normal swing phase.
  share = level.twist(env).average_load
  return (1 - share / 0.075).clamp_min(0).square().sum(1) * (~level.still(env))


def configure(cfg, depth, walk):
  level.configure(cfg, depth, walk)
  cfg.rewards["height_tracking"].func = height
  cfg.rewards["level"].func = orientation
  cfg.rewards["pose"].func = posture
  cfg.rewards["prolonged_unloading"] = RewardTermCfg(func=unloading, weight=-1.0)
