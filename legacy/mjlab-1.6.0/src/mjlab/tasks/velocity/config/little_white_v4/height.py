"""Standing height offsets for the V4 flat task."""

from dataclasses import dataclass

import torch

from mjlab.managers import ObservationTermCfg, RewardTermCfg
from .mixed_command import MixedVelocityCommand, MixedVelocityCommandCfg


class HeightCommand(MixedVelocityCommand):
  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self.offset = torch.zeros(env.num_envs, device=self.device)
    self.goal = torch.zeros_like(self.offset)

  def reset(self, env_ids):
    self.offset[env_ids] = 0.0
    return super().reset(env_ids)

  def _resample_command(self, env_ids):
    super()._resample_command(env_ids)
    sample = torch.rand(len(env_ids), device=self.device)
    stationary = sample < self.cfg.height_probability
    self.is_standing_env[env_ids] |= stationary
    self.is_forward_env[env_ids] &= ~stationary
    self.vel_command_b[env_ids] *= (~stationary)[:, None]
    self.vel_command_w[env_ids] = self.vel_command_b[env_ids]
    self.goal[env_ids] = stationary * (
      torch.randint(-2, 3, (len(env_ids),), device=self.device) * 0.01
    )

  def compute(self, dt, env_ids=None):
    super().compute(dt, env_ids)
    ids = slice(None) if env_ids is None else env_ids
    step = dt * 0.05
    self.offset[ids] += (self.goal[ids] - self.offset[ids]).clamp(-step, step)


@dataclass(kw_only=True)
class HeightCommandCfg(MixedVelocityCommandCfg):
  height_probability: float = 0.45

  def build(self, env):
    return HeightCommand(self, env)


def height_input(env):
  return env.command_manager.get_term("twist").offset[:, None] / 0.02


def height_reward(env):
  cmd = env.command_manager.get_term("twist")
  z = env.scene["robot"].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  return torch.exp(-((z - 0.3055 - cmd.offset) / 0.012).square()) * cmd.is_standing_env


def configure(cfg, play=False):
  cfg.curriculum.clear()
  cfg.commands["twist"] = HeightCommandCfg(
    entity_name="robot",
    resampling_time_range=(100.0, 100.0) if play else (3.0, 8.0),
    heading_command=False,
    rel_heading_envs=0.0,
    height_probability=0.0 if play else 0.45,
    ranges=HeightCommandCfg.Ranges(
      lin_vel_x=(-1.0, 2.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0)
    ),
  )
  for group in ("actor", "critic"):
    cfg.observations[group].terms["height_offset"] = ObservationTermCfg(
      func=height_input
    )
  cfg.rewards["height_tracking"] = RewardTermCfg(func=height_reward, weight=2.0)
  cfg.rewards["stand_still"].weight = -0.2
  return cfg
