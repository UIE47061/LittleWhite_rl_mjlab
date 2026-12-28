"""Phase 1A body-frame velocity sampling for Little White V4."""

from dataclasses import dataclass

import torch

from mjlab.tasks.velocity.mdp.velocity_command import (
  UniformVelocityCommand,
  UniformVelocityCommandCfg,
)


class MixedVelocityCommand(UniformVelocityCommand):
  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self.boundaries = torch.tensor(cfg.boundaries, device=self.device)

  def _resample_command(self, env_ids):
    n = len(env_ids)
    group = torch.bucketize(torch.rand(n, device=self.device), self.boundaries)
    u, v, w = torch.rand(3, n, device=self.device)
    velocity = torch.zeros(n, 3, device=self.device)
    x, y, yaw = velocity[:, 0], velocity[:, 1], velocity[:, 2]
    x.copy_(torch.where(group == 1, 0.1 + 0.5 * u, 0.0))
    x.add_(torch.where(group == 2, 0.6 + 0.6 * u, 0.0))
    x.add_(torch.where(group == 3, 1.2 + 0.8 * u, 0.0))
    x.add_(torch.where(group == 4, -0.1 - 0.9 * u, 0.0))
    y.copy_(torch.where(group == 5, 0.1 + 0.9 * v, 0.0))
    y.sub_(torch.where(group == 6, 0.1 + 0.9 * v, 0.0))
    yaw.copy_(
      torch.where(group == 7, torch.where(u < 0.5, -1.0, 1.0) * (0.1 + 0.9 * w), 0.0)
    )
    mixed = torch.stack((3 * u - 1, 2 * v - 1, 2 * w - 1), dim=1)
    self.vel_command_b[env_ids] = torch.where((group == 8)[:, None], mixed, velocity)
    self.vel_command_w[env_ids] = self.vel_command_b[env_ids]
    self.is_standing_env[env_ids] = group == 0
    self.is_forward_env[env_ids] = (group >= 1) & (group <= 3)


@dataclass(kw_only=True)
class MixedVelocityCommandCfg(UniformVelocityCommandCfg):
  # Stand, three forward bands, reverse, left, right, spin, mixed.
  boundaries: tuple[float, ...] = (0.10, 0.25, 0.40, 0.55, 0.65, 0.725, 0.80, 0.90)

  def build(self, env):
    return MixedVelocityCommand(self, env)
