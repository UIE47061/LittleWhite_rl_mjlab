"""Velocity tracking whose kernel width follows each environment's own command.

The paper specifies ``sigma = 0.25`` "dynamically adjusted" without saying what
adjusts it. Scaling it with the *global* command range -- the first reading
tried here -- is actively harmful: once the curriculum expands the range to
2 m/s, an environment that was commanded 0.5 m/s is graded with the wide kernel
too, and standing perfectly still scores 0.78 of a perfect follow. Every motion
penalty in the recipe is paid only while moving, so standing becomes the
cheapest policy and the robot stops.

Scaling per environment instead keeps a slow command graded sharply -- standing
still against 0.5 m/s scores 0.368, not 0.78 -- while still leaving a 2 m/s
command learnable, which is what the adjustment is for.
"""

from __future__ import annotations

import torch

from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def command_scaled_std(
  command: torch.Tensor, base_std: float, reference_speed: float, max_scale: float
) -> torch.Tensor:
  """Per-environment kernel width, widening with the commanded speed.

  Square-root growth: tolerance rises with speed but more slowly, so a fast
  command stays learnable without becoming free. Standing environments clamp to
  the base width rather than collapsing to zero.
  """
  speed = torch.linalg.vector_norm(command[:, :2], dim=-1)
  scale = torch.sqrt(speed / reference_speed).clamp(1.0, max_scale)
  return base_std * scale


def track_linear_velocity_command_scaled(
  env: ManagerBasedRlEnv,
  base_std: float,
  command_name: str,
  reference_speed: float = 0.5,
  max_scale: float = 2.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Yaw-frame linear tracking with a per-environment kernel width."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  velocity_yaw = quat_apply_inverse(
    yaw_quat(asset.data.root_link_quat_w), asset.data.root_link_lin_vel_w
  )
  error = torch.sum(torch.square(command[:, :2] - velocity_yaw[:, :2]), dim=1)
  std = command_scaled_std(command, base_std, reference_speed, max_scale)
  return torch.exp(-error / std**2)


def track_angular_velocity_command_scaled(
  env: ManagerBasedRlEnv,
  base_std: float,
  command_name: str,
  reference_speed: float = 0.5,
  max_scale: float = 2.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Yaw-rate tracking, widened by the same per-environment factor."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  error = torch.square(command[:, 2] - asset.data.root_link_ang_vel_b[:, 2])
  std = command_scaled_std(command, base_std, reference_speed, max_scale)
  return torch.exp(-error / std**2)
