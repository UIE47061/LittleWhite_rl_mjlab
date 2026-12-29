from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.scene_entity_config import SceneEntityCfg


def zeros(env: ManagerBasedRlEnv, size: int) -> torch.Tensor:
  """Inputs that the walking policy uses and getting up does not."""
  return torch.zeros(env.num_envs, size, device=env.device)


def foot_height(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  robot = env.scene[asset_cfg.name]
  height = robot.data.site_pos_w[:, asset_cfg.site_ids, 2]
  return height - env.scene.env_origins[:, 2:3]
