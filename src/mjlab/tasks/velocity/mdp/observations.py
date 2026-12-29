from __future__ import annotations

from fractions import Fraction
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.sensor.terrain_height_sensor import TerrainHeightSensor

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def cts_teacher_mask(
  env: ManagerBasedRlEnv, teacher_ratio: float = 0.75
) -> torch.Tensor:
  """Deterministically interleave CTS teacher and student environments.

  A rational stride avoids placing a contiguous teacher block on one terrain
  family. The paper uses a 3:1 split, which produces the repeating role pattern
  ``teacher, teacher, teacher, student``.
  """
  if not 0.0 < teacher_ratio < 1.0:
    raise ValueError("CTS teacher_ratio must be strictly between zero and one")
  ratio = Fraction(teacher_ratio).limit_denominator(64)
  env_ids = torch.arange(env.num_envs, device=env.device)
  is_teacher = env_ids.remainder(ratio.denominator) < ratio.numerator
  return is_teacher.unsqueeze(-1).float()


def foot_height(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Per-foot vertical clearance above terrain.

  Returns:
    Tensor of shape [B, F] where F is the number of frames (feet).
  """
  sensor = env.scene[sensor_name]
  assert isinstance(sensor, TerrainHeightSensor), (
    f"foot_height requires a TerrainHeightSensor, got {type(sensor).__name__}"
  )
  return sensor.data.heights


def foot_air_time(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = sensor.data
  current_air_time = sensor_data.current_air_time
  assert current_air_time is not None
  return current_air_time


def foot_contact(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = sensor.data
  assert sensor_data.found is not None
  return (sensor_data.found > 0).float()


def foot_contact_forces(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = sensor.data
  assert sensor_data.force is not None
  forces_flat = sensor_data.force.flatten(start_dim=1)  # [B, N*3]
  return torch.sign(forces_flat) * torch.log1p(torch.abs(forces_flat))


def joint_torques(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Realized actuator output torque, one value per actuated joint.

  Part of the privileged latent state a teacher policy sees. ``Entity.data``
  deliberately refuses to serve ``joint_torques`` because the name is ambiguous,
  so read the actuation-space output the same way ``joint_torques_l2`` does.
  """
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.actuator_force[:, asset_cfg.actuator_ids]


def joint_acc(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Joint accelerations, one value per joint.

  Reaches O(1e2-1e3) rad/s^2 at a 200 Hz physics step, so scale it down and clip
  it in the observation term rather than feeding the raw magnitude to a network.
  """
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.joint_acc[:, asset_cfg.joint_ids]
