"""Randomization that mjlab does not provide."""

import torch

from mjlab.actuator import IdealPdActuator
from mjlab.managers.scene_entity_config import SceneEntityCfg


def motor_output(
  env,
  env_ids: torch.Tensor | None,
  robot_range: tuple[float, float],
  joint_range: tuple[float, float],
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # noqa: B008
) -> None:
  """Weaken or strengthen the motors: one factor per robot times one per joint.

  It takes the place of three terms of the reference task (kp, kd and motor strength),
  which would otherwise multiply. Scaling kp and kd together scales the torque. It is
  written this way because mjlab's ``dr.motor_strength`` does nothing on a
  ``DcMotorActuator``: that motor model never reads the strength factor.

  The factor per robot is there because a low battery or a wrong torque constant
  weakens all 12 motors at once, which 12 separate draws would average away.
  """
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  n = len(env_ids)

  def draw(bounds, count):
    return bounds[0] + (bounds[1] - bounds[0]) * torch.rand(n, count, device=env.device)

  shared = draw(robot_range, 1)
  for motor in env.scene[asset_cfg.name].actuators:
    assert isinstance(motor, IdealPdActuator)
    scale = shared * draw(joint_range, motor.default_stiffness.shape[1])
    motor.set_gains(
      env_ids,
      kp=motor.default_stiffness[env_ids] * scale,
      kd=motor.default_damping[env_ids] * scale,
    )
