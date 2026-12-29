from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from mjlab.entity import Entity
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import BuiltinSensor, ContactSensor
from mjlab.sensor.terrain_height_sensor import TerrainHeightSensor
from mjlab.tasks.velocity.mdp.terrain_utils import terrain_normal_from_sensors
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse
from mjlab.utils.lab_api.string import (
  resolve_matching_names_values,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _upright_factor(asset: Entity) -> torch.Tensor:
  """``clamp(-projected_gravity_z, 0, 1)``: one when level, zero past 90 degrees.

  RPO-Parkour multiplies both tracking rewards by this (its ``rewards.py`` eq. for
  ``track_lin_vel_xy_exp``). The point is that tracking a velocity while falling over is
  not progress: without the factor a tipping robot can still collect most of the largest
  positive term in the reward, which is precisely the regime where it should collect
  none of it.
  """
  return torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 1.0)


def track_linear_velocity(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  upright_gate: bool = False,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward for tracking the commanded base linear velocity.

  The commanded z velocity is assumed to be zero. ``upright_gate`` multiplies the result
  by :func:`_upright_factor`; it defaults to ``False`` so every existing task and
  checkpoint keeps the value it trained under.
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  actual = asset.data.root_link_lin_vel_b
  xy_error = torch.sum(torch.square(command[:, :2] - actual[:, :2]), dim=1)
  z_error = torch.square(actual[:, 2])
  lin_vel_error = xy_error + z_error
  reward = torch.exp(-lin_vel_error / std**2)
  if upright_gate:
    reward = reward * _upright_factor(asset)
  return reward


def track_angular_velocity(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  upright_gate: bool = False,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward heading error for heading-controlled envs, angular velocity for others.

  The commanded xy angular velocities are assumed to be zero. See
  :func:`track_linear_velocity` for ``upright_gate``.
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  actual = asset.data.root_link_ang_vel_b
  z_error = torch.square(command[:, 2] - actual[:, 2])
  xy_error = torch.sum(torch.square(actual[:, :2]), dim=1)
  ang_vel_error = z_error + xy_error
  reward = torch.exp(-ang_vel_error / std**2)
  if upright_gate:
    reward = reward * _upright_factor(asset)
  return reward


class upright:
  """Reward for keeping the base upright.

  Without ``terrain_sensor_names``, penalizes tilt relative to world up (correct for
  flat ground).

  With ``terrain_sensor_names``, penalizes tilt relative to the terrain surface normal.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    self._terrain_sensor_names: tuple[str, ...] | None = cfg.params.get(
      "terrain_sensor_names"
    )
    self._debug_vis_enabled = True
    self._env = env
    self._asset_cfg: SceneEntityCfg = cfg.params.get("asset_cfg", _DEFAULT_ASSET_CFG)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    std: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    terrain_sensor_names: tuple[str, ...] | None = None,
  ) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]

    if asset_cfg.body_ids:
      body_quat_w = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :]  # [B, N, 4]
      body_quat_w = body_quat_w.squeeze(1)  # [B, 4]
    else:
      body_quat_w = asset.data.root_link_quat_w  # [B, 4]

    if terrain_sensor_names is not None:
      terrain_normal = terrain_normal_from_sensors(env, terrain_sensor_names)  # [B, 3]
      # Project terrain normal into body frame. When aligned with the terrain surface
      # this should be (0, 0, 1); XY measures tilt.
      target_b = quat_apply_inverse(body_quat_w, terrain_normal)  # [B, 3]
      xy_squared = torch.sum(torch.square(target_b[:, :2]), dim=1)
    else:
      gravity_w = asset.data.gravity_vec_w  # [3]
      projected_gravity_b = quat_apply_inverse(body_quat_w, gravity_w)
      xy_squared = torch.sum(torch.square(projected_gravity_b[:, :2]), dim=1)

    return torch.exp(-xy_squared / std**2)

  def reset(self, env_ids: torch.Tensor) -> None:
    del env_ids  # Unused.

  def debug_vis(self, visualizer: DebugVisualizer) -> None:
    if not self._debug_vis_enabled or self._terrain_sensor_names is None:
      return

    env = self._env
    asset: Entity = env.scene[self._asset_cfg.name]

    env_indices = list(visualizer.get_env_indices(env.num_envs))
    if not env_indices:
      return

    terrain_normal = terrain_normal_from_sensors(env, self._terrain_sensor_names)
    if self._asset_cfg.body_ids:
      body_quat_w = asset.data.body_link_quat_w[:, self._asset_cfg.body_ids, :].squeeze(
        1
      )
    else:
      body_quat_w = asset.data.root_link_quat_w
    up_local = torch.tensor([0.0, 0.0, 1.0], device=env.device).expand_as(
      body_quat_w[:, :3]
    )
    body_up_w = quat_apply(body_quat_w, up_local)

    positions = asset.data.root_link_pos_w.cpu().numpy()
    offset = np.array([0.0, 0.3, 0.0])
    terrain_normal_np = terrain_normal.cpu().numpy()
    body_up_np = body_up_w.cpu().numpy()
    scale = 0.25

    for i in env_indices:
      origin = positions[i] + offset
      # Terrain normal (magenta).
      visualizer.add_arrow(
        start=origin,
        end=origin + terrain_normal_np[i] * scale,
        color=(0.8, 0.2, 0.8, 0.8),
        width=0.01,
      )
      # Body up (orange).
      visualizer.add_arrow(
        start=origin,
        end=origin + body_up_np[i] * scale,
        color=(1.0, 0.5, 0.0, 0.8),
        width=0.01,
      )


def self_collision_cost(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  force_threshold: float = 10.0,
) -> torch.Tensor:
  """Penalize self-collisions.

  When the sensor provides force history (from ``history_length > 0``),
  counts substeps where any contact force exceeds *force_threshold*.
  Falls back to the instantaneous ``found`` count otherwise.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.force_history is not None:
    # force_history: [B, N, H, 3]
    force_mag = torch.norm(data.force_history, dim=-1)  # [B, N, H]
    hit = (force_mag > force_threshold).any(dim=1)  # [B, H]
    return hit.sum(dim=-1).float()  # [B]
  assert data.found is not None
  return data.found.sum(dim=-1).float()


def body_angular_velocity_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize excessive body angular velocities."""
  asset: Entity = env.scene[asset_cfg.name]
  ang_vel = asset.data.body_link_ang_vel_w[:, asset_cfg.body_ids, :]
  ang_vel = ang_vel.squeeze(1)
  ang_vel_xy = ang_vel[:, :2]  # Don't penalize z-angular velocity.
  return torch.sum(torch.square(ang_vel_xy), dim=1)


def angular_momentum_penalty(
  env: ManagerBasedRlEnv,
  sensor_name: str,
) -> torch.Tensor:
  """Penalize whole-body angular momentum to encourage natural arm swing."""
  angmom_sensor: BuiltinSensor = env.scene[sensor_name]
  angmom = angmom_sensor.data
  angmom_magnitude_sq = torch.sum(torch.square(angmom), dim=-1)
  angmom_magnitude = torch.sqrt(angmom_magnitude_sq)
  env.extras["log"]["Metrics/angular_momentum_mean"] = torch.mean(angmom_magnitude)
  return angmom_magnitude_sq


def feet_air_time(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  threshold_min: float = 0.05,
  threshold_max: float = 0.5,
  command_name: str | None = None,
  command_threshold: float = 0.5,
) -> torch.Tensor:
  """Reward feet air time."""
  sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = sensor.data
  current_air_time = sensor_data.current_air_time
  assert current_air_time is not None
  in_range = (current_air_time > threshold_min) & (current_air_time < threshold_max)
  reward = torch.sum(in_range.float(), dim=1)
  in_air = current_air_time > 0
  num_in_air = torch.sum(in_air.float())
  mean_air_time = torch.sum(current_air_time * in_air.float()) / torch.clamp(
    num_in_air, min=1
  )
  env.extras["log"]["Metrics/air_time_mean"] = mean_air_time
  if command_name is not None:
    command = env.command_manager.get_command(command_name)
    if command is not None:
      linear_norm = torch.norm(command[:, :2], dim=1)
      angular_norm = torch.abs(command[:, 2])
      total_command = linear_norm + angular_norm
      scale = (total_command > command_threshold).float()
      reward *= scale
  return reward


def feet_air_time_at_touchdown(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  threshold: float,
  command_name: str | None = None,
  command_threshold: float = 0.1,
) -> torch.Tensor:
  """Reward completed swing duration when each foot touches down.

  This is the phase-free formulation used by the standard ANYmal velocity task:
  ``last_air_time - threshold`` is paid once on first contact. Short, chattering
  steps are therefore negative, while sufficiently long swings are positive.
  The existing :func:`feet_air_time` instead rewards every frame inside an
  air-time interval and is retained for tasks that rely on that behavior.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  last_air_time = sensor.data.last_air_time
  assert last_air_time is not None, (
    "feet_air_time_at_touchdown requires track_air_time=True"
  )
  first_contact = sensor.compute_first_contact(dt=env.step_dt)
  reward = torch.sum((last_air_time - threshold) * first_contact.float(), dim=1)

  num_landings = torch.sum(first_contact.float())
  mean_air_time = torch.sum(last_air_time * first_contact.float()) / torch.clamp(
    num_landings, min=1
  )
  env.extras["log"]["Metrics/touchdown_air_time_mean"] = mean_air_time

  if command_name is not None:
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    command_magnitude = torch.linalg.norm(command[:, :2], dim=1) + torch.abs(
      command[:, 2]
    )
    reward *= (command_magnitude > command_threshold).float()
  return reward


def touchdown_impact(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  force_threshold: float = 80.0,
  force_scale: float = 80.0,
  max_penalty: float = 25.0,
) -> torch.Tensor:
  """Penalize excessive vertical force at touchdown.

  The maximum vertical force from the sensor history is used for each foot, so
  impacts that occur between policy updates are not lost.  Normal support below
  ``force_threshold`` is free; only the normalized squared excess is penalized.
  The per-environment cost is capped to keep contact outliers from destabilizing
  value learning.
  """
  if force_threshold < 0.0:
    raise ValueError("force_threshold must be non-negative")
  if force_scale <= 0.0:
    raise ValueError("force_scale must be positive")
  if max_penalty <= 0.0:
    raise ValueError("max_penalty must be positive")

  contact_sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = contact_sensor.data
  assert sensor_data.force is not None
  forces = sensor_data.force_history
  if forces is None:
    forces = sensor_data.force.unsqueeze(2)  # [B, N, 1, 3]

  peak_vertical = torch.amax(torch.abs(forces[..., 2]), dim=-1)  # [B, N]
  first_contact = contact_sensor.compute_first_contact(dt=env.step_dt)
  excess = torch.clamp(peak_vertical - force_threshold, min=0.0) / force_scale
  cost = torch.sum(torch.square(excess) * first_contact.float(), dim=1)

  landed = first_contact.float()
  num_landings = torch.sum(landed)
  mean_peak_force = torch.sum(peak_vertical * landed) / torch.clamp(num_landings, min=1)
  env.extras["log"]["Metrics/peak_landing_force_mean"] = mean_peak_force
  return torch.clamp(cost, max=max_penalty)


def touchdown_tangential_impact(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  max_horizontal_ratio: float = 0.4,
  force_scale: float = 40.0,
  max_penalty: float = 25.0,
) -> torch.Tensor:
  """Penalize sticky horizontal impulses only when a foot touches down.

  Propulsive contact below ``max_horizontal_ratio * |Fz|`` is free.  For each
  foot, the worst excess over the sensor-history window is normalized, squared,
  gated on first contact, and capped.  This targets high-friction trip impulses
  without suppressing ordinary stance forces.
  """
  if max_horizontal_ratio < 0.0:
    raise ValueError("max_horizontal_ratio must be non-negative")
  if force_scale <= 0.0:
    raise ValueError("force_scale must be positive")
  if max_penalty <= 0.0:
    raise ValueError("max_penalty must be positive")

  contact_sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = contact_sensor.data
  assert sensor_data.force is not None
  forces = sensor_data.force_history
  if forces is None:
    forces = sensor_data.force.unsqueeze(2)  # [B, N, 1, 3]

  horizontal = torch.linalg.vector_norm(forces[..., :2], dim=-1)
  vertical = torch.abs(forces[..., 2])
  excess = torch.clamp(horizontal - max_horizontal_ratio * vertical, min=0.0)
  peak_excess = torch.amax(excess, dim=-1) / force_scale  # [B, N]
  peak_horizontal = torch.amax(horizontal, dim=-1)  # [B, N]
  first_contact = contact_sensor.compute_first_contact(dt=env.step_dt)
  cost = torch.sum(torch.square(peak_excess) * first_contact.float(), dim=1)

  landed = first_contact.float()
  num_landings = torch.sum(landed)
  mean_peak_horizontal = torch.sum(peak_horizontal * landed) / torch.clamp(
    num_landings, min=1
  )
  env.extras["log"]["Metrics/peak_touchdown_tangential_force_mean"] = (
    mean_peak_horizontal
  )
  return torch.clamp(cost, max=max_penalty)


def root_tilt_barrier(
  env: ManagerBasedRlEnv,
  free_angle: float = 0.261799,
  angle_scale: float = 0.261799,
  max_penalty: float = 25.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize tilt beyond a free recovery margin with a bounded barrier.

  The ordinary flat-orientation cost is deliberately gentle near upright and
  does not strongly distinguish a recoverable lean from an imminent fall. This
  term is zero through ``free_angle`` (15 degrees by default), then grows with
  the squared normalized excess. It teaches active recovery under pushes while
  leaving the normal gait's roll and pitch unmodified.
  """
  if free_angle < 0.0:
    raise ValueError("free_angle must be non-negative")
  if angle_scale <= 0.0:
    raise ValueError("angle_scale must be positive")
  if max_penalty <= 0.0:
    raise ValueError("max_penalty must be positive")

  asset: Entity = env.scene[asset_cfg.name]
  projected_gravity = asset.data.projected_gravity_b
  tilt = torch.acos(torch.clamp(-projected_gravity[:, 2], min=-1.0, max=1.0))
  excess = torch.clamp(tilt - free_angle, min=0.0) / angle_scale
  return torch.clamp(torch.square(excess), max=max_penalty)


class touchdown_foot_velocity:
  """Penalize residual horizontal swing velocity immediately before touchdown.

  High-friction ground can stop a foot almost instantly, so the velocity after
  contact may be near zero even though the resulting impulse tips the robot.
  This stateful term caches the foot-site velocity from the previous policy
  step and charges its thresholded magnitude only when the contact sensor
  reports a new landing.  The cost is capped to keep isolated bad contacts from
  destabilizing value learning.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
    asset: Entity = env.scene[asset_cfg.name]
    current_velocity = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]
    self.previous_foot_velocity = torch.zeros_like(current_velocity)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self.previous_foot_velocity[env_ids] = 0.0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    speed_threshold: float = 0.2,
    speed_scale: float = 0.5,
    max_penalty: float = 25.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    if speed_threshold < 0.0:
      raise ValueError("speed_threshold must be non-negative")
    if speed_scale <= 0.0:
      raise ValueError("speed_scale must be positive")
    if max_penalty <= 0.0:
      raise ValueError("max_penalty must be positive")

    asset: Entity = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene[sensor_name]
    current_velocity = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]
    previous_speed = torch.linalg.vector_norm(self.previous_foot_velocity, dim=-1)
    first_contact = contact_sensor.compute_first_contact(dt=env.step_dt)

    excess = torch.clamp(previous_speed - speed_threshold, min=0.0) / speed_scale
    landed = first_contact.float()
    cost = torch.sum(torch.square(excess) * landed, dim=1)
    num_landings = torch.sum(landed)
    mean_touchdown_speed = torch.sum(previous_speed * landed) / torch.clamp(
      num_landings, min=1
    )
    env.extras["log"]["Metrics/touchdown_foot_xy_speed_mean"] = mean_touchdown_speed

    self.previous_foot_velocity.copy_(current_velocity)
    return torch.clamp(cost, max=max_penalty)


def feet_clearance_body(
  env: ManagerBasedRlEnv,
  target_height: float,
  speed_tanh_mult: float | None = None,
  command_name: str | None = None,
  command_threshold: float = 0.05,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize swing-foot height away from a target measured in the BASE frame.

  Port of HIMLoco's ``_reward_foot_clearance`` (the reference implementation for
  blind stair climbing). Two properties distinguish it from :func:`feet_clearance`,
  and both matter:

  * The error is **squared**, so its gradient with respect to foot height grows with
    the error. :func:`feet_clearance` uses an absolute error, whose height gradient
    is constant -- which makes shrinking the velocity factor the cheaper way to
    reduce the cost, i.e. it discourages moving the feet at all while the target is
    out of reach.
  * Height is measured in the **base frame** against a negative target, so the term
    couples to base height: raising the body and folding the leg both help. Pair it
    with :func:`base_height_terrain_l2`, which regulates the other half of that pair.

  Velocity-weighted, so stance feet (which are not moving) contribute ~0 and the
  term shapes the swing phase only.

  Args:
    target_height: Target foot height in the base frame, metres. **Negative** (the
      foot is below the base). Ground clearance is ``base_height + target_height``.
    command_name: If set, the term is gated on a nonzero velocity command.
    command_threshold: Gate threshold on ``|cmd_xy| + |cmd_yaw|``.
    asset_cfg: Must have ``site_names`` populated with the foot sites.
  """
  asset: Entity = env.scene[asset_cfg.name]
  root_pos_w = asset.data.root_link_pos_w.unsqueeze(1)  # [B, 1, 3]
  root_vel_w = asset.data.root_link_lin_vel_w.unsqueeze(1)  # [B, 1, 3]
  foot_pos_w = asset.data.site_pos_w[:, asset_cfg.site_ids]  # [B, F, 3]
  foot_vel_w = asset.data.site_lin_vel_w[:, asset_cfg.site_ids]  # [B, F, 3]

  num_feet = foot_pos_w.shape[1]
  quat_w = asset.data.root_link_quat_w.unsqueeze(1).expand(-1, num_feet, -1)
  foot_pos_b = quat_apply_inverse(quat_w, foot_pos_w - root_pos_w)  # [B, F, 3]
  foot_vel_b = quat_apply_inverse(quat_w, foot_vel_w - root_vel_w)  # [B, F, 3]

  height_error = torch.square(foot_pos_b[..., 2] - target_height)  # [B, F]
  lateral_speed = torch.linalg.vector_norm(foot_vel_b[..., :2], dim=-1)  # [B, F]
  if speed_tanh_mult is not None:
    if speed_tanh_mult <= 0.0:
      raise ValueError("speed_tanh_mult must be positive")
    lateral_speed = torch.tanh(speed_tanh_mult * lateral_speed)
  cost = torch.sum(height_error * lateral_speed, dim=1)

  env.extras["log"]["Metrics/foot_height_body_mean"] = foot_pos_b[..., 2].mean()

  if command_name is not None:
    command = env.command_manager.get_command(command_name)
    if command is not None:
      total_command = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
      cost = cost * (total_command > command_threshold).float()
  return cost


def base_height_terrain_l2(
  env: ManagerBasedRlEnv,
  target_height: float,
  sensor_name: str = "foot_height_scan",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize base height away from a target, measured relative to the terrain.

  Port of HIMLoco's ``_reward_base_height``, which measures against
  ``_get_base_heights()`` rather than world z. :func:`base_height_l2` and
  :func:`track_base_height_exp` both use world z and so assume flat ground -- on a
  raised step they would make the robot crouch to hit the world-z target.

  Ground height is the mean terrain z under the feet, taken from the per-foot
  ``TerrainHeightSensor`` frames; this stays continuous as the robot rolls onto a
  stair, whereas a median over the base footprint jumps by a full step height.

  Without this term nothing prevents the policy from crouching, and a crouched
  quadruped cannot get a foot over a riser -- so it is the necessary partner of
  :func:`feet_clearance_body`.
  """
  return torch.square(
    _base_height_terrain_error(env, target_height, sensor_name, asset_cfg)
  )


def _base_height_terrain_error(
  env: ManagerBasedRlEnv,
  target_height: float,
  sensor_name: str,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Signed terrain-relative base-height error, shared by the l1/l2 forms."""
  sensor = env.scene[sensor_name]
  assert isinstance(sensor, TerrainHeightSensor), (
    f"'{sensor_name}' must be a TerrainHeightSensor, got {type(sensor).__name__}."
  )
  data = sensor.data
  ground_z = data.frame_pos_w[..., 2] - data.heights  # [B, F]
  asset: Entity = env.scene[asset_cfg.name]
  height = asset.data.root_link_pos_w[:, 2] - ground_z.mean(dim=-1)
  env.extras["log"]["Metrics/base_height_terrain_mean"] = height.mean()
  return height - target_height


def feet_clearance(
  env: ManagerBasedRlEnv,
  target_height: float,
  height_sensor_name: str,
  command_name: str | None = None,
  command_threshold: float = 0.01,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize deviation from target clearance height, weighted by foot velocity."""
  asset: Entity = env.scene[asset_cfg.name]
  height_sensor = env.scene[height_sensor_name]
  assert isinstance(height_sensor, TerrainHeightSensor), (
    f"feet_clearance requires a TerrainHeightSensor, got {type(height_sensor).__name__}"
  )
  foot_height = height_sensor.data.heights  # [B, F]
  foot_vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]  # [B, F, 2]
  vel_norm = torch.norm(foot_vel_xy, dim=-1)  # [B, F]
  delta = torch.abs(foot_height - target_height)  # [B, F]
  cost = torch.sum(delta * vel_norm, dim=1)  # [B]
  if command_name is not None:
    command = env.command_manager.get_command(command_name)
    if command is not None:
      linear_norm = torch.norm(command[:, :2], dim=1)
      angular_norm = torch.abs(command[:, 2])
      total_command = linear_norm + angular_norm
      active = (total_command > command_threshold).float()
      cost = cost * active
  return cost


class feet_swing_height:
  """Penalize deviation from target swing height, evaluated at landing."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    height_sensor = env.scene[cfg.params["height_sensor_name"]]
    assert isinstance(height_sensor, TerrainHeightSensor), (
      f"feet_swing_height requires a TerrainHeightSensor, got {type(height_sensor).__name__}"
    )
    num_feet = height_sensor.num_frames
    self.peak_heights = torch.zeros(
      (env.num_envs, num_feet), device=env.device, dtype=torch.float32
    )
    self.step_dt = env.step_dt

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    height_sensor_name: str,
    target_height: float,
    command_name: str,
    command_threshold: float,
  ) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene[sensor_name]
    command = env.command_manager.get_command(command_name)
    assert command is not None
    height_sensor: TerrainHeightSensor = env.scene[height_sensor_name]
    foot_heights = height_sensor.data.heights
    in_air = contact_sensor.data.found == 0
    self.peak_heights = torch.where(
      in_air,
      torch.maximum(self.peak_heights, foot_heights),
      self.peak_heights,
    )
    first_contact = contact_sensor.compute_first_contact(dt=self.step_dt)
    linear_norm = torch.norm(command[:, :2], dim=1)
    angular_norm = torch.abs(command[:, 2])
    total_command = linear_norm + angular_norm
    active = (total_command > command_threshold).float()
    error = self.peak_heights / target_height - 1.0
    cost = torch.sum(torch.square(error) * first_contact.float(), dim=1) * active
    num_landings = torch.sum(first_contact.float())
    peak_heights_at_landing = self.peak_heights * first_contact.float()
    mean_peak_height = torch.sum(peak_heights_at_landing) / torch.clamp(
      num_landings, min=1
    )
    env.extras["log"]["Metrics/peak_height_mean"] = mean_peak_height
    self.peak_heights = torch.where(
      first_contact,
      torch.zeros_like(self.peak_heights),
      self.peak_heights,
    )
    return cost


def feet_slip(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  command_threshold: float | None = 0.01,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize contact sliding; ``None`` also penalizes zero-command slip."""
  asset: Entity = env.scene[asset_cfg.name]
  contact_sensor: ContactSensor = env.scene[sensor_name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  linear_norm = torch.norm(command[:, :2], dim=1)
  angular_norm = torch.abs(command[:, 2])
  total_command = linear_norm + angular_norm
  active = (
    torch.ones_like(total_command)
    if command_threshold is None
    else (total_command > command_threshold).float()
  )
  assert contact_sensor.data.found is not None
  in_contact = (contact_sensor.data.found > 0).float()  # [B, N]
  foot_vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]  # [B, N, 2]
  vel_xy_norm = torch.norm(foot_vel_xy, dim=-1)  # [B, N]
  vel_xy_norm_sq = torch.square(vel_xy_norm)  # [B, N]
  cost = torch.sum(vel_xy_norm_sq * in_contact, dim=1) * active
  num_in_contact = torch.sum(in_contact)
  mean_slip_vel = torch.sum(vel_xy_norm * in_contact) / torch.clamp(
    num_in_contact, min=1
  )
  env.extras["log"]["Metrics/slip_velocity_mean"] = mean_slip_vel
  return cost


def soft_landing(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str | None = None,
  command_threshold: float = 0.05,
) -> torch.Tensor:
  """Penalize high impact forces at landing to encourage soft footfalls."""
  contact_sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = contact_sensor.data
  assert sensor_data.force is not None
  forces = sensor_data.force  # [B, N, 3]
  force_magnitude = torch.norm(forces, dim=-1)  # [B, N]
  first_contact = contact_sensor.compute_first_contact(dt=env.step_dt)  # [B, N]
  landing_impact = force_magnitude * first_contact.float()  # [B, N]
  cost = torch.sum(landing_impact, dim=1)  # [B]
  num_landings = torch.sum(first_contact.float())
  mean_landing_force = torch.sum(landing_impact) / torch.clamp(num_landings, min=1)
  env.extras["log"]["Metrics/landing_force_mean"] = mean_landing_force
  if command_name is not None:
    command = env.command_manager.get_command(command_name)
    if command is not None:
      linear_norm = torch.norm(command[:, :2], dim=1)
      angular_norm = torch.abs(command[:, 2])
      total_command = linear_norm + angular_norm
      active = (total_command > command_threshold).float()
      cost = cost * active
  return cost


def feet_tangential_contact_force(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  max_horizontal_ratio: float = 0.6,
  force_scale: float = 50.0,
) -> torch.Tensor:
  """Penalize excessive horizontal foot force relative to vertical support.

  On high-friction ground, a foot with residual swing velocity can stick at
  touchdown and turn its horizontal momentum into a large pitch/roll impulse.
  Ordinary slip costs do not see this failure because the foot is not sliding.
  This term leaves normal propulsive contact below ``max_horizontal_ratio``
  untouched and applies a squared cost only to the excess. When contact-force
  history is available, the worst substep in the policy interval is used so a
  short impact cannot disappear before the reward is evaluated.

  The sensor force must be expressed in the world frame, as it is for a
  ``ContactSensorCfg`` using ``reduce="netforce"``.
  """
  if max_horizontal_ratio < 0.0:
    raise ValueError("max_horizontal_ratio must be non-negative")
  if force_scale <= 0.0:
    raise ValueError("force_scale must be positive")

  contact_sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = contact_sensor.data
  assert sensor_data.force is not None
  forces = sensor_data.force_history
  if forces is None:
    forces = sensor_data.force.unsqueeze(2)  # [B, N, 1, 3]

  horizontal = torch.linalg.vector_norm(forces[..., :2], dim=-1)
  vertical = torch.abs(forces[..., 2])
  excess = torch.clamp(horizontal - max_horizontal_ratio * vertical, min=0.0)
  cost_per_substep = torch.sum(torch.square(excess / force_scale), dim=1)
  return torch.amax(cost_per_substep, dim=-1)


class variable_posture:
  """Penalize deviation from default pose with speed-dependent tolerance.

  Uses per-joint standard deviations to control how much each joint can deviate
  from default pose. Smaller std = stricter (less deviation allowed), larger
  std = more forgiving. The reward is: exp(-mean(error² / std²))

  Three speed regimes (based on linear + angular command velocity):
    - std_standing (speed < walking_threshold): Tight tolerance for holding pose.
    - std_walking (walking_threshold <= speed < running_threshold): Moderate.
    - std_running (speed >= running_threshold): Loose tolerance for large motion.

  Tune std values per joint based on how much motion that joint needs at each
  speed. Map joint name patterns to std values, e.g. {".*knee.*": 0.35}.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset: Entity = env.scene[cfg.params["asset_cfg"].name]
    default_joint_pos = asset.data.default_joint_pos
    assert default_joint_pos is not None
    self.default_joint_pos = default_joint_pos

    _, joint_names = asset.find_joints(cfg.params["asset_cfg"].joint_names)

    _, _, std_standing = resolve_matching_names_values(
      data=cfg.params["std_standing"],
      list_of_strings=joint_names,
    )
    self.std_standing = torch.tensor(
      std_standing, device=env.device, dtype=torch.float32
    )

    _, _, std_walking = resolve_matching_names_values(
      data=cfg.params["std_walking"],
      list_of_strings=joint_names,
    )
    self.std_walking = torch.tensor(std_walking, device=env.device, dtype=torch.float32)

    _, _, std_running = resolve_matching_names_values(
      data=cfg.params["std_running"],
      list_of_strings=joint_names,
    )
    self.std_running = torch.tensor(std_running, device=env.device, dtype=torch.float32)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    std_standing,
    std_walking,
    std_running,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    walking_threshold: float = 0.5,
    running_threshold: float = 1.5,
  ) -> torch.Tensor:
    del std_standing, std_walking, std_running  # Unused.

    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None

    linear_speed = torch.norm(command[:, :2], dim=1)
    angular_speed = torch.abs(command[:, 2])
    total_speed = linear_speed + angular_speed

    standing_mask = (total_speed < walking_threshold).float()
    walking_mask = (
      (total_speed >= walking_threshold) & (total_speed < running_threshold)
    ).float()
    running_mask = (total_speed >= running_threshold).float()

    std = (
      self.std_standing * standing_mask.unsqueeze(1)
      + self.std_walking * walking_mask.unsqueeze(1)
      + self.std_running * running_mask.unsqueeze(1)
    )

    current_joint_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    desired_joint_pos = self.default_joint_pos[:, asset_cfg.joint_ids]
    error_squared = torch.square(current_joint_pos - desired_joint_pos)

    return torch.exp(-torch.mean(error_squared / (std**2), dim=1))


def lin_vel_z_l2(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Penalize vertical base velocity (L2)."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.square(asset.data.root_link_lin_vel_b[:, 2])


def ang_vel_xy_l2(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Penalize roll/pitch base angular velocity (L2)."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.sum(torch.square(asset.data.root_link_ang_vel_b[:, :2]), dim=1)


def joint_deviation_l1(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Penalize joint deviation from the default pose (L1)."""
  asset: Entity = env.scene[asset_cfg.name]
  default_joint_pos = asset.data.default_joint_pos
  assert default_joint_pos is not None
  angle = (
    asset.data.joint_pos[:, asset_cfg.joint_ids]
    - default_joint_pos[:, asset_cfg.joint_ids]
  )
  return torch.sum(torch.abs(angle), dim=1)


def stand_still_joint_deviation_l1(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.06,
  command_dim: int = 2,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize deviation from the default pose only for near-zero commands."""
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  is_standing = torch.norm(command[:, :command_dim], dim=1) < command_threshold
  return joint_deviation_l1(env, asset_cfg) * is_standing.float()


def stair_height_gain(
  env: ManagerBasedRlEnv,
  stair_terrain_names: tuple[str, ...],
  step_height_levels: tuple[float, ...],
  height_sensor_name: str,
  num_steps: int = 1,
  num_steps_by_level: tuple[int, ...] = (),
  deadband: float = 0.01,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward standing higher than the episode's starting ground, on stair terrain only.

  The one thing the working reference's reward set has no equivalent for, and the reason
  it needs none: there, the stairs are a pyramid filling the whole tile, so a position
  target drawn anywhere on it is *up*, and climbing falls out of velocity tracking. On a
  narrow linear course the target can be approached on the flat, so nothing in a purely
  command-driven set pays for height. Measured: 3449 iterations with terrain level,
  success ratio and goal-reached all exactly 0.000 while gait, tracking and falls were the
  best of any arm in this line of work.

  Scored **per foot** and averaged, not on the second-lowest foot. Aligning it exactly
  with the success test was the first attempt and it made the reward too sparse to
  follow: the second-lowest foot pays nothing at all for the first foot placed on a
  riser, so the only gradient appears once two feet are already up. Measured over 1035
  iterations, that stalled in a very specific place -- peak swing clearance reached
  28 mm against a 20 mm riser, so the feet cleared it, while the second-lowest foot
  plateaued at 12.6 mm against an 18 mm success threshold across four windows and
  ``stair_goal_reached`` never fired once. Front feet up, rear legs not following.

  Per-foot averaging pays a quarter for the first foot and keeps a gradient for each of
  the rest, so following through with the rear legs is what earns the remaining
  three quarters. It still reaches exactly one only when *all four* feet are up, which is
  a stricter condition than the success test rather than a looser one.

  ``deadband`` is what makes the value mean something at the small rungs. Without it the
  raw reward sat at 0.17 for an entire 7232-iteration run -- but the level-0 riser is
  0.02 m, so 0.17 of it is **3.4 mm**: ground unevenness, not a partial climb. Reading that
  as progress is what led to a wrong "the robot is starting to lift" conclusion. Below the
  deadband the reward is now exactly zero, and it still reaches one at a full climb.

  Off the named stair terrains this is identically zero, so the slope and flat columns are
  unaffected.
  """
  result = torch.zeros(env.num_envs, device=env.device)
  terrain = env.scene.terrain
  if terrain is None or terrain.cfg.terrain_generator is None:
    return result
  names = tuple(terrain.cfg.terrain_generator.sub_terrains)
  active = tuple(name for name in stair_terrain_names if name in names)
  if not active or not step_height_levels:
    return result
  type_ids = torch.tensor([names.index(name) for name in active], device=env.device)
  on_stairs = torch.isin(terrain.terrain_types, type_ids)

  levels = torch.tensor(step_height_levels, device=env.device)
  level_ids = terrain.terrain_levels.clamp(max=len(step_height_levels) - 1)
  heights = levels[level_ids]
  required = torch.full_like(heights, float(num_steps))
  if num_steps_by_level:
    if len(num_steps_by_level) != len(step_height_levels):
      raise ValueError("num_steps_by_level must match step_height_levels")
    required = torch.tensor(num_steps_by_level, device=env.device, dtype=heights.dtype)[
      level_ids
    ]
  target = required * heights

  height_sensor = env.scene[height_sensor_name]
  assert isinstance(height_sensor, TerrainHeightSensor), (
    f"stair_height_gain requires a TerrainHeightSensor, got "
    f"{type(height_sensor).__name__}"
  )
  if deadband < 0.0:
    raise ValueError("deadband must be non-negative")
  ground_z = height_sensor.data.frame_pos_w[..., 2] - height_sensor.data.heights
  gain = ground_z - env.scene.env_origins[:, None, 2]  # [B, F], per foot
  span = (target - deadband).clamp_min(1.0e-6)
  fraction = torch.clamp((gain - deadband) / span.unsqueeze(1), 0.0, 1.0)
  return fraction.mean(dim=1) * on_stairs.float()


def _action_term_slice(env: ManagerBasedRlEnv, action_name: str) -> slice:
  """Return the column slice of the named action term in the flat action vector."""
  offset = 0
  for name, dim in zip(
    env.action_manager.active_terms,
    env.action_manager.action_term_dim,
    strict=True,
  ):
    if name == action_name:
      return slice(offset, offset + dim)
    offset += dim
  raise KeyError(f"Action term '{action_name}' not found.")


def action_smoothness(
  env: ManagerBasedRlEnv,
  action_name: str,
  max_penalty: float = 200.0,
) -> torch.Tensor:
  """Second-order action smoothness penalty for a single action term.

  Penalizes ``||a_t - 2 a_{t-1} + a_{t-2}||^2`` over the named action term's
  columns (in the IsaacLab task this is applied to the leg joints).
  """
  sl = _action_term_slice(env, action_name)
  a_t = env.action_manager.action[:, sl]
  a_t1 = env.action_manager.prev_action[:, sl]
  a_t2 = env.action_manager.prev_prev_action[:, sl]
  diff2 = a_t - 2.0 * a_t1 + a_t2
  penalty = torch.sum(torch.square(diff2), dim=1)
  return torch.clamp(penalty, min=0.0, max=max_penalty)
