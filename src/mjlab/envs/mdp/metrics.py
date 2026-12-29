from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.metrics_manager import MetricsTermCfg


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def mean_action_magnitude(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Mean absolute action magnitude after the training safety bound."""
  return torch.mean(torch.abs(env.action_manager.action), dim=-1)


def action_saturation(env: ManagerBasedRlEnv, threshold: float = 0.98) -> torch.Tensor:
  """Fraction of action dimensions at the policy-output boundary."""
  if threshold <= 0.0:
    raise ValueError("threshold must be positive")
  return torch.mean((torch.abs(env.action_manager.action) >= threshold).float(), dim=-1)


def mean_action_rate(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Mean absolute first difference of the policy actions."""
  action_rate = env.action_manager.action - env.action_manager.prev_action
  return torch.mean(torch.abs(action_rate), dim=-1)


def mean_action_acc(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Mean absolute action acceleration.

  Lower values indicate smoother actions.

  Returns:
    Per-environment scalar. Shape: ``(B,)``.
  """
  # Discrete second derivative: a_t - 2 * a_{t-1} + a_{t-2}.  (B, N)
  action_acc = (
    env.action_manager.action
    - 2 * env.action_manager.prev_action
    + env.action_manager.prev_prev_action
  )
  return torch.mean(torch.abs(action_acc), dim=-1)  # (B,)


def root_tilt_angle(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Root tilt from world up in radians."""
  asset: Entity = env.scene[asset_cfg.name]
  projected_gravity = quat_apply_inverse(
    asset.data.root_link_quat_w, asset.data.gravity_vec_w
  )
  return torch.acos(torch.clamp(-projected_gravity[:, 2], min=-1.0, max=1.0))


def _active_command(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float,
) -> torch.Tensor:
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  return (
    torch.linalg.vector_norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
  ) > command_threshold


def _ordered_foot_contacts(
  sensor: ContactSensor,
  foot_names: tuple[str, str, str, str] | None,
) -> torch.Tensor:
  """Return contacts in FL, FR, RL, RR order using actual sensor slots."""
  found = sensor.data.found
  assert found is not None
  if found.shape[1] != 4:
    raise ValueError("Support metrics require exactly four foot contacts")
  contact = found > 0
  if foot_names is None:
    return contact
  names = sensor.primary_names
  if len(foot_names) != 4 or len(set(foot_names)) != 4:
    raise ValueError(
      "foot_names must contain four distinct feet in FL, FR, RL, RR order"
    )
  if set(foot_names) != set(names):
    raise ValueError(f"foot_names {foot_names} do not match sensor primaries {names}")
  return contact[:, [names.index(name) for name in foot_names]]


def diagonal_support(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  command_threshold: float = 0.1,
  foot_names: tuple[str, str, str, str] | None = None,
) -> torch.Tensor:
  """Report the fraction of active steps using diagonal two-foot support.

  Supply ``foot_names`` in FL, FR, RL, RR order when sensor slots differ.
  Without it, the sensor must already use that order. This is diagnostic only:
  it measures an ANYmal-like diagonal support pattern without rewarding it.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  contact = _ordered_foot_contacts(sensor, foot_names)
  front_left, front_right, rear_left, rear_right = contact.unbind(dim=1)
  diagonal = (
    (front_left == rear_right)
    & (front_right == rear_left)
    & (front_left != front_right)
  )
  active = _active_command(env, command_name, command_threshold)
  return (diagonal & active).float()


class command_aligned_progress_integral:
  """Accumulate command-aligned displacement and commanded distance per episode.

  Exists so a terrain curriculum can score an omnidirectional command. Comparing
  *net displacement from the env origin* against the command, as
  ``terrain_levels_command_ratio`` does, breaks in two ways once the command is
  not forward-only: a signed ``lin_vel_x`` resampled mid-episode sends a
  correctly-tracking robot back toward its origin, and a yaw command curls the
  path into an arc that does the same. Measured over the real command ranges, a
  *perfect* tracker earns a mean ratio of only 0.391 that way -- below the 0.55
  demote threshold -- and it earns less the more faithfully it obeys yaw.

  Integrating the command-aligned speed instead is invariant to both. For a
  perfect tracker ``dot(v, cmd_dir) == |cmd|`` at every step, so the ratio of the
  two integrals is exactly 1.0 by construction, whatever the command does.

  Both sums are stashed on the env for the curriculum to read, following the
  cross-manager convention already used for ``_stair_episode_start_root_pos_w``.
  ``ManagerBasedRlEnv._reset_idx`` runs ``curriculum_manager.compute`` before
  ``metrics_manager.reset``, so the curriculum sees the finished episode's sums
  before :meth:`reset` clears them.

  The reported metric is the instantaneous command-aligned speed, so the episode
  mean stays comparable with ``Metrics/command_aligned_progress``.
  """

  def __init__(self, cfg: MetricsTermCfg, env: ManagerBasedRlEnv):
    del cfg
    self.progress_sum = torch.zeros(env.num_envs, device=env.device)
    self.target_sum = torch.zeros(env.num_envs, device=env.device)
    dynamic_env = cast(Any, env)
    dynamic_env._command_progress_sum = self.progress_sum
    dynamic_env._command_target_sum = self.target_sum

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self.progress_sum[env_ids] = 0.0
    self.target_sum[env_ids] = 0.0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    command_xy = command[:, :2]
    command_speed = torch.linalg.vector_norm(command_xy, dim=1)
    direction = command_xy / command_speed.clamp_min(1.0e-6).unsqueeze(1)

    asset: Entity = env.scene[asset_cfg.name]
    velocity_yaw = quat_apply_inverse(
      yaw_quat(asset.data.root_link_quat_w), asset.data.root_link_lin_vel_w
    )[:, :2]
    progress = torch.sum(velocity_yaw * direction, dim=1)

    self.progress_sum += progress * env.step_dt
    self.target_sum += command_speed * env.step_dt
    return progress
