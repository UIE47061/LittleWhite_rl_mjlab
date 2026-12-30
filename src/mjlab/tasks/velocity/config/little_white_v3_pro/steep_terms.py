"""Commands, rewards, events and limits for the steep task.

Most of it only acts on the two columns with steep faces, ``steep_up`` and ``steep_down``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp.terrain_utils import terrain_normal_from_sensors
from mjlab.terrains.steep import PLATFORM_WIDTH, STEEP_TERRAIN_NAMES, steep_degrees
from mjlab.utils.lab_api.math import (
  quat_apply_inverse,
  quat_from_euler_xyz,
  quat_mul,
  wrap_to_pi,
  yaw_quat,
)

from .commands import RoboGaugeVelocityCommand, RoboGaugeVelocityCommandCfg


def on_column(env, name: str) -> torch.Tensor:
  """Which robots belong to the column ``name``. This never changes during a run."""
  terrain = env.scene.terrain
  names = tuple(terrain.cfg.terrain_generator.sub_terrains)
  if name not in names:
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  return terrain.terrain_types == names.index(name)


def on_steep(env) -> torch.Tensor:
  return on_column(env, "steep_up") | on_column(env, "steep_down")


def turn_between_faces(env) -> torch.Tensor:
  """The pit has a face every 90 degrees, the ridge every 180."""
  quarter = 0.5 * math.pi
  return torch.where(on_column(env, "steep_down"), 2 * quarter, quarter)


def random_face(env, env_ids: torch.Tensor) -> torch.Tensor:
  """Heading in rad towards one face of the robot's own patch."""
  turn = turn_between_faces(env)[env_ids]
  return turn * torch.randint(0, 4, (len(env_ids),), device=env.device)


def steep_angle(env) -> torch.Tensor:
  """Angle in rad of the steep face a robot trains on; zero on every other column."""
  levels = env.scene.terrain.terrain_levels
  angle = torch.zeros(env.num_envs, device=env.device)
  for name in STEEP_TERRAIN_NAMES:
    table = torch.tensor(steep_degrees(name), device=env.device).deg2rad()
    angle = torch.where(on_column(env, name), table[levels], angle)
  return angle


# Commands.


class SteepVelocityCommand(RoboGaugeVelocityCommand):
  """On the steep columns: walk straight up or down the face, slowly.

  Sideways the V3 Pro tips over at about 30 degrees, so a steep face can only be walked
  head on. As a driver would, the command turns the robot back towards the nearest face,
  with a small error that is drawn anew with every command.
  """

  def __init__(self, cfg: SteepVelocityCommandCfg, env):
    super().__init__(cfg, env)
    self._up, self._down = on_column(env, "steep_up"), on_column(env, "steep_down")
    self._steep = self._up | self._down
    self._turn = turn_between_faces(env)
    self._speed = torch.zeros(self.num_envs, device=self.device)
    self._backward = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    self._heading_error = torch.zeros(self.num_envs, device=self.device)

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)
    cfg = self.cfg
    low, high = cfg.steep_speed_range
    draw = torch.rand(len(env_ids), 3, device=self.device)
    self._speed[env_ids] = low + (high - low) * draw[:, 0]
    self._backward[env_ids] = draw[:, 1] < cfg.steep_backward_share
    self._heading_error[env_ids] = cfg.steep_heading_error * (2 * draw[:, 2] - 1)

  def _update_command(self) -> None:
    super()._update_command()
    height = self.robot.data.root_link_pos_w[:, 2] - self._env.scene.env_origins[:, 2]
    # Backwards means facing uphill and stepping down again. Out of the pit it would mean
    # climbing backwards, so there it only starts once the robot is up on the face.
    self._backward &= ~self._up | (height > 0.5)
    heading = self.robot.data.heading_w
    face = torch.round(heading / self._turn) * self._turn
    turn = wrap_to_pi(face + self._heading_error - heading)
    limit = self.cfg.steep_turn_limit
    command = torch.stack(
      (
        torch.where(self._backward, -self._speed, self._speed),
        torch.zeros_like(turn),
        (self.cfg.steep_turn_gain * turn).clamp(-limit, limit),
      ),
      dim=1,
    )
    moving = self._steep & ~self.is_standing_env
    self.vel_command_b[moving] = command[moving]


@dataclass(kw_only=True)
class SteepVelocityCommandCfg(RoboGaugeVelocityCommandCfg):
  steep_speed_range: tuple[float, float] = (0.15, 0.45)
  """Horizontal m/s. On 45 degrees the way along the face is 1.4 times as long."""
  steep_backward_share: float = 0.2
  steep_heading_error: float = 0.15  # rad
  steep_turn_gain: float = 1.5  # 1/s
  steep_turn_limit: float = 0.6  # rad/s

  def build(self, env) -> SteepVelocityCommand:
    return SteepVelocityCommand(self, env)


# Rewards.


def progress(env, command_name: str, steep_scale: float) -> torch.Tensor:
  """Speed in the commanded direction, as a share of the command.

  The tracking reward alone pays 70 percent for standing still against 0.3 m/s, which is
  a better deal than risking a fall on a hard slope or stair. This one pays nothing for
  standing still, and ``steep_scale`` times as much on the steep columns.
  """
  robot = env.scene["robot"].data
  command = env.command_manager.get_command(command_name)[:, :2]
  speed = torch.linalg.vector_norm(command, dim=1)
  velocity = quat_apply_inverse(
    yaw_quat(robot.root_link_quat_w), robot.root_link_lin_vel_w
  )[:, :2]
  share = (velocity * command).sum(dim=1) / speed.clamp(min=0.05).square()
  share = share.clamp(-1.0, 1.0) * (speed > 0.05)
  return torch.where(on_steep(env), steep_scale * share, share)


def stand_still_on_the_flat(
  env, sensor_name: str, free_degrees: float, full_degrees: float, **params
) -> torch.Tensor:
  """The home-pose penalty for standing, faded out as the ground gets steep.

  In the home pose the V3 Pro tips over backwards at 34 degrees. To stand on more it has
  to crouch and lean, and must not pay for that.
  """
  normal = terrain_normal_from_sensors(env, (sensor_name,))
  slope = torch.rad2deg(torch.acos(normal[:, 2].clamp(-1.0, 1.0)))
  weight = ((full_degrees - slope) / (full_degrees - free_degrees)).clamp(0.0, 1.0)
  return mdp.stand_still_joint_deviation_l1(env, **params) * weight


def belly_close_to_stairs(
  env, sensor_name: str, belly_depth: float, margin: float
) -> torch.Tensor:
  """0 with ``margin`` or more between belly and stairs, 1 when they touch.

  ``belly_depth`` is how far the bottom lies below the middle of the base, where the
  rays start. Only on the stairs: on a steep face the robot has to crouch.
  """
  distances = env.scene[sensor_name].data.distances
  distances = torch.where(distances < 0.0, torch.inf, distances)
  room = distances.amin(dim=1) - belly_depth
  close = (1.0 - room / margin).clamp(0.0, 1.0)
  return close * (on_column(env, "stairs_up") | on_column(env, "stairs_down"))


def tilt_barrier_on_slopes(
  env, free_angle: float, margin: float, angle_scale: float, max_penalty: float
) -> torch.Tensor:
  """``root_tilt_barrier`` that starts ``margin`` past the slope the robot is on."""
  gravity_z = env.scene["robot"].data.projected_gravity_b[:, 2]
  tilt = torch.acos((-gravity_z).clamp(-1.0, 1.0))
  free = (steep_angle(env) + margin).clamp(min=free_angle)
  return ((tilt - free).clamp(min=0.0) / angle_scale).square().clamp(max=max_penalty)


# End of an episode.


def bad_orientation_on_slopes(env, limit_angle: float, margin: float) -> torch.Tensor:
  gravity_z = env.scene["robot"].data.projected_gravity_b[:, 2]
  tilt = torch.acos((-gravity_z).clamp(-1.0, 1.0))
  return tilt > (steep_angle(env) + margin).clamp(min=limit_angle)


def crossed_the_face(env, distance: float) -> torch.Tensor:
  """The robot has left its steep face behind: a success, not a fall.

  Without this it walks on into the next patch, where it would have to go down head
  first into another pit, and a fall there counts against the climb it has just done.
  """
  robot = env.scene["robot"].data.root_link_pos_w
  x, y = (robot - env.scene.env_origins)[:, :2].abs().unbind(dim=1)
  out = torch.where(on_column(env, "steep_down"), x, torch.maximum(x, y))
  return on_steep(env) & (out > distance)


# Events.


def steep_foot_friction(
  env, env_ids, ranges: tuple[float, float], asset_cfg: SceneEntityCfg
) -> None:
  """A foot slides off any slope above atan(friction): 45 degrees needs more than 1.0."""
  del env_ids
  dr.geom_friction(
    env,
    on_steep(env).nonzero().flatten(),
    asset_cfg=asset_cfg,
    operation="abs",
    ranges=ranges,
    shared_random=True,
  )


def reset_base_facing_slope(
  env, env_ids, pose_range: dict, velocity_range: dict, steep_yaw: float
) -> None:
  """As the usual reset, but on the steep columns facing one of the faces."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  steep = on_steep(env)[env_ids]
  face = wrap_to_pi(random_face(env, env_ids))
  if (~steep).any():
    envs_mdp.reset_root_state_uniform(env, env_ids[~steep], pose_range, velocity_range)
  for yaw in face[steep].unique().tolist():
    ids = env_ids[steep & (face == yaw)]
    pose = {**pose_range, "yaw": (yaw - steep_yaw, yaw + steep_yaw)}
    envs_mdp.reset_root_state_uniform(env, ids, pose, velocity_range)


FACE_POSES = {  # thigh and calf in rad, height of the base above the face in m
  "steep_up": (1.399, -2.164, 0.19),
  "steep_down": (0.763, -2.193, 0.19),
}
"""Crouched, with the body 6 cm uphill of its usual place over the feet. The home pose
tips over at 34 degrees, these at 50. They are only a start; the policy moves on freely."""
FACE_POSE_DEGREES = 45.0


def start_on_the_face(
  env,
  env_ids,
  share: float,
  distance: tuple[float, float],
  asset_cfg: SceneEntityCfg,
) -> None:
  """Put some robots of the steep columns straight on the face.

  The first step from flat ground on to a steep face is the hardest one, and before a
  robot has mastered it, it never gets to practise on the face itself.
  Has to come after the usual resets of base and joints, which it replaces.
  """
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  robot = env.scene[asset_cfg.name]
  for name, (thigh, calf, height) in FACE_POSES.items():
    chosen = torch.rand(len(env_ids), device=env.device) < share
    ids = env_ids[chosen & on_column(env, name)[env_ids]]
    n = len(ids)
    if n == 0:
      continue
    uphill = 1.0 if name == "steep_up" else -1.0
    angle = steep_angle(env)[ids]
    draw = torch.rand(n, 3, device=env.device)
    out = distance[0] + (distance[1] - distance[0]) * draw[:, 0]
    side = draw[:, 1] - 0.5
    yaw = random_face(env, ids)
    # How much of the crouch this angle needs: none below 15 degrees.
    crouch = ((torch.rad2deg(angle) - 15.0) / (FACE_POSE_DEGREES - 15.0)).clamp(
      0.0, 1.0
    )

    joints = robot.data.default_joint_pos[ids][:, asset_cfg.joint_ids].clone()
    home_height = robot.data.default_root_state[ids, 2]
    for column, joint in enumerate(asset_cfg.joint_names):
      target = thigh if "thigh" in joint else calf if "calf" in joint else 0.0
      joints[:, column] += crouch * (target - joints[:, column])
    above = home_height + crouch * (height + 0.01 - home_height)

    ground = uphill * (out - 0.5 * PLATFORM_WIDTH) * torch.tan(angle)
    along = out - uphill * above * torch.sin(angle)  # the base stands off the face
    position = env.scene.env_origins[ids] + torch.stack(
      (
        along * torch.cos(yaw) - side * torch.sin(yaw),
        along * torch.sin(yaw) + side * torch.cos(yaw),
        ground + above * torch.cos(angle),
      ),
      dim=1,
    )
    zero = torch.zeros_like(yaw)
    on_face = quat_from_euler_xyz(zero, -uphill * angle, yaw)  # nose up on the way up
    turned = quat_from_euler_xyz(zero, zero, 0.2 * (draw[:, 2] - 0.5))
    rotation = quat_mul(on_face, turned)
    robot.write_root_link_pose_to_sim(
      torch.cat((position, rotation), dim=1), env_ids=ids
    )
    robot.write_root_link_velocity_to_sim(
      torch.zeros(n, 6, device=env.device), env_ids=ids
    )
    robot.write_joint_state_to_sim(
      joints, torch.zeros_like(joints), joint_ids=asset_cfg.joint_ids, env_ids=ids
    )


def push_gently_on_slopes(
  env, env_ids, velocity_range: dict, steep_scale: float
) -> None:
  """Pushes, weaker on the steep columns: there a full one tips any gait over."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  steep = on_steep(env)[env_ids]
  gentle = {
    k: (a * steep_scale, b * steep_scale) for k, (a, b) in velocity_range.items()
  }
  for ids, push in ((env_ids[~steep], velocity_range), (env_ids[steep], gentle)):
    if len(ids) > 0:
      envs_mdp.push_by_setting_velocity(env, ids, push)


class calm_steps(ManagerTermBase):
  """Marks the steps on which the policy acts without noise.

  Every robot switches between noisy and calm phases of random length. In a calm phase a
  single step is noisy now and then: what follows it shows whether that nudge was good.
  """

  def __init__(self, cfg, env) -> None:
    super().__init__(env)
    self.in_calm_phase = torch.rand(env.num_envs, device=env.device) < 0.5

  def reset(self, env_ids=None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self.in_calm_phase[ids] = torch.rand_like(self.in_calm_phase[ids].float()) < 0.5

  def __call__(
    self, env, calm_time: float, noisy_time: float, nudge_every: float
  ) -> torch.Tensor:
    dt, chance = env.step_dt, torch.rand(env.num_envs, device=env.device)
    switch = torch.where(self.in_calm_phase, dt / calm_time, dt / noisy_time)
    self.in_calm_phase ^= chance < switch
    nudge = torch.rand(env.num_envs, device=env.device) < dt / nudge_every
    return (self.in_calm_phase & ~nudge).float().unsqueeze(-1)
