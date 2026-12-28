"""Level body commands and flat-ground rewards for Little White V4."""

from dataclasses import dataclass

import torch

from mjlab.managers import RewardTermCfg

from .height import configure as configure_height
from .mixed_command import MixedVelocityCommand, MixedVelocityCommandCfg

# Height (cm), forward, reverse, lateral, yaw, hip magnitude, thigh, calf.
TABLE = [
  (-8, 0.3, 0.2, 0.15, 0.3, 0.149, 1.173, -2.141),
  (-6, 0.5, 0.3, 0.2, 0.5, 0.135, 1.107, -2.026),
  (-4, 0.8, 0.4, 0.3, 0.6, 0.124, 1.041, -1.908),
  (-2, 1.2, 0.6, 0.5, 0.8, 0.114, 0.975, -1.785),
  (0, 2.0, 1.0, 1.0, 1.0, 0.106, 0.906, -1.657),
  (1, 1.0, 0.5, 0.4, 0.7, 0.1025, 0.8705, -1.589),
  (2, 0.5, 0.3, 0.2, 0.5, 0.099, 0.835, -1.521),
]


def interpolate(offset, table):
  cm = (offset * 100).clamp(-8, 2)
  index = torch.where(cm < 0, 4 + cm / 2, 4 + cm)
  lo = index.long().clamp(0, 5)
  return torch.lerp(table[lo, 1:], table[lo + 1, 1:], (index - lo)[:, None])


def limit_twist(request, limits):
  x, y, w = request.unbind(1)
  forward, reverse, lateral, yaw = limits[:, :4].unbind(1)
  scale = torch.sqrt(
    (x / torch.where(x >= 0, forward, reverse)).square() + (y / lateral).square()
  ).clamp_min(1)
  return torch.stack((x / scale, y / scale, w.clamp(-yaw, yaw)), 1)


def advance(offset, velocity, goal, request, dt, table):
  # Decelerate within the current envelope before changing height.
  bounds = torch.minimum(interpolate(offset, table), interpolate(goal, table))
  desired = limit_twist(request, bounds)
  safe = (limit_twist(velocity, bounds) - velocity).abs().amax(1) < 1e-5
  step = 0.05 * dt
  height = offset + (goal - offset).clamp(-step, step) * safe
  # Keep the current speed or slow down during the lift.
  changing = (height - goal).abs() > 1e-5
  desired = torch.where(
    changing[:, None], desired.clamp(-velocity.abs(), velocity.abs()), desired
  )
  rate = dt * 2.0
  if isinstance(rate, torch.Tensor) and rate.ndim:
    rate = rate[:, None]
  return height, limit_twist(
    velocity + (desired - velocity).clamp(-rate, rate), interpolate(height, table)
  )


class LevelCommand(MixedVelocityCommand):
  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self.offset = torch.zeros(self.num_envs, device=self.device)
    self.goal = torch.zeros_like(self.offset)
    self.request = torch.zeros_like(self.vel_command_b)
    self.table = torch.tensor(TABLE, device=self.device)
    self.corners = torch.tensor(
      [[0.15085, -0.072], [0.15085, 0.072], [-0.15085, 0.072], [-0.15085, -0.072]],
      device=self.device,
    )
    self.sign = torch.tensor([1.0, -1.0, -1.0, 1.0], device=self.device)
    self.average_load = torch.full((self.num_envs, 4), 0.25, device=self.device)
    self.pose_scale = torch.tensor([0.08, 0.18, 0.23], device=self.device)

  def reset(self, env_ids):
    self.average_load[env_ids] = 0.25
    self.offset[env_ids] = 0
    self.vel_command_b[env_ids] = 0
    return super().reset(env_ids)

  def _resample_command(self, env_ids):
    previous = self.vel_command_b[env_ids]
    super()._resample_command(env_ids)
    request = self.vel_command_b[env_ids]
    draw = torch.rand(len(env_ids), device=self.device)
    stance = draw < (0.45 if self.cfg.walk == 0 else 0.20)
    varied = draw < (0.45 if self.cfg.walk == 0 else 0.55)
    self.goal[env_ids] = (
      torch.randint(-self.cfg.depth, 3, (len(env_ids),), device=self.device)
      * 0.01
      * varied
    )
    if self.cfg.walk == 1:
      slow = request.clamp(-0.3, 0.3)
      request = torch.where(varied[:, None], slow, request)
    self.request[env_ids] = request * (~stance)[:, None]
    self.vel_command_b[env_ids] = previous
    self.is_standing_env[env_ids] = False

  def compute(self, dt, env_ids=None):
    super().compute(dt, env_ids)
    if env_ids is None:
      force = self._env.scene["feet_ground_contact"].data.force[..., 2].abs()
      self.average_load.lerp_(force / force.sum(1, keepdim=True).clamp_min(1), 0.04)
    ids = slice(None) if env_ids is None else env_ids
    self.offset[ids], self.vel_command_b[ids] = advance(
      self.offset[ids],
      self.vel_command_b[ids],
      self.goal[ids],
      self.request[ids],
      dt,
      self.table,
    )


@dataclass(kw_only=True)
class LevelCfg(MixedVelocityCommandCfg):
  depth: int = 2
  walk: int = 0

  def build(self, env):
    return LevelCommand(self, env)


def twist(env):
  return env.command_manager.get_term("twist")


def still(env):
  return twist(env).command.norm(dim=1) < 0.05


def corners(env):
  cmd = twist(env)
  data = env.scene["robot"].data
  delta = data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2] - 0.3055 - cmd.offset
  error = delta[:, None] - data.projected_gravity_b[:, :2] @ cmd.corners.T
  width = torch.where(still(env), 0.009, 0.025)
  return torch.exp(-(error / width[:, None]).square()).mean(1)


def level(env):
  tilt = env.scene["robot"].data.projected_gravity_b[:, :2].square().sum(1)
  width = torch.where(
    still(env), 0.035, torch.where(twist(env).command.norm(dim=1) < 1, 0.070, 0.105)
  )
  return torch.exp(-tilt / width.square())


def pose(env):
  cmd = twist(env)
  hip, thigh, calf = interpolate(cmd.offset, cmd.table)[:, 4:].unbind(1)
  pos = env.scene["robot"].data.joint_pos.reshape(-1, 4, 3)
  ref = torch.stack((hip, thigh, calf), 1)[:, None, :].expand(-1, 4, -1).clone()
  ref[:, :, 0] *= cmd.sign
  error = ((pos - ref) / cmd.pose_scale).square().mean((1, 2))
  return torch.exp(-error * torch.where(still(env), 1.0, 0.15))


def support(env, mode):
  force = env.scene["feet_ground_contact"].data.force[..., 2].abs()
  if mode == "missing":
    return (force < 5.9).float().mean(1) * still(env)
  share = force / force.sum(1, keepdim=True).clamp_min(1)
  share = torch.where(still(env)[:, None], share, twist(env).average_load)
  a, b, target = {"side": (0, 3, 0.5), "front": (0, 1, 0.54), "diagonal": (0, 2, 0.5)}[
    mode
  ]
  return (share[:, a] + share[:, b] - target).square() * torch.where(
    still(env), 4.0, 0.4
  )


def standing_slip(env, asset_cfg):
  speed = env.scene["robot"].data.site_lin_vel_w[:, asset_cfg.site_ids, :2].norm(dim=-1)
  return speed.mean(1) * still(env)


def configure(cfg, depth, walk, play=False):
  configure_height(cfg, play)
  cfg.commands["twist"] = LevelCfg(
    depth=depth,
    walk=walk,
    entity_name="robot",
    resampling_time_range=(100.0, 100.0) if play else (4.0, 8.0),
    heading_command=False,
    rel_heading_envs=0.0,
    ranges=LevelCfg.Ranges(
      lin_vel_x=(-1.0, 2.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0)
    ),
  )
  cfg.rewards.pop("stand_still")
  cfg.rewards["standing_slip"] = RewardTermCfg(
    func=standing_slip,
    weight=-1.0,
    params={"asset_cfg": cfg.rewards["foot_slip"].params["asset_cfg"]},
  )
  for key, func, weight in [
    ("height_tracking", corners, 3.0),
    ("level", level, 1.5),
    ("pose", pose, 1.0),
  ]:
    cfg.rewards[key] = RewardTermCfg(func=func, weight=weight)
  for mode, weight in [
    ("side", -2.0),
    ("front", -1.0),
    ("diagonal", -1.0),
    ("missing", -2.0),
  ]:
    cfg.rewards["support_" + mode] = RewardTermCfg(
      func=support, weight=weight, params={"mode": mode}
    )
  return cfg
