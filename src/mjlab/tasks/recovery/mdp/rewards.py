"""Rewards for getting up.

``up`` is the cosine of the tilt: 1 upright, 0 on the side, -1 on the back. The two contact
sensors keep the force of every physics step, so a short impact is not missed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.reward_manager import RewardTermCfg

  from .events import reset_to_fallen_pose

RESET_TERM = "reset_to_fallen_pose"
TOUCH = 1.0  # N, counts as touching the ground
BODY_LOADED = 10.0  # N, the ground carries part of the body


@dataclass
class _State:
  up: torch.Tensor
  height: torch.Tensor
  spin: torch.Tensor
  speed: torch.Tensor
  foot_forces: torch.Tensor
  body_force: torch.Tensor


def _state(env: ManagerBasedRlEnv) -> _State:
  data = env.scene["robot"].data
  feet = env.scene["feet_ground_contact"].data.force_history
  body = env.scene["nonfoot_ground_touch"].data.force_history
  return _State(
    up=_up(env),
    height=data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2],
    spin=data.root_link_ang_vel_b.norm(dim=1),
    speed=data.root_link_lin_vel_b.norm(dim=1),
    foot_forces=feet.norm(dim=-1).amax(-1),
    body_force=body.norm(dim=-1).amax((1, 2)),
  )


def _up(env: ManagerBasedRlEnv) -> torch.Tensor:
  return -env.scene["robot"].data.projected_gravity_b[:, 2].clamp(-1.0, 1.0)


def _start(env: ManagerBasedRlEnv) -> reset_to_fallen_pose:
  return env.event_manager.get_term_cfg(RESET_TERM).func


def righting(env: ManagerBasedRlEnv) -> torch.Tensor:
  """0 on the back, 2 upright."""
  return 1.0 + _up(env)


def supported_stand(
  env: ManagerBasedRlEnv,
  stand_height: float,
  foot_load: float,
  lift_range: tuple[float, float],
) -> torch.Tensor:
  """Lift the body with the feet, then stand still in the home pose.

  The lift pays from the first centimetre, but only counts as supported while the ground
  carries nothing except the feet.
  """
  s = _state(env)
  data = env.scene["robot"].data
  error = data.joint_pos - data.default_joint_pos
  low, span = lift_range
  lift = ((s.height - low) / span).clamp(0.0, 1.0)
  off_ground = (s.body_force < BODY_LOADED).float()
  feet = (s.foot_forces > foot_load).float().mean(1)
  at_height = torch.exp(-((s.height - stand_height) / 0.055).square())
  still = torch.exp(-0.45 * s.spin.square() - 4.0 * s.speed.square())
  pose = torch.exp(-4.0 * error.square().mean(1))
  joints = torch.exp(-2.0 * error.square()).mean(1)
  value = (
    3.0 * lift
    + 2.0 * joints
    + 2.0 * off_ground * lift * feet
    + at_height * (2.0 + 4.0 * still * off_ground + pose)
    - 1.3 * (1.0 - off_ground) * (1.0 - lift)
  )
  upright = ((s.up - 0.60) / 0.36).clamp(0.0, 1.0)
  return upright * value


class righting_in_flight:
  """Turn upright before the first touchdown, for episodes that start in the air."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    del cfg
    self._landed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self._landed[slice(None) if env_ids is None else env_ids] = False

  def __call__(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    s, start = _state(env), _start(env)
    touching = (s.foot_forces.amax(1) > TOUCH) | (s.body_force > TOUCH)
    flying = start.in_flight & ~self._landed
    self._landed |= touching
    level = torch.exp(-((1.0 - s.up) / 0.16).square())
    return flying * (3.0 * (s.up - start.start_cos) + level * (1.0 + 3.0 * touching))


class roll_progress:
  """Roll off the back. Every new best angle and the way past 90 degrees pay once.

  Without it a robot on its back stays there: rolling first costs reward and only pays
  after it has come over the side.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    del cfg
    self._env = env
    self._best = torch.ones(env.num_envs, device=env.device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self._best[ids] = _start(self._env).start_cos[ids]

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    start_below: float,
    stop_at: float,
    gain: float,
    crossing: float,
    rocking: float,
  ) -> torch.Tensor:
    """``start_below`` and ``stop_at`` are cosines of the tilt."""
    up, best = _up(env), self._best
    better = (up.clamp_max(stop_at) - best.clamp_max(stop_at)).clamp_min(0.0)
    crossed = (best < 0.0) & (up >= 0.0)
    torch.maximum(up, best, out=best)
    value = gain * better + crossing * crossed + 1.5 * (up + 1.0).clamp(0.0, 1.4)
    fallen = _start(env).start_cos < start_below
    roll_speed = env.scene["robot"].data.root_link_ang_vel_b[:, 0].abs()
    rock = roll_speed.clamp_max(6.0) / 6.0 * (up < -0.3)
    return fallen * value + rocking * rock


def impact_cost(
  env: ManagerBasedRlEnv,
  body_force: tuple[float, float],
  foot_force: tuple[float, float],
  max_force: float,
  joint_speed_weight: float,
  lying_factor: float = 1.0,
) -> torch.Tensor:
  """Hard hits, fast joints and fast spinning.

  Forces are (free up to, scale) in N, and count up to ``max_force`` above the free part.
  ``lying_factor`` makes it cheaper while the robot still has to turn over.
  """
  s = _state(env)

  def hit(force: torch.Tensor, limits: tuple[float, float]) -> torch.Tensor:
    free, scale = limits
    return ((force - free).clamp(0.0, max_force) / scale).square()

  joint_speed = env.scene["robot"].data.joint_vel.abs()
  fast = ((joint_speed - 16.0).clamp_min(0.0) / 10.0).square().sum(1)
  cost = (
    hit(s.body_force, body_force)
    + hit(s.foot_forces.amax(1), foot_force)
    + joint_speed_weight * fast
    + 0.05 * (s.spin - 7.0).clamp_min(0.0).square()
  )
  return cost * torch.where(s.up < 0.2, lying_factor, 1.0)


def standing(
  env: ManagerBasedRlEnv, stand_height: float, foot_load: float
) -> torch.Tensor:
  """1 while the robot stands still on at least three feet and nothing else."""
  s = _state(env)
  return (
    (s.up > 0.9659258)  # 15 degrees
    & ((s.height - stand_height).abs() < 0.04)
    & (s.spin < 1.0)
    & (s.speed < 0.35)
    & ((s.foot_forces > foot_load).sum(1) >= 3)
    & (s.body_force < BODY_LOADED)
  ).float()
