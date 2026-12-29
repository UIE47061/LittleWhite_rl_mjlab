"""RoboGauge's velocity command sampler and its tracking-sigma curriculum.

Two mechanisms the stock sampler has no notion of, both from
*Toward Reliable Sim-to-Real Predictability for MoE-based Robust Quadrupedal
Locomotion* (arXiv 2602.00678):

* a fixed share of samples drawn at the range boundary, so the policy keeps
  seeing the extremes the curriculum has unlocked rather than only the middle of
  a widening uniform distribution, and
* Equation 17, which guarantees a minimum commanded path per episode so a
  terrain curriculum gated on progress cannot be satisfied by standing still.

Both read ``cfg.ranges`` at resample time, so they track whatever stage the
command curriculum has reached without any coupling between the two.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch

from mjlab.tasks.velocity.mdp.velocity_command import (
  UniformVelocityCommand,
  UniformVelocityCommandCfg,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

COMMANDED_DISTANCE_METRIC = "commanded_distance"


class RoboGaugeVelocityCommand(UniformVelocityCommand):
  """Uniform velocity sampling with boundary samples and a path-length floor."""

  def __init__(self, cfg: RoboGaugeVelocityCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    if not 0.0 <= cfg.rel_max_speed_envs <= 1.0:
      raise ValueError("rel_max_speed_envs must be in [0, 1]")
    if cfg.min_episode_command_distance < 0.0:
      raise ValueError("min_episode_command_distance must be nonnegative")
    if cfg.min_speed_floor <= 0.0:
      raise ValueError("min_speed_floor must be positive")
    if not 0.0 <= cfg.straight_prob <= 1.0:
      raise ValueError("straight_prob must be in [0, 1]")
    self._straight_type_ids = torch.empty(0, dtype=torch.long, device=self.device)
    if cfg.straight_terrain_names and cfg.straight_prob > 0.0:
      terrain = env.scene.terrain
      if terrain is None or terrain.cfg.terrain_generator is None:
        raise ValueError("straight_terrain_names requires a generated terrain")
      names = list(terrain.cfg.terrain_generator.sub_terrains)
      unknown = sorted(set(cfg.straight_terrain_names) - set(names))
      if unknown:
        raise ValueError(f"Unknown straight_terrain_names {unknown}; have {names}")
      self._straight_type_ids = torch.tensor(
        [names.index(n) for n in cfg.straight_terrain_names], device=self.device
      )
    # The guarantee is only unconditional if the fastest command can cover the
    # distance within one episode. Failing here beats silently commanding a
    # speed the range cannot express.
    reachable = max(abs(v) for v in cfg.ranges.lin_vel_x) * env.max_episode_length_s
    if cfg.min_episode_command_distance > reachable:
      raise ValueError(
        f"min_episode_command_distance {cfg.min_episode_command_distance} m "
        f"exceeds the {reachable} m reachable at the configured maximum speed"
      )
    # Doubles as the accumulator: CommandTerm.reset zeroes every metric before
    # resampling, which is exactly the per-episode reset this needs.
    self.metrics[COMMANDED_DISTANCE_METRIC] = torch.zeros(
      self.num_envs, device=self.device
    )

  @property
  def robogauge_cfg(self) -> RoboGaugeVelocityCommandCfg:
    return cast(RoboGaugeVelocityCommandCfg, self.cfg)

  @property
  def commanded_distance(self) -> torch.Tensor:
    return self.metrics[COMMANDED_DISTANCE_METRIC]

  def _update_command(self) -> None:
    super()._update_command()
    # In place: the metric tensor is the accumulator, and CommandTerm.reset
    # holds a reference to it.
    self.commanded_distance.add_(
      torch.norm(self.vel_command_b[:, :2], dim=-1) * self._env.step_dt
    )

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)
    self._draw_boundary_commands(env_ids)
    self._draw_straight_commands(env_ids)
    self._enforce_commanded_distance(env_ids)

  def _draw_straight_commands(self, env_ids: torch.Tensor) -> None:
    """Turn a share of samples on ``straight_terrain_names`` into a straight walk.

    Forward x in ``straight_x_range``, no lateral, yaw within
    ``straight_max_abs_yaw``: the command RoboGauge scores. A random command
    rarely asks the robot to hold one heading for long, and a small steady
    yaw-rate bias costs little in the tracking kernel, so on slopes it drifted off
    line instead of climbing (wtw_v4: 4-5 m sideways at slope level 7).
    """
    cfg = self.robogauge_cfg
    if self._straight_type_ids.numel() == 0:
      return
    terrain = self._env.scene.terrain
    assert terrain is not None
    on_column = torch.isin(terrain.terrain_types[env_ids], self._straight_type_ids)
    chosen = on_column & (
      torch.rand(len(env_ids), device=self.device) < cfg.straight_prob
    )
    ids = env_ids[chosen & ~self.is_standing_env[env_ids]]
    if len(ids) == 0:
      return
    lo, hi = cfg.straight_x_range
    self.vel_command_b[ids, 0] = torch.empty(len(ids), device=self.device).uniform_(
      lo, hi
    )
    self.vel_command_b[ids, 1] = 0.0
    self.vel_command_b[ids, 2] = self.vel_command_b[ids, 2].clamp(
      -cfg.straight_max_abs_yaw, cfg.straight_max_abs_yaw
    )
    self.vel_command_w[ids] = self.vel_command_b[ids]

  def _draw_boundary_commands(self, env_ids: torch.Tensor) -> None:
    """Saturate a share of envs to the signed endpoint of each linear axis.

    Per-axis saturation keeps the sampled sign, so an env that drew a backward
    command is pushed to the backward extreme rather than flipped forward.
    """
    cfg = self.robogauge_cfg
    if cfg.rel_max_speed_envs <= 0.0:
      return
    selected = torch.rand(len(env_ids), device=self.device) < cfg.rel_max_speed_envs
    ids = env_ids[selected]
    if len(ids) == 0:
      return
    for axis, bounds in enumerate((cfg.ranges.lin_vel_x, cfg.ranges.lin_vel_y)):
      low, high = bounds
      sampled = self.vel_command_b[ids, axis]
      self.vel_command_b[ids, axis] = torch.where(
        sampled >= 0.0,
        torch.full_like(sampled, high),
        torch.full_like(sampled, low),
      )

  def _enforce_commanded_distance(self, env_ids: torch.Tensor) -> None:
    """Scale the linear command so the episode still reaches the path floor.

    Standing environments are exempt: a standing share and a distance floor are
    contradictory demands on the same environment.
    """
    cfg = self.robogauge_cfg
    if cfg.min_episode_command_distance <= 0.0:
      return
    moving = ~self.is_standing_env[env_ids]
    ids = env_ids[moving]
    if len(ids) == 0:
      return

    # ManagerBasedRlEnv resets the command manager *before* zeroing
    # episode_length_buf, so on an episode's first sample that buffer still
    # holds the previous episode's length. command_counter is zeroed first and
    # incremented after, so a zero counter identifies the first sample exactly.
    first_sample = self.command_counter[ids] == 0
    elapsed = torch.where(
      first_sample,
      torch.zeros_like(self._env.episode_length_buf[ids]),
      self._env.episode_length_buf[ids],
    )
    remaining_steps = (self._env.max_episode_length - elapsed).clamp(min=1)
    remaining_s = remaining_steps.to(self.vel_command_b.dtype) * self._env.step_dt

    deficit = (cfg.min_episode_command_distance - self.commanded_distance[ids]).clamp(
      min=0.0
    )
    required = deficit / remaining_s
    speed = torch.norm(self.vel_command_b[ids, :2], dim=-1)
    boost = (required / speed.clamp(min=cfg.min_speed_floor)).clamp(min=1.0)
    self.vel_command_b[ids, 0] = (self.vel_command_b[ids, 0] * boost).clamp(
      *cfg.ranges.lin_vel_x
    )
    self.vel_command_b[ids, 1] = (self.vel_command_b[ids, 1] * boost).clamp(
      *cfg.ranges.lin_vel_y
    )

    # Clamping back into range can leave a diagonal command short of what the
    # deficit needs. The x axis is the widest, so spend the whole budget there.
    still_short = torch.norm(self.vel_command_b[ids, :2], dim=-1) < required
    short_ids = ids[still_short]
    if len(short_ids) == 0:
      return
    low, high = cfg.ranges.lin_vel_x
    sampled_x = self.vel_command_b[short_ids, 0]
    self.vel_command_b[short_ids, 0] = torch.where(
      sampled_x >= 0.0,
      torch.full_like(sampled_x, high),
      torch.full_like(sampled_x, low),
    )
    self.vel_command_b[short_ids, 1] = 0.0


@dataclass(kw_only=True)
class RoboGaugeVelocityCommandCfg(UniformVelocityCommandCfg):
  """Configuration for :class:`RoboGaugeVelocityCommand`."""

  rel_max_speed_envs: float = 0.20
  """Share of resampled environments saturated to the range boundary."""
  min_episode_command_distance: float = 4.0
  """Commanded path length guaranteed per episode, in meters (Equation 17)."""
  min_speed_floor: float = 0.1
  """Speed floor used when scaling a near-zero command up to the required speed."""
  straight_terrain_names: tuple[str, ...] = ()
  """Columns where ``straight_prob`` of samples become a straight forward walk."""
  straight_prob: float = 0.0
  straight_x_range: tuple[float, float] = (0.3, 0.8)
  straight_max_abs_yaw: float = 0.1

  def build(self, env: ManagerBasedRlEnv) -> RoboGaugeVelocityCommand:
    return RoboGaugeVelocityCommand(self, env)
