from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict, cast

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .velocity_command import UniformVelocityCommandCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.terrains.terrain_entity import TerrainEntity
  from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

_DEFAULT_SCENE_CFG = SceneEntityCfg("robot")


class _TrackingWindowState(TypedDict):
  min_completed_episodes: int
  reward_sum: float
  maximum_sum: float
  count: int
  last_score: float
  last_count: int


def _env_id_tensor(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor | slice
) -> torch.Tensor:
  if isinstance(env_ids, slice):
    return torch.arange(env.num_envs, device=env.device)[env_ids]
  return env_ids


class _CompletedEpisodeTrackingWindow:
  """Aggregate tracking over complete episodes across asynchronous resets."""

  def __init__(self, min_completed_episodes: int):
    if min_completed_episodes <= 0:
      raise ValueError("min_completed_episodes must be positive")
    self.min_completed_episodes = min_completed_episodes
    self.reward_sum = 0.0
    self.maximum_sum = 0.0
    self.count = 0
    self.last_score = 0.0
    self.last_count = 0

  def add(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | slice,
    reward_name: str,
  ) -> tuple[float, bool]:
    ids = _env_id_tensor(env, env_ids)
    completed = env.episode_length_buf[ids] > 0
    ids = ids[completed]
    if ids.numel() > 0:
      term_cfg = env.reward_manager.get_term_cfg(reward_name)
      elapsed = env.episode_length_buf[ids].float() * env.step_dt
      self.reward_sum += env.reward_manager._episode_sums[reward_name][ids].sum().item()
      self.maximum_sum += (elapsed * abs(term_cfg.weight)).sum().item()
      self.count += ids.numel()

    if self.count < self.min_completed_episodes:
      score = self.reward_sum / max(self.maximum_sum, 1.0e-12)
      return score, False

    self.last_score = self.reward_sum / max(self.maximum_sum, 1.0e-12)
    self.last_count = self.count
    self.reward_sum = 0.0
    self.maximum_sum = 0.0
    self.count = 0
    return self.last_score, True

  def state_dict(self) -> _TrackingWindowState:
    return {
      "min_completed_episodes": self.min_completed_episodes,
      "reward_sum": self.reward_sum,
      "maximum_sum": self.maximum_sum,
      "count": self.count,
      "last_score": self.last_score,
      "last_count": self.last_count,
    }

  def load_state_dict(self, state: _TrackingWindowState) -> None:
    self.min_completed_episodes = int(state["min_completed_episodes"])
    self.reward_sum = float(state["reward_sum"])
    self.maximum_sum = float(state["maximum_sum"])
    self.count = int(state["count"])
    self.last_score = float(state["last_score"])
    self.last_count = int(state["last_count"])


class command_levels_lin_vel:
  """Performance-gated expansion of the linear command range.

  The first call starts x/y at ``initial_ratio`` of their configured ranges. Once
  per episode-length window, tracking above ``tracking_ratio`` expands both ends by
  ``increment`` until the original range is restored.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    del cfg
    self._initialized = False
    self._last_window = 0
    self._final_x = (0.0, 0.0)
    self._final_y = (0.0, 0.0)
    self._window: _CompletedEpisodeTrackingWindow | None = None
    self._successful_windows = 0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | slice,
    command_name: str,
    reward_name: str,
    initial_ratio: float = 0.5,
    tracking_ratio: float = 0.8,
    increment: float = 0.1,
    min_completed_episodes: int = 256,
    consecutive_windows: int = 2,
  ) -> dict[str, torch.Tensor]:
    if not 0.0 < initial_ratio <= 1.0:
      raise ValueError("initial_ratio must be in (0, 1]")
    if not 0.0 <= tracking_ratio <= 1.0:
      raise ValueError("tracking_ratio must be in [0, 1]")
    if increment <= 0.0:
      raise ValueError("increment must be positive")
    if consecutive_windows <= 0:
      raise ValueError("consecutive_windows must be positive")
    command_term = env.command_manager.get_term(command_name)
    assert command_term is not None
    command_cfg = cast(UniformVelocityCommandCfg, command_term.cfg)

    if not self._initialized:
      self._final_x = command_cfg.ranges.lin_vel_x
      self._final_y = command_cfg.ranges.lin_vel_y
      command_cfg.ranges.lin_vel_x = (
        self._final_x[0] * initial_ratio,
        self._final_x[1] * initial_ratio,
      )
      command_cfg.ranges.lin_vel_y = (
        self._final_y[0] * initial_ratio,
        self._final_y[1] * initial_ratio,
      )
      self._initialized = True
      self._window = _CompletedEpisodeTrackingWindow(min_completed_episodes)

    assert self._window is not None
    score, window_complete = self._window.add(env, env_ids, reward_name)
    if window_complete:
      if score >= tracking_ratio:
        self._successful_windows += 1
      else:
        self._successful_windows = 0
      if self._successful_windows >= consecutive_windows:
        self._successful_windows = 0
        x_lo, x_hi = command_cfg.ranges.lin_vel_x
        y_lo, y_hi = command_cfg.ranges.lin_vel_y
        command_cfg.ranges.lin_vel_x = (
          max(self._final_x[0], x_lo - increment),
          min(self._final_x[1], x_hi + increment),
        )
        command_cfg.ranges.lin_vel_y = (
          max(self._final_y[0], y_lo - increment),
          min(self._final_y[1], y_hi + increment),
        )

    return {
      "lin_vel_x_min": torch.tensor(command_cfg.ranges.lin_vel_x[0]),
      "lin_vel_x_max": torch.tensor(command_cfg.ranges.lin_vel_x[1]),
      "lin_vel_y_min": torch.tensor(command_cfg.ranges.lin_vel_y[0]),
      "lin_vel_y_max": torch.tensor(command_cfg.ranges.lin_vel_y[1]),
      "tracking_score": torch.tensor(score),
      "completed_episodes": torch.tensor(self._window.last_count),
      "successful_windows": torch.tensor(self._successful_windows),
    }


class VelocityStage(TypedDict):
  step: int
  lin_vel_x: tuple[float, float] | None
  lin_vel_y: tuple[float, float] | None
  ang_vel_z: tuple[float, float] | None


class PushStage(TypedDict):
  step: int
  interval_range_s: tuple[float, float]
  velocity_range: dict[str, tuple[float, float]]


def push_event_curriculum(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | slice,
  event_name: str,
  stages: list[PushStage],
) -> dict[str, torch.Tensor]:
  """Increase push frequency and strength only after locomotion is learned."""
  del env_ids  # Global event configuration, not per-environment state.
  event_cfg = env.event_manager.get_term_cfg(event_name)
  for stage in stages:
    if env.common_step_counter >= stage["step"]:
      event_cfg.interval_range_s = stage["interval_range_s"]
      event_cfg.params["velocity_range"] = stage["velocity_range"]

  assert event_cfg.interval_range_s is not None
  velocity_range = cast(
    dict[str, tuple[float, float]], event_cfg.params["velocity_range"]
  )
  max_velocity = max(
    abs(bound) for bounds in velocity_range.values() for bound in bounds
  )
  return {
    "interval_min": torch.tensor(event_cfg.interval_range_s[0]),
    "max_velocity": torch.tensor(max_velocity),
  }


def terrain_levels_vel(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_SCENE_CFG,
  hold_on_reverse_command: bool = False,
) -> dict[str, torch.Tensor]:
  """Promote on crossing half a sub-terrain, demote on covering less than half
  the commanded distance.

  ``hold_on_reverse_command`` freezes the level of envs whose commanded
  ``lin_vel_x`` is negative. On a directional terrain -- a stair column, where
  the spawn origin sits at the bottom of the pit and every heading climbs --
  reversing up the steps is a different skill from climbing them forwards, and
  it is measured against the same fixed distance. Grading the column on those
  episodes drags the level down to what the harder direction can reach.
  """
  asset: Entity = env.scene[asset_cfg.name]

  terrain = env.scene.terrain
  assert terrain is not None
  terrain_generator = terrain.cfg.terrain_generator
  assert terrain_generator is not None

  command = env.command_manager.get_command(command_name)
  assert command is not None

  # Compute the distance the robot walked.
  distance = torch.norm(
    asset.data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2],
    dim=1,
  )

  # Robots that walked far enough progress to harder terrains.
  move_up = distance > terrain_generator.size[0] / 2

  # Robots that walked less than half of their required distance go to
  # simpler terrains.
  move_down = (
    distance < torch.norm(command[env_ids, :2], dim=1) * env.max_episode_length_s * 0.5
  )
  move_down *= ~move_up

  # Neither direction, so a reverse episode does not move the level at all.
  if hold_on_reverse_command:
    forward = command[env_ids, 0] >= 0.0
    move_up &= forward
    move_down &= forward

  # On the initial reset (before any env step) the robot is still at its spawn
  # pose rather than a walked-to position, so ``distance`` is meaningless and
  # would spuriously promote every env from level 0 to 1, ignoring
  # ``max_init_terrain_level``. Freeze levels on that first reset.
  if env.common_step_counter == 0:
    move_up = torch.zeros_like(move_up)
    move_down = torch.zeros_like(move_down)

  # Update terrain levels.
  terrain.update_env_origins(env_ids, move_up, move_down)

  return _terrain_level_stats(terrain, terrain_generator)


def terrain_levels_command_progress(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  move_up_ratio: float = 0.8,
  move_down_ratio: float = 0.55,
  min_command_distance: float = 1.0,
  require_time_out: bool = True,
  exclude_promote_terms: tuple[str, ...] = ("sim_blowup", "nan_state"),
  demote_on_fall_before_s: float | None = None,
) -> dict[str, torch.Tensor]:
  """Terrain-level curriculum scored by tracked fraction of the commanded path.

  Use this instead of :func:`terrain_levels_command_ratio` whenever the command
  space is omnidirectional. That term scores::

      ratio = ||net displacement from env origin|| / (|cmd_xy| * elapsed)

  which silently breaks once the command is not forward-only. A signed
  ``lin_vel_x`` resampled mid-episode sends a correctly-tracking robot back
  toward its origin, and a yaw command curls the path into an arc that does the
  same. Monte-Carlo over the deployable command ranges (``lin_vel_x`` +-0.8,
  ``lin_vel_y`` +-0.5, ``ang_vel_z`` +-0.8, resampled every 10 s in a 20 s
  episode) gives a *perfect* tracker a mean ratio of 0.391 -- under the 0.55
  demote threshold, promoting only 7.6% of the time. Worse, the metric improves
  as yaw compliance drops, because ignoring the yaw command makes the path
  straighter: it pays the policy to disobey.

  This term ratios the two integrals the command actually asked for::

      ratio = integral(dot(v_xy_yawframe, cmd_dir) dt) / integral(|cmd_xy| dt)

  For a perfect tracker ``dot(v, cmd_dir) == |cmd|`` at every step, so the ratio
  is exactly 1.0 by construction -- independent of resampling, sign reversal and
  yaw-induced curvature. ``move_up_ratio``/``move_down_ratio`` therefore read
  directly as "tracked this fraction of the commanded distance".

  Both integrals are accumulated by the
  :class:`~mjlab.envs.mdp.metrics.command_aligned_progress_integral` metrics term,
  which must be registered in ``cfg.metrics``; this term raises if it is missing
  rather than silently scoring zero. ``min_command_distance`` replaces the other
  term's ``min_command_speed``: an env whose commanded path was shorter than this
  neither promotes nor demotes, which also covers standing and near-standing
  envs without needing a separate speed gate. ``promote_distance_cap`` has no
  analogue here -- the ratio is already normalized, so there is no unbounded
  distance to clamp.
  """
  if not 0.0 < move_down_ratio <= move_up_ratio:
    raise ValueError("require 0 < move_down_ratio <= move_up_ratio")
  if min_command_distance <= 0.0:
    raise ValueError("min_command_distance must be positive")

  terrain = env.scene.terrain
  assert terrain is not None
  terrain_generator = terrain.cfg.terrain_generator
  assert terrain_generator is not None

  progress_sum = getattr(env, "_command_progress_sum", None)
  target_sum = getattr(env, "_command_target_sum", None)
  if progress_sum is None or target_sum is None:
    raise RuntimeError(
      "terrain_levels_command_progress requires the "
      "'command_aligned_progress_integral' metrics term to be registered; "
      "without it the command-path integrals are never accumulated."
    )

  progress = progress_sum[env_ids]
  target = target_sum[env_ids]
  eligible = target > min_command_distance
  ratio = progress / target.clamp(min=1.0e-3)

  move_up = (ratio > move_up_ratio) & eligible
  if require_time_out:
    move_up &= env.termination_manager.time_outs[env_ids]
  for term_name in exclude_promote_terms:
    if term_name in env.termination_manager.active_terms:
      move_up &= ~env.termination_manager.get_term(term_name)[env_ids]

  move_down = (ratio < move_down_ratio) & eligible
  if demote_on_fall_before_s is not None:
    elapsed = env.episode_length_buf[env_ids].float() * env.step_dt
    fell = ~env.termination_manager.time_outs[env_ids]
    move_down |= fell & (elapsed < demote_on_fall_before_s) & eligible
  move_down &= ~move_up

  # Same initial-reset guard as the sibling terms: before any env step the
  # integrals are still zero, so every env would read as a total tracking
  # failure and demote regardless of ``max_init_terrain_level``.
  if env.common_step_counter == 0:
    move_up = torch.zeros_like(move_up)
    move_down = torch.zeros_like(move_down)

  terrain.update_env_origins(env_ids, move_up, move_down)

  result = _terrain_level_stats(terrain, terrain_generator)
  # Logged under the same keys as ``terrain_levels_command_ratio`` so runs using
  # either term stay directly comparable.
  result["move_up_frac"] = move_up.float().mean()
  result["move_down_frac"] = move_down.float().mean()
  result["distance"] = progress.mean()
  if eligible.any():
    result["achieved_ratio"] = ratio[eligible].mean()
  result.update(
    _column_ratio_ema(env, terrain, terrain_generator, env_ids, ratio, eligible)
  )

  return result


def _column_ratio_ema(
  env: ManagerBasedRlEnv,
  terrain: TerrainEntity,
  terrain_generator: TerrainGeneratorCfg,
  env_ids: torch.Tensor,
  ratio: torch.Tensor,
  eligible: torch.Tensor,
  decay: float = 0.99,
) -> dict[str, torch.Tensor]:
  """Per-sub-terrain tracked-path ratio, exponentially smoothed.

  The overall ``achieved_ratio`` cannot say *where* tracking is failing, and the per-column
  terrain level cannot either -- on a wrapping curriculum every column sits at the same
  wrap equilibrium whether it is flat ground or a 0.15 m riser. So a run has no scalar that
  distinguishes "the stair column is failing" from "everything is fine", which is exactly
  the ambiguity that made several readings of this task guesswork.

  Smoothed because the raw per-iteration figure is unusable: only ~25-70 envs reset per
  iteration, split across five columns, so an instantaneous per-column mean is 5-20 samples.
  The EMA state lives on ``env``, the same place ``command_aligned_progress_integral`` keeps
  its integrals.
  """
  names = list(terrain_generator.sub_terrains.keys())
  terrain_origins = terrain.terrain_origins
  assert terrain_origins is not None
  if terrain_origins.shape[1] != len(names):
    return {}
  # Type-checked rather than ``or {}``: the attribute is created lazily on an env we do not
  # own, so anything could be there on the first call.
  state = getattr(env, "_terrain_column_ratio_ema", None)
  if not isinstance(state, dict):
    state = {}
  types = terrain.terrain_types[env_ids]
  out: dict[str, torch.Tensor] = {}
  for i, name in enumerate(names):
    mask = eligible & (types == i)
    if mask.any():
      sample = float(ratio[mask].mean())
      previous = state.get(name)
      state[name] = (
        sample if previous is None else decay * previous + (1.0 - decay) * sample
      )
    if name in state:
      out[f"{name}_ratio"] = torch.tensor(state[name], device=ratio.device)
  env._terrain_column_ratio_ema = state  # type: ignore[attr-defined]
  return out


def _terrain_level_stats(
  terrain: TerrainEntity, terrain_generator: TerrainGeneratorCfg
) -> dict[str, torch.Tensor]:
  """Mean/max terrain level overall and per sub-terrain type."""
  levels = terrain.terrain_levels.float()
  # In curriculum mode num_cols == num_terrains (one column per type),
  # so the column index directly maps to the sub-terrain name.
  sub_terrain_names = list(terrain_generator.sub_terrains.keys())
  terrain_origins = terrain.terrain_origins
  assert terrain_origins is not None
  num_rows, num_cols = terrain_origins.shape[:2]
  # The row count *is* ``TerrainEntity.max_terrain_level`` (terrain_entity.py sets it from
  # this same array's shape). Taken from here rather than the attribute so the function
  # depends on nothing it was not already given.
  top = num_rows - 1
  result: dict[str, torch.Tensor] = {
    "mean": torch.mean(levels),
    "max": torch.max(levels),
    # ``mean`` and ``max`` cannot tell a population spread across the rows from one stuck
    # partway up, and on a wrapping curriculum they are both nearly constant. When an env
    # promotes off the top, ``TerrainEntity.update_env_origins`` reassigns it to a uniformly
    # random level, so the steady state is ``pi_j ~ (j+1)`` with mean ``2*(rows-1)/3``
    # *independent of the promotion rate* -- for 7 rows that is 4.0 whether the policy
    # promotes on every episode or one in five. ``max`` is likewise saturated: with 25% of
    # envs at the top row, the chance none is there is about 1e-128 at 1024 envs.
    #
    # These two separate the cases. Under the wrap: std = sqrt(3) = 1.73, frac_at_max =
    # 0.25. For a population genuinely stuck at one level: both near zero.
    "std": (
      torch.std(levels) if levels.numel() > 1 else torch.zeros((), device=levels.device)
    ),
    "frac_at_max": (terrain.terrain_levels == top).float().mean(),
  }

  if num_cols == len(sub_terrain_names):
    types = terrain.terrain_types
    for i, name in enumerate(sub_terrain_names):
      mask = types == i
      if mask.any():
        result[name] = torch.mean(levels[mask])

  return result


def commands_vel(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  velocity_stages: list[VelocityStage],
) -> dict[str, torch.Tensor]:
  del env_ids  # Unused.
  command_term = env.command_manager.get_term(command_name)
  assert command_term is not None
  cfg = cast(UniformVelocityCommandCfg, command_term.cfg)
  for stage in velocity_stages:
    if env.common_step_counter >= stage["step"]:
      if "lin_vel_x" in stage and stage["lin_vel_x"] is not None:
        cfg.ranges.lin_vel_x = stage["lin_vel_x"]
      if "lin_vel_y" in stage and stage["lin_vel_y"] is not None:
        cfg.ranges.lin_vel_y = stage["lin_vel_y"]
      if "ang_vel_z" in stage and stage["ang_vel_z"] is not None:
        cfg.ranges.ang_vel_z = stage["ang_vel_z"]
  return {
    "lin_vel_x_min": torch.tensor(cfg.ranges.lin_vel_x[0]),
    "lin_vel_x_max": torch.tensor(cfg.ranges.lin_vel_x[1]),
    "lin_vel_y_min": torch.tensor(cfg.ranges.lin_vel_y[0]),
    "lin_vel_y_max": torch.tensor(cfg.ranges.lin_vel_y[1]),
    "ang_vel_z_min": torch.tensor(cfg.ranges.ang_vel_z[0]),
    "ang_vel_z_max": torch.tensor(cfg.ranges.ang_vel_z[1]),
  }
