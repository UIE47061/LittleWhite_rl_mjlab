"""The RoboGauge terrain set, one column per terrain and one row per difficulty.

Geometry follows *Toward Reliable Sim-to-Real Predictability for MoE-based Robust
Quadrupedal Locomotion* (arXiv 2602.00678): seven terrains, ten difficulty levels each
(flat excepted), a 31 cm stair tread and obstacles 1-2 m wide.

Three limits are below the paper's, which reports slopes to 29.6 degrees, 25.7 cm risers
and 27.5 cm obstacles on a Go2. Here they stop at 15 degrees and 15 cm: a ceiling the
robot cannot reach would not make the policy better, only push every terrain to the same
low level.
"""

from __future__ import annotations

import math

from mjlab.terrains.config import (
  discrete_obstacles,
  flat,
  hf_pyramid_slope_inv,
  pyramid_stairs,
  pyramid_stairs_inv,
  wave_terrain,
)
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeneratorCfg

ROBOGAUGE_TERRAIN_NAMES: tuple[str, ...] = (
  "flat",
  "wave",
  "slope",
  "rough_slope",
  "stairs_up",
  "stairs_down",
  "obstacles",
)
"""The paper's N = 7 terrains, in report order."""

ROBOGAUGE_NUM_LEVELS = 10
"""Discrete difficulty levels per terrain. Levels are 1-indexed, as in the paper."""

ROBOGAUGE_PATCH_SIZE = (12.0, 12.0)
"""Per-patch size in meters.

Load-bearing, not a default worth tuning casually. The spawn sits at the patch
center, so a 6 m half-extent keeps the 4 m traverse that gates a difficulty
level inside the assigned column *in every direction*. At mjlab's usual 8 m a
diagonal 4 m run leaves the column and would be scored against the wrong
difficulty.
"""

ROBOGAUGE_DIFFICULTY_RANGE = (0.1, 1.0)
"""Generator difficulty at level 1 and level 10."""

ROBOGAUGE_SLOPE_DEGREES = (5.7, 15.0)
"""Level 1 and level 10 inclination. The paper's ceiling is 29.6 deg on a Go2."""

ROBOGAUGE_STAIR_HEIGHTS = (0.05, 0.15)
"""Level 1 and level 10 riser. The paper's ceiling is 25.7 cm on a Go2."""
ROBOGAUGE_STAIR_TREAD = 0.31
ROBOGAUGE_OBSTACLE_HEIGHTS = (0.05, 0.15)
"""Level 1 and level 10 obstacle height. The paper's ceiling is 27.5 cm.

Held at the stair ceiling rather than the paper's value: an obstacle is a
single step up, so a 27.5 cm block is strictly harder than a 15 cm riser, and
leaving it there would pin this column at level one while every other column
spread across the ladder."""
ROBOGAUGE_OBSTACLE_WIDTHS = (1.0, 2.0)
ROBOGAUGE_WAVE_AMPLITUDES = (0.02, 0.15)
ROBOGAUGE_ROUGH_SLOPE_AMPLITUDE = 0.05

_OBSTACLE_HORIZONTAL_SCALE = 0.05
"""Obstacle widths quantize to a 4-cell grid, so this sets how many are reachable.

At mjlab's default 0.1 m the 1-2 m band collapses to {1.0, 1.4, 1.8}; halving it
recovers all six of {1.0, 1.2, ..., 2.0} at the cost of a 240x240 heightfield
for this column alone.
"""

_PLATFORM_WIDTH = 3.0
_BORDER_WIDTH = 0.25

# Flat carries less weight than the graded columns: it has a single difficulty
# level, so extra environments there buy no curriculum signal.
_PROPORTIONS: dict[str, float] = {
  "flat": 0.10,
  "wave": 0.15,
  "slope": 0.15,
  "rough_slope": 0.15,
  "stairs_up": 0.15,
  "stairs_down": 0.15,
  "obstacles": 0.15,
}


def level_range(paper_min: float, paper_max: float) -> tuple[float, float]:
  """Back-solve a sub-terrain range so its endpoints land on the paper's values.

  Sub-terrains interpolate ``lo + d * (hi - lo)``. Level 1 is ``d = 0.1``, not
  ``d = 0``, so passing the paper's own bounds straight through would put level 1
  at 10% of the way up instead of at the published minimum.
  """
  if paper_max <= paper_min:
    raise ValueError("paper_max must exceed paper_min")
  return ((paper_min - 0.1 * paper_max) / 0.9, paper_max)


_SLOPE_RANGE = level_range(
  math.tan(math.radians(ROBOGAUGE_SLOPE_DEGREES[0])),
  math.tan(math.radians(ROBOGAUGE_SLOPE_DEGREES[1])),
)
_STAIR_RANGE = level_range(*ROBOGAUGE_STAIR_HEIGHTS)
_OBSTACLE_RANGE = level_range(*ROBOGAUGE_OBSTACLE_HEIGHTS)
_WAVE_RANGE = level_range(*ROBOGAUGE_WAVE_AMPLITUDES)


def robogauge_sub_terrain(name: str, *, proportion: float = 1.0) -> SubTerrainCfg:
  """Build one RoboGauge sub-terrain config.

  ``inverted=True`` spawns the robot in a pit, so walking outward ascends;
  non-inverted spawns it on the summit, so walking outward descends. That is the
  only difference between the two stair columns.
  """
  if name == "flat":
    return flat(proportion=proportion)
  if name == "wave":
    return wave_terrain(
      proportion=proportion,
      amplitude_range=_WAVE_RANGE,
      num_waves=4,
      border_width=_BORDER_WIDTH,
    )
  if name in ("slope", "rough_slope"):
    roughness = ROBOGAUGE_ROUGH_SLOPE_AMPLITUDE if name == "rough_slope" else 0.0
    return hf_pyramid_slope_inv(
      proportion=proportion,
      slope_range=_SLOPE_RANGE,
      platform_width=_PLATFORM_WIDTH,
      border_width=_BORDER_WIDTH,
      roughness=roughness,
      roughness_step=0.005,
      roughness_downsampled_scale=0.3,
      scale_roughness_with_difficulty=True,
    )
  if name in ("stairs_up", "stairs_down"):
    preset = pyramid_stairs_inv if name == "stairs_up" else pyramid_stairs
    return preset(
      proportion=proportion,
      step_height_range=_STAIR_RANGE,
      step_width=ROBOGAUGE_STAIR_TREAD,
      platform_width=_PLATFORM_WIDTH,
      border_width=0.5,
    )
  if name == "obstacles":
    return discrete_obstacles(
      proportion=proportion,
      obstacle_height_mode="fixed",
      obstacle_height_range=_OBSTACLE_RANGE,
      obstacle_width_range=ROBOGAUGE_OBSTACLE_WIDTHS,
      num_obstacles=24,
      platform_width=2.0,
      border_width=_BORDER_WIDTH,
      horizontal_scale=_OBSTACLE_HORIZONTAL_SCALE,
    )
  raise ValueError(f"Unknown RoboGauge terrain: {name}")


def robogauge_sub_terrains() -> dict[str, SubTerrainCfg]:
  """All seven sub-terrains, weighted for the training curriculum."""
  return {
    name: robogauge_sub_terrain(name, proportion=_PROPORTIONS[name])
    for name in ROBOGAUGE_TERRAIN_NAMES
  }


def robogauge_terrain_generator(
  *,
  num_levels: int = ROBOGAUGE_NUM_LEVELS,
  patch_size: tuple[float, float] = ROBOGAUGE_PATCH_SIZE,
  seed: int | None = None,
) -> TerrainGeneratorCfg:
  """The training grid: one column per terrain, one row per difficulty level.

  ``num_levels`` and ``patch_size`` are parameters only so tests can build a
  small grid on CPU; training uses the defaults.
  """
  if num_levels < 2:
    raise ValueError("RoboGauge needs at least two difficulty levels")
  return TerrainGeneratorCfg(
    seed=seed,
    curriculum=True,
    size=patch_size,
    border_width=20.0,
    border_height=1.0,
    num_rows=num_levels,
    # Ignored under curriculum=True, which uses one column per sub-terrain.
    num_cols=len(ROBOGAUGE_TERRAIN_NAMES),
    color_scheme="height",
    sub_terrains=robogauge_sub_terrains(),
    difficulty_range=ROBOGAUGE_DIFFICULTY_RANGE,
    add_lights=True,
  )


def _row_values(value_range: tuple[float, float], num_levels: int) -> tuple[float, ...]:
  if num_levels < 2:
    raise ValueError("RoboGauge needs at least two difficulty levels")
  lower, upper = ROBOGAUGE_DIFFICULTY_RANGE
  low, high = value_range
  values = []
  for row in range(num_levels):
    difficulty = lower + (upper - lower) * row / (num_levels - 1)
    values.append(low + difficulty * (high - low))
  return tuple(values)


def robogauge_stair_heights(
  num_levels: int = ROBOGAUGE_NUM_LEVELS,
) -> tuple[float, ...]:
  """Riser height of each curriculum row of the stair columns, in metres.

  Computed with the generator's own row-to-difficulty map and the stair preset's
  own difficulty-to-height map, so a reward that needs to know how tall a row's
  risers are cannot drift from the terrain it is scored on.
  """
  return _row_values(_STAIR_RANGE, num_levels)
