"""Harder terrain for the V3 Pro: slopes to 48 degrees and stairs to 22 cm.

The RoboGauge set in ``robogauge.py`` stops at 15 degrees and 15 cm. This one keeps its
columns, raises their limits and adds two columns with straight, evenly steep faces: a
square pit to walk out of (up, four faces) and a ridge to walk off (down, two faces).

The faces are tilted boxes, not a heightfield. MuJoCo collides with a heightfield as many
small upright prisms, and on a steep slope a foot now and then hits the side of one: a
robot standing still on 41 degrees was thrown off at 2.7 m/s within two control steps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import mujoco
import numpy as np

from mjlab.terrains.robogauge import (
  ROBOGAUGE_DIFFICULTY_RANGE,
  ROBOGAUGE_NUM_LEVELS,
  level_range,
  robogauge_sub_terrain,
  robogauge_terrain_generator,
)
from mjlab.terrains.terrain_generator import (
  SubTerrainCfg,
  TerrainGeneratorCfg,
  TerrainGeometry,
  TerrainOutput,
)

STEEP_TERRAIN_NAMES = ("steep_up", "steep_down")
STEEP_UP_DEGREES = (18.0, 48.0)
"""Level 1 and level 10. The goal is 45 degrees, which is level 9; level 10 is margin."""
STEEP_DOWN_DEGREES = (12.0, 45.0)
PLATFORM_WIDTH = 2.0
"""Flat square in the middle of the two steep columns, in metres."""
STAIR_HEIGHTS = (0.05, 0.22)
"""The goal is 20 cm, which is level 9; level 10 is margin."""
SLOPE_DEGREES = (5.7, 25.0)
"""For the two reference slope columns, which are walked in every direction. Sideways the
V3 Pro tips over at about 30 degrees, so a higher limit would not teach anything."""

# "flat" sits between the steep columns and the rest: robots that wander off their own
# patch then mostly meet flat ground, not a 45 degree pit.
_PROPORTIONS = {
  "steep_down": 0.08,
  "steep_up": 0.18,
  "flat": 0.10,
  "wave": 0.07,
  "slope": 0.10,
  "rough_slope": 0.08,
  "stairs_up": 0.19,
  "stairs_down": 0.12,
  "obstacles": 0.08,
}


_THICKNESS = 0.5
_FLOOR_RGBA = (0.45, 0.45, 0.50, 1.0)
_FACE_RGBA = (0.80, 0.45, 0.30, 1.0)


@dataclass(kw_only=True)
class SteepFacesCfg(SubTerrainCfg):
  """Flat faces of one angle around a flat start, 2 m wide, with a flat rim outside."""

  degrees_range: tuple[float, float]
  platform_width: float = PLATFORM_WIDTH
  border_width: float = 1.0
  up: bool = True
  """A square pit with four faces to walk up, instead of a ridge with two to walk down."""

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    del rng  # Nothing random.
    low, high = self.degrees_range
    angle = math.radians(low + difficulty * (high - low))
    body = spec.body("terrain")
    middle = np.array([0.5 * self.size[0], 0.5 * self.size[1], 0.0])
    inner = 0.5 * self.platform_width
    outer = 0.5 * min(self.size) - self.border_width
    height = (outer - inner) * math.tan(angle)
    geometries = []

    def box(size, position, quat=(1.0, 0.0, 0.0, 0.0), rgba=_FLOOR_RGBA):
      """``position`` is the middle of the top side, relative to the patch middle."""
      half = 0.5 * np.array(size)
      top_to_middle = np.zeros(3)
      mujoco.mju_rotVecQuat(top_to_middle, np.array([0, 0, -half[2]]), np.array(quat))
      geom = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=half,
        pos=middle + np.array(position) + top_to_middle,
        quat=quat,
      )
      geometries.append(TerrainGeometry(geom=geom, color=rgba))

    def face(turn, start_z, width, slope):
      """A tilted slab from the platform to the rim, 0.3 m longer at its lower end.

      The extra piece ends inside the floor. In the pit the slabs cross in the corners,
      and the higher one is always the right one.
      """
      extra = 0.3
      length = (outer - inner) / math.cos(slope)
      along = 0.5 * length - (0.5 * extra if slope > 0 else -0.5 * extra)
      out = inner + along * math.cos(slope)
      yaw = np.array([math.cos(0.5 * turn), 0.0, 0.0, math.sin(0.5 * turn)])
      pitch = np.array([math.cos(0.5 * slope), 0.0, -math.sin(0.5 * slope), 0.0])
      quat = np.zeros(4)
      mujoco.mju_mulQuat(quat, yaw, pitch)
      position = (
        out * math.cos(turn),
        out * math.sin(turn),
        start_z + along * math.sin(slope),
      )
      box((length + extra, width, _THICKNESS), position, tuple(quat), _FACE_RGBA)

    size_x, size_y = self.size
    if self.up:
      box((2 * outer, 2 * outer, _THICKNESS), (0, 0, -height))
      for i in range(4):
        face(0.5 * math.pi * i, -height, 2 * outer, angle)
      rim = self.border_width
      for sign in (-1, 1):
        x, y = sign * (outer + 0.5 * rim), sign * (outer + 0.5 * rim)
        box((rim, size_y, _THICKNESS), (x, 0, 0))
        box((2 * outer, rim, _THICKNESS), (0, y, 0))
      start = -height
    else:
      box((size_x, size_y, _THICKNESS), (0, 0, 0))
      box((2 * inner, size_y, 0.6 * height), (0, 0, height))
      for turn in (0.0, math.pi):
        face(turn, height, size_y, -angle)
      start = height
    return TerrainOutput(
      origin=middle + np.array([0.0, 0.0, start]), geometries=geometries
    )


def steep_faces(
  up: bool, degrees_range: tuple[float, float], proportion: float = 1.0
) -> SteepFacesCfg:
  return SteepFacesCfg(proportion=proportion, degrees_range=degrees_range, up=up)


def _sub_terrain(name: str) -> SubTerrainCfg:
  weight = _PROPORTIONS[name]
  if name in STEEP_TERRAIN_NAMES:
    up = name == "steep_up"
    bounds = STEEP_UP_DEGREES if up else STEEP_DOWN_DEGREES
    return steep_faces(up, level_range(*bounds), weight)
  cfg = robogauge_sub_terrain(name, proportion=weight)
  if name == "slope":
    return steep_faces(True, level_range(*SLOPE_DEGREES), weight)
  if name == "rough_slope":
    low, high = (math.tan(math.radians(d)) for d in SLOPE_DEGREES)
    return replace(cfg, slope_range=level_range(low, high))
  if name in ("stairs_up", "stairs_down"):
    return replace(cfg, step_height_range=level_range(*STAIR_HEIGHTS))
  return cfg


def steep_terrain_generator(seed: int | None = None) -> TerrainGeneratorCfg:
  cfg = robogauge_terrain_generator(seed=seed)
  cfg.sub_terrains = {name: _sub_terrain(name) for name in _PROPORTIONS}
  cfg.num_cols = len(_PROPORTIONS)
  return cfg


def _level_values(bounds: tuple[float, float]) -> tuple[float, ...]:
  """The value of every level: evenly spaced from the first to the last."""
  first, last = ROBOGAUGE_DIFFICULTY_RANGE
  low, high = level_range(*bounds)
  steps = ROBOGAUGE_NUM_LEVELS - 1
  return tuple(
    low + (first + (last - first) * i / steps) * (high - low) for i in range(steps + 1)
  )


def steep_stair_heights() -> tuple[float, ...]:
  return _level_values(STAIR_HEIGHTS)


def steep_degrees(name: str) -> tuple[float, ...]:
  return _level_values(STEEP_UP_DEGREES if name == "steep_up" else STEEP_DOWN_DEGREES)
