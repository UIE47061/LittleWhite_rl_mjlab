"""Start poses for the get-up tasks: lying, tipping over, falling and being kicked.

They are made once, on the CPU with plain MuJoCo, when the environment is created. A pose
that starts inside the ground or inside the robot itself is thrown away. Poses that lie on
the ground first drop for 0.6 s without motor torque, so they rest the way a robot that has
switched off rests.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from mjlab.entity import Entity, EntityCfg

SETTLE_STEPS = 300
TIMESTEP = 0.002
SETTLED_SPEED = 0.45  # m/s and rad/s together
COLLISION_GROUP = 3
MAX_TRIES_PER_POSE = 200
POSES_PER_JOB = 16

QPOS = slice(0, 19)
QVEL = slice(19, 25)
TILT = 25
POSE_SIZE = 26
"""Position, quaternion and 12 joints; velocity in the body frame; tilt in degrees."""


@dataclass(frozen=True)
class PoseKind:
  roll: tuple[float, float]  # deg
  either_side: bool = False  # flip the sign of the roll half of the time
  spread: float = 9.0  # deg, added to the roll
  pitch: float = 12.0  # deg, either way
  joint_noise: float = 0.14  # rad
  hip_noise: float = 0.0  # rad, on top of joint_noise
  folded: bool = False  # legs folded against the body
  settle: bool = False  # drop without torque until it rests
  drop: bool = False  # start in the air
  roll_speed: tuple[float, float] | None = None  # rad/s, in the direction of the roll
  rocking: tuple[float, float] | None = None  # rad/s, in either direction
  kicked: bool = False


_FLAT = {"spread": 1.0, "pitch": 1.0}
_ON_LEGS = {"folded": True, "hip_noise": 0.58, "either_side": True}

KINDS: dict[str, PoseKind] = {
  "stand": PoseKind((0, 0), joint_noise=0.015, **_FLAT),
  "prone": PoseKind((0, 0), folded=True, settle=True, **_FLAT),
  "left": PoseKind((-90, -90), folded=True, settle=True),
  "right": PoseKind((90, 90), folded=True, settle=True),
  "back": PoseKind((180, 180), folded=True, settle=True),
  "tipping": PoseKind((48, 48), either_side=True, roll_speed=(1.2, 4.2)),
  "flight35": PoseKind((35, 35), either_side=True, drop=True),
  "flight80": PoseKind((80, 80), either_side=True, drop=True),
  "flight160": PoseKind((160, 160), either_side=True, drop=True),
  "near": PoseKind((12, 55), **_ON_LEGS),
  "roll": PoseKind((105, 155), **_ON_LEGS),
  "roll_wide": PoseKind((100, 178), **_ON_LEGS),
  "rock": PoseKind((100, 178), rocking=(1.0, 8.0), **_ON_LEGS),
  "kick": PoseKind((0, 0), joint_noise=0.015, kicked=True, **_FLAT),
}


def _compile(robot: EntityCfg) -> mujoco.MjModel:
  spec = Entity(robot).spec
  spec.worldbody.add_geom(
    name="ground", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.1)
  )
  model = spec.compile()
  model.opt.timestep = TIMESTEP
  model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION
  names = [model.joint(i).name for i in range(1, model.njnt)]
  parts = ("hip", "thigh", "calf") * 4
  if len(names) != 12 or not all(p in n for p, n in zip(parts, names, strict=True)):
    raise ValueError(f"Expected a free base and hip, thigh, calf four times: {names}")
  return model


class _Sampler:
  def __init__(self, model: mujoco.MjModel, prone_height: float, seed: list[int]):
    self.model = model
    self.data = mujoco.MjData(model)
    self.home = model.key_qpos[0, 7:].copy()
    self.low, self.high = model.jnt_range[1:].T
    ids = np.flatnonzero(model.geom_group == COLLISION_GROUP)
    self.geoms, self.shapes = ids, model.geom_type[ids]
    self.sizes = model.geom_size[ids]
    self.prone_height = prone_height
    self.rng = np.random.default_rng(seed)

  def clearance(self) -> float:
    """Height of the lowest point of the robot."""
    axes = np.abs(self.data.geom_xmat[self.geoms, 6:9])
    size, up, kind = self.sizes, axes[:, 2], mujoco.mjtGeom
    extent = (axes * size).sum(1)  # box
    extent = np.where(self.shapes == kind.mjGEOM_SPHERE, size[:, 0], extent)
    capsule = size[:, 0] + up * size[:, 1]
    extent = np.where(self.shapes == kind.mjGEOM_CAPSULE, capsule, extent)
    side = np.sqrt(np.maximum(0.0, 1.0 - up * up))
    cylinder = up * size[:, 1] + size[:, 0] * side
    extent = np.where(self.shapes == kind.mjGEOM_CYLINDER, cylinder, extent)
    return float(np.min(self.data.geom_xpos[self.geoms, 2] - extent))

  def deepest_contact(self) -> float:
    contacts = self.data.contact.dist[: self.data.ncon]
    return float(contacts.min()) if len(contacts) else 0.0

  def draw(self, name: str) -> np.ndarray | None:
    kind, rng, data = KINDS[name], self.rng, self.data
    mujoco.mj_resetData(self.model, data)
    roll = rng.uniform(*kind.roll)
    if kind.either_side:
      roll *= rng.choice([-1, 1])
    angles = [
      roll + rng.uniform(-kind.spread, kind.spread),
      rng.uniform(-kind.pitch, kind.pitch),
      rng.uniform(-180, 180),
    ]
    quat = Rotation.from_euler("xyz", angles, degrees=True).as_quat()
    data.qpos[3:7] = np.roll(quat, 1)

    joints = self.home.copy()
    if kind.folded:
      joints[1::3] = rng.uniform(1.18, 1.70)
      joints[2::3] = rng.uniform(-2.60, -2.32)
    if kind.drop:
      joints[1::3] += rng.uniform(0.0, 0.4)
      joints[2::3] -= rng.uniform(0.0, 0.6)
    joints[::3] += rng.uniform(-kind.hip_noise, kind.hip_noise, 4)
    joints += rng.uniform(-kind.joint_noise, kind.joint_noise, 12)
    data.qpos[7:] = joints.clip(self.low + 0.02, self.high - 0.02)

    data.qpos[2] = 1.0
    mujoco.mj_forward(self.model, data)
    gap = rng.uniform(0.14, 0.30) if kind.drop else 0.001
    data.qpos[2] += gap - self.clearance()
    mujoco.mj_forward(self.model, data)
    if self.deepest_contact() < -0.002:
      return None
    if kind.settle:
      mujoco.mj_step(self.model, data, nstep=SETTLE_STEPS)
      mujoco.mj_forward(self.model, data)
      joints = data.qpos[7:]
      outside = (joints < self.low - 0.015) | (joints > self.high + 0.015)
      moving = np.linalg.norm(data.qvel[:6]) > SETTLED_SPEED
      if moving or outside.any() or self.deepest_contact() < -0.003:
        return None
      data.qpos[2] += 0.0001 - self.clearance()
    data.qpos[:2] = 0.0
    mujoco.mj_forward(self.model, data)

    to_world = np.zeros(9)
    mujoco.mju_quat2Mat(to_world, data.qpos[3:7])
    left_up, up = to_world[7], to_world[8]
    tilt = np.degrees(np.arccos(np.clip(up, -1.0, 1.0)))
    # Some lying poses roll on while they drop. Keep only those that still fit the name.
    if name == "prone" and (tilt > 22 or data.qpos[2] > self.prone_height):
      return None
    if name in ("left", "right") and (not 65 < tilt < 121 or left_up * roll < 0):
      return None
    if name == "back" and tilt < 145:
      return None
    return np.r_[data.qpos, self.velocity(kind, roll), tilt]

  def velocity(self, kind: PoseKind, roll: float) -> np.ndarray:
    rng, velocity = self.rng, np.zeros(6)
    if kind.roll_speed:
      velocity[3] = np.sign(roll) * rng.uniform(*kind.roll_speed)
    if kind.drop:
      velocity[:2] = rng.uniform(-0.4, 0.4, 2)
      velocity[3:] = rng.uniform(-0.55, 0.55, 3)
    if kind.rocking:
      velocity[3] = rng.choice([-1, 1]) * rng.uniform(*kind.rocking)
    if kind.kicked:
      hard, side = rng.random() < 0.7, rng.choice([-1, 1])
      velocity[0] = rng.uniform(0.0, 1.0)
      velocity[1] = side * (2.5 if hard else 1.65) * rng.uniform(0.9, 1.1)
      velocity[3] = -side * (9.0 if hard else 5.0) * rng.uniform(0.9, 1.1)
    return velocity


def build_fallen_poses(
  robot: EntityCfg, kinds: tuple[str, ...], count: int, prone_height: float, seed: int
) -> np.ndarray:
  """``count`` start poses of every kind, as an array (kinds, count, POSE_SIZE)."""
  model = _compile(robot)
  bank = np.empty((len(kinds), count, POSE_SIZE), dtype=np.float32)

  def fill(job: tuple[int, int]) -> None:
    k, first = job
    # A seed per job: the same poses whatever the number of threads or other kinds.
    number = list(KINDS).index(kinds[k])
    sampler = _Sampler(model, prone_height, [seed, number, first])
    row, end = first, min(first + POSES_PER_JOB, count)
    for _ in range((end - first) * MAX_TRIES_PER_POSE):
      pose = sampler.draw(kinds[k])
      if pose is not None:
        bank[k, row] = pose
        row += 1
        if row == end:
          return
    raise RuntimeError(f"Too few valid '{kinds[k]}' poses")

  # A robot dropped on its side often rolls on, so some kinds need many tries.
  print(f"[INFO] Making {len(kinds)} x {count} start poses, this can take a minute")
  jobs = [(k, i) for k in range(len(kinds)) for i in range(0, count, POSES_PER_JOB)]
  with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
    list(pool.map(fill, jobs))
  return bank
