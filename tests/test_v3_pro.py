"""The robot model: what has to match the real V3 Pro."""

import mujoco
import pytest

from mjlab.asset_zoo.robots import little_white_v3_pro as v3_pro
from mjlab.asset_zoo.robots.little_white_v3_pro import constants
from mjlab.entity import Entity
from mjlab.tasks.recovery.config.little_white_v3_pro.env_cfg import (
  get_recovery_robot_cfg,
)


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
  return Entity(v3_pro.get_little_white_v3_pro_robot_cfg()).spec.compile()


def test_joints_are_in_the_order_of_the_robots_motors(model):
  # The exported file lists joints in model order while the policy uses JOINT_NAMES.
  # If the two differ, left and right legs are swapped on the robot.
  joints = tuple(model.joint(i).name for i in range(1, model.njnt))
  assert joints == v3_pro.JOINT_NAMES


def test_home_height_puts_the_feet_on_the_ground(model):
  data = mujoco.MjData(model)
  data.qpos[:] = 0.0
  data.qpos[2:4] = constants.HOME_HEIGHT, 1.0
  for name in v3_pro.JOINT_NAMES:
    data.qpos[model.joint(name).qposadr[0]] = constants.HOME[name.split("_")[1]]
  mujoco.mj_forward(model, data)
  for name in v3_pro.FOOT_GEOM_NAMES:
    foot = model.geom(name)
    assert data.geom_xpos[foot.id][2] - foot.size[0] == pytest.approx(0.0, abs=5e-4)


def test_only_feet_and_floor_decide_the_friction(model):
  for name in v3_pro.FOOT_GEOM_NAMES:
    foot = model.geom(name)
    assert (foot.priority[0], foot.condim[0], foot.margin[0]) == (1, 3, 0.0)


def test_get_up_pose_starts_just_above_the_ground():
  cfg = get_recovery_robot_cfg()
  model = Entity(cfg).spec.compile()
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  for name in v3_pro.FOOT_GEOM_NAMES:
    foot = model.geom(name)
    gap = data.geom_xpos[foot.id][2] - foot.size[0]
    assert 0.0 < gap < 0.006
