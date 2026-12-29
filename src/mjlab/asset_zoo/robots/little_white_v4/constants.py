"""Little White V4 model from UIE47061/little_white_v4 at 24f8b189."""

from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

LEGS = ("FR", "FL", "RL", "RR")
FEET = tuple(f"{leg}_Foot_link" for leg in LEGS)
JOINT_POS = {
  f"{leg}_{joint}_joint": value
  for leg, hip in zip(LEGS, (0.10, -0.10, -0.10, 0.10), strict=True)
  for joint, value in (("hip", hip), ("thigh", 0.85), ("calf", -1.55))
}
SPECPATH = Path(__file__).with_name("little_white_v4.xml")


def build_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(SPECPATH))
  for geom in spec.geoms:
    if geom.group != 3:
      continue
    geom.contype = 2
    geom.conaffinity = 3
    geom.margin = 0.0
    geom.condim = 3
    if "_Foot_" in geom.name:
      geom.priority = 1
      geom.friction = (0.8, 0.02, 0.01)
  for leg, foot in zip(LEGS, FEET, strict=True):
    spec.add_exclude(bodyname1=f"{leg}_Thigh_link", bodyname2=f"{leg}_Calf_link")
    spec.body(foot).add_site(name=leg, size=(0.003, 0.003, 0.003))
  for actuator in list(spec.actuators):
    spec.delete(actuator)
  for sensor in list(spec.sensors):
    spec.delete(sensor)
  for name, kind in (
    ("imu_ang_vel", mujoco.mjtSensor.mjSENS_GYRO),
    ("imu_lin_vel", mujoco.mjtSensor.mjSENS_VELOCIMETER),
  ):
    spec.add_sensor(
      name=name, type=kind, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu"
    )
  return spec


def spawn_height() -> float:
  model = build_spec().compile()
  data = mujoco.MjData(model)
  data.qpos[2] = 0
  for joint, angle in JOINT_POS.items():
    data.joint(joint).qpos[:] = angle
  mujoco.mj_forward(model, data)
  lowest = float("inf")
  for i in np.flatnonzero(model.geom_group == 3):
    vertical = np.abs(data.geom_xmat[i].reshape(3, 3)[2])
    size = model.geom_size[i]
    kind = model.geom_type[i]
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
      extent = vertical @ size
    elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
      extent = size[0]
    elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
      extent = size[1] * vertical[2] + size[0] * np.hypot(*vertical[:2])
    elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
      extent = size[1] * vertical[2] + size[0]
    else:
      raise ValueError(f"Unsupported V4 collision shape {kind}")
    lowest = min(lowest, float(data.geom_xpos[i, 2] - extent))
  return 0.002 - lowest


def get_little_white_v4_robot_cfg() -> EntityCfg:
  return EntityCfg(
    spec_fn=build_spec,
    init_state=EntityCfg.InitialStateCfg(
      pos=(0.0, 0.0, spawn_height()), joint_pos=JOINT_POS.copy(), joint_vel={".*": 0.0}
    ),
    articulation=EntityArticulationInfoCfg(
      actuators=(
        BuiltinPositionActuatorCfg(
          target_names_expr=(".*_joint",),
          stiffness=40.0,
          damping=0.7,
          effort_limit=10.0,
          armature=0.004,
          frictionloss=0.1,
        ),
      ),
      soft_joint_pos_limit_factor=0.90,
    ),
  )


def with_go2_motors(cfg: EntityCfg) -> EntityCfg:
  """The same robot with the gains and torque limits of a Unitree Go2."""
  assert cfg.articulation is not None
  template = cfg.articulation.actuators[0]
  motors = tuple(
    replace(
      template,
      target_names_expr=(f".*_{joint}_joint",),
      stiffness=kp,
      damping=kd,
      effort_limit=limit,
      armature=armature,
    )
    for joint, kp, kd, limit, armature in (
      ("hip", 20.0, 1.0, 23.5, 0.01),
      ("thigh", 20.0, 1.0, 23.5, 0.01),
      ("calf", 40.0, 2.0, 45.0, 0.02),
    )
  )
  return replace(cfg, articulation=replace(cfg.articulation, actuators=motors))
