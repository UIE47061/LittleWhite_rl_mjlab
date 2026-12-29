"""Little White V3 Pro model and actuators for mjlab."""

from pathlib import Path

import mujoco

from mjlab.actuator import DcMotorActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

from . import real_params as real

XML = Path(__file__).with_name("little_white_v3_pro.xml")

# Policy, model and motors on the robot all use this order.
LEGS = ("FL", "FR", "RL", "RR")
JOINT_NAMES = tuple(
  f"{leg}_{joint}_joint" for leg in LEGS for joint in ("hip", "thigh", "calf")
)
BASE_BODY_NAME = "base_link"
FOOT_BODY_NAMES = tuple(f"{leg}_Foot_link" for leg in LEGS)
FOOT_GEOM_NAMES = tuple(f"{leg}_Foot_collision" for leg in LEGS)
FOOT_SITE_NAMES = tuple(f"{leg}_foot_site" for leg in LEGS)
LEG_BODY_NAMES = tuple(
  f"{leg}_{link}_link" for leg in LEGS for link in ("Hip", "Thigh", "Calf")
)
LINK_BODY_NAMES = (*LEG_BODY_NAMES, *FOOT_BODY_NAMES)

# Stance of the lab's old V3 policy, the steadiest one on the real robot so far.
HOME = {"hip": 0.0, "thigh": 0.9, "calf": -1.8}  # rad
HOME_HEIGHT = 0.2585  # m, base above flat ground at HOME; checked by a test
ACTION_SCALE = 0.25  # rad per unit of action

PHYSICS_TIMESTEP = 0.005


def get_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(XML))
  # mjlab adds its own motors, and reads the state directly instead of from sensors.
  for item in (*spec.actuators, *spec.sensors, *spec.keys):
    spec.delete(item)
  for body, site in zip(FOOT_BODY_NAMES, FOOT_SITE_NAMES, strict=True):
    spec.body(body).add_site(name=site, size=(0.01, 0.0, 0.0), group=5)
  return spec


def _motors(joint: str) -> DcMotorActuatorCfg:
  return DcMotorActuatorCfg(
    target_names_expr=(f".*_{joint}_joint",),
    stiffness=real.KP,
    damping=real.KD,
    effort_limit=real.EFFORT_LIMIT,
    saturation_effort=real.SATURATION_EFFORT,
    velocity_limit=real.NO_LOAD_SPEED,
    armature=real.ARMATURE[joint],
    frictionloss=real.FRICTION[joint],
    viscous_damping=real.DAMPING,
    delay_min_lag=round(real.DELAY_S[0] / PHYSICS_TIMESTEP),
    delay_max_lag=round(real.DELAY_S[1] / PHYSICS_TIMESTEP),
    # One delay per robot and episode. A delay that changes every few steps averages
    # out to the middle of the range, and the slow end is what makes the robot shake.
    # The three groups share one delay, because mjlab fuses motors with equal settings.
    delay_update_period=100_000,
    delay_per_env_phase=False,
  )


def get_little_white_v3_pro_robot_cfg() -> EntityCfg:
  foot = r"^[FR][LR]_Foot_collision$"
  return EntityCfg(
    spec_fn=get_spec,
    init_state=EntityCfg.InitialStateCfg(
      pos=(0.0, 0.0, HOME_HEIGHT + 0.03),
      joint_pos={f".*_{joint}_joint": angle for joint, angle in HOME.items()},
      joint_vel={".*": 0.0},
    ),
    collisions=(
      # As in the reference robot: contact with the ground only, not between own links.
      # The feet outrank the floor, so foot friction is the one that counts.
      CollisionCfg(
        geom_names_expr=(".*_collision",),
        contype=0,
        conaffinity=1,
        condim={foot: 3, ".*_collision": 1},
        priority={foot: 1},
        friction={foot: (0.8,)},
        solref=(0.02, 1.0),
        margin=0.0,
      ),
    ),
    articulation=EntityArticulationInfoCfg(
      actuators=tuple(_motors(joint) for joint in HOME),
      soft_joint_pos_limit_factor=0.9,
    ),
  )
