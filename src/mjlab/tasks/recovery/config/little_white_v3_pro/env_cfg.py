"""Get-up task of the Little White V3 Pro.

For simulation only. The motors here are ideal: 27 Nm at any speed. The policy uses that
to throw itself over at joint speeds of up to 55 rad/s, while the real DM4340 stops at
5.2 rad/s (see ``real_params.py``). It cannot do the same on the robot.
"""

import mujoco

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.asset_zoo.robots.little_white_v3_pro import (
  FOOT_BODY_NAMES,
  FOOT_SITE_NAMES,
  LEGS,
  get_spec,
)
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.tasks.recovery.recovery_env_cfg import (
  RecoveryRobot,
  RecoveryStage,
  recovery_env_cfg,
)
from mjlab.utils.spec_config import CollisionCfg

# Wider and higher than the walking pose, the pose this robot was taught to get up into.
STAND_POSE = {
  f"{leg}_{joint}_joint": angle
  for leg, hip in {"FL": -0.10, "FR": 0.10, "RL": -0.10, "RR": 0.10}.items()
  for joint, angle in {"hip": hip, "thigh": 0.85, "calf": -1.55}.items()
}
SPAWN_HEIGHT = 0.302  # m, feet just above the ground in STAND_POSE

# The first 600 iterations teach it to get up from its belly and sides, and to catch
# itself after a kick. Then the weight moves to lying on the back.
STAGES = (
  RecoveryStage(
    iteration=0,
    poses={
      "stand": 4,
      "prone": 5,
      "left": 12,
      "right": 12,
      "back": 8,
      "tipping": 5,
      "near": 6,
      "roll": 40,
      "kick": 8,
    },
    rewards={
      "roll_progress": {
        "params": {"gain": 18.0, "crossing": 6.0, "rocking": 0.0},
      },
      "impact_cost": {"params": {"lying_factor": 1.0}},
    },
  ),
  RecoveryStage(
    iteration=250,
    poses={
      "stand": 4,
      "prone": 4,
      "left": 10,
      "right": 10,
      "back": 24,
      "tipping": 5,
      "flight35": 2,
      "flight80": 2,
      "flight160": 2,
      "near": 5,
      "roll": 17,
      "kick": 15,
    },
  ),
  RecoveryStage(
    iteration=600,
    poses={
      "stand": 3,
      "prone": 3,
      "left": 7,
      "right": 7,
      "back": 28,
      "tipping": 4,
      "flight35": 2,
      "flight80": 3,
      "flight160": 8,
      "near": 4,
      "roll_wide": 10,
      "kick": 9,
      "rock": 12,
    },
    rewards={
      "roll_progress": {
        "params": {"gain": 250.0, "crossing": 120.0, "rocking": 1.2},
      },
      "impact_cost": {"params": {"lying_factor": 0.35}},
    },
  ),
)


def get_recovery_spec() -> mujoco.MjSpec:
  spec = get_spec()
  # Lying on the ground the legs do touch the body, so here the robot can hit itself.
  for leg in LEGS:
    spec.add_exclude(bodyname1=f"{leg}_Thigh_link", bodyname2=f"{leg}_Calf_link")
  for name, kind in (
    ("imu_ang_vel", mujoco.mjtSensor.mjSENS_GYRO),
    ("imu_lin_vel", mujoco.mjtSensor.mjSENS_VELOCIMETER),
  ):
    spec.add_sensor(
      name=name, type=kind, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu"
    )
  return spec


def get_recovery_robot_cfg() -> EntityCfg:
  foot = r"^[FR][LR]_Foot_collision$"
  return EntityCfg(
    spec_fn=get_recovery_spec,
    init_state=EntityCfg.InitialStateCfg(
      pos=(0.0, 0.0, SPAWN_HEIGHT),
      joint_pos=dict(STAND_POSE),
      joint_vel={".*": 0.0},
    ),
    collisions=(
      CollisionCfg(
        geom_names_expr=(".*_collision",),
        contype=2,
        conaffinity=3,
        condim=3,
        priority={foot: 1},
        friction={foot: (0.8, 0.02, 0.01)},
        margin=0.0,
      ),
    ),
    articulation=EntityArticulationInfoCfg(
      actuators=tuple(
        BuiltinPositionActuatorCfg(
          target_names_expr=(f".*_{joint}_joint",),
          stiffness=40.0,
          damping=0.7,
          effort_limit=27.0,
          armature=armature,
          frictionloss=0.1,
        )
        for joint, armature in (("hip", 0.01), ("thigh", 0.01), ("calf", 0.02))
      ),
      soft_joint_pos_limit_factor=0.9,
    ),
  )


def little_white_v3_pro_recovery_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  robot = RecoveryRobot(
    cfg=get_recovery_robot_cfg(),
    feet=FOOT_BODY_NAMES,
    foot_sites=FOOT_SITE_NAMES,
    action_scale=0.5,
    target_limits={
      ".*_hip_joint": (-1.04, 1.04),
      ".*_thigh_joint": (-1.56, 1.56),
      ".*_calf_joint": (-2.87, -0.79),
    },
    stand_height=0.2845,
    foot_load=3.9,
    lift_range=(0.065, 0.205),
    body_force=(120.0, 230.0),
    foot_force=(165.0, 330.0),
    joint_limit_weight=-0.5,
    prone_height=0.177,
  )
  cfg = recovery_env_cfg(robot, STAGES, num_envs=4096, play=play)
  # This robot also learns to roll on from its side, not only from its back.
  cfg.rewards["roll_progress"].params.update(start_below=0.5, stop_at=0.9)
  return cfg
