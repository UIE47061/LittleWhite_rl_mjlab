"""Get-up task of the Little White V4, with the motors of a Unitree Go2."""

from mjlab.asset_zoo.robots.little_white_v4 import (
  FEET,
  LEGS,
  get_little_white_v4_robot_cfg,
  with_go2_motors,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.tasks.recovery.recovery_env_cfg import (
  RecoveryRobot,
  RecoveryStage,
  recovery_env_cfg,
)

# Two runs of the original project in one: easy poses first, then from 3600 on mostly the
# back, with a reward for rolling over and a higher price for hard and jerky moves.
STAGES = (
  RecoveryStage(
    iteration=0,
    poses={
      "stand": 8,
      "prone": 18,
      "left": 16,
      "right": 16,
      "back": 2,
      "tipping": 5,
      "near": 30,
      "roll": 5,
    },
    rewards={
      "roll_progress": {"weight": 0.0},
      "impact_cost": {
        "weight": -0.55,
        "params": {"max_force": 1000.0, "joint_speed_weight": 0.08},
      },
      "action_rate_l2": {"weight": -0.006},
    },
  ),
  RecoveryStage(
    iteration=500,
    poses={
      "stand": 6,
      "prone": 10,
      "left": 18,
      "right": 18,
      "back": 8,
      "tipping": 8,
      "flight35": 2,
      "near": 15,
      "roll": 15,
    },
  ),
  RecoveryStage(
    iteration=1500,
    poses={
      "stand": 5,
      "prone": 8,
      "left": 15,
      "right": 15,
      "back": 14,
      "tipping": 8,
      "flight35": 6,
      "flight80": 5,
      "flight160": 2,
      "near": 10,
      "roll": 12,
    },
  ),
  RecoveryStage(
    iteration=3600,
    poses={
      "stand": 5,
      "prone": 5,
      "left": 10,
      "right": 10,
      "back": 30,
      "tipping": 6,
      "flight35": 6,
      "flight80": 6,
      "flight160": 10,
      "near": 4,
      "roll": 8,
    },
    rewards={
      "roll_progress": {"weight": 1.0},
      "impact_cost": {
        "weight": -0.7,
        "params": {"max_force": 1800.0, "joint_speed_weight": 0.24},
      },
      "action_rate_l2": {"weight": -0.012},
    },
  ),
)


def little_white_v4_recovery_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  robot = RecoveryRobot(
    cfg=with_go2_motors(get_little_white_v4_robot_cfg()),
    feet=FEET,
    foot_sites=LEGS,
    action_scale=0.4,
    target_limits={
      ".*_hip_joint": (-1.04, 1.04),
      ".*_thigh_joint": (-1.56, 3.48),
      ".*_calf_joint": (-2.70, -0.79),
    },
    stand_height=0.3055,
    foot_load=5.9,
    lift_range=(0.07, 0.225),
    body_force=(180.0, 350.0),
    foot_force=(250.0, 500.0),
    joint_limit_weight=-2.0,
    prone_height=0.19,
  )
  return recovery_env_cfg(robot, STAGES, num_envs=1024, play=play)
