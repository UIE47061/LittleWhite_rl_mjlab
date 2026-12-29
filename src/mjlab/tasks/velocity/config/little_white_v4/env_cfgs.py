"""Little White V4 on flat ground, forward and standing only.

From the user's mjlab 1.6.0 task. Only the imports changed: the Go1 base it stands on is
now base_cfg.py.
"""

import math

import torch

from mjlab.asset_zoo.robots.little_white_v4 import (
  FEET,
  LEGS,
  get_little_white_v4_robot_cfg,
)
from mjlab.managers import ObservationTermCfg, RewardTermCfg, SceneEntityCfg
from mjlab.sensor import ContactMatch, ObjRef

from .base_cfg import go1_flat_base_cfg

PERIOD = 0.6
DUTY_FACTOR = 0.56
PHASE_OFFSETS = (0.0, 0.5, 0.0, 0.5)


def moving(env):
  command = env.command_manager.get_command("twist")
  return command[:, :2].norm(dim=-1) + command[:, 2].abs() > 0.1


def gait_phase(env):
  return env.episode_length_buf * env.step_dt / PERIOD


def phase_input(env):
  angle = gait_phase(env) * (2 * math.pi)
  return torch.stack((angle.sin(), angle.cos()), dim=1) * moving(env)[:, None]


def diagonal_contacts(env):
  phase = gait_phase(env)
  phase = (phase[:, None] + phase.new_tensor(PHASE_OFFSETS)) % 1
  contact = env.scene["feet_ground_contact"].data.current_contact_time > 0
  return ((phase < DUTY_FACTOR) == contact).float().mean(dim=1) * moving(env)


def little_white_v4_flat_env_cfg(play=False):
  cfg = go1_flat_base_cfg(play=play)
  cfg.scene.entities = {"robot": get_little_white_v4_robot_cfg()}
  cfg.viewer.body_name = "base_link"
  cfg.sim.mujoco.timestep = 0.002
  cfg.sim.mujoco.iterations = 20
  cfg.sim.mujoco.ls_iterations = 45
  cfg.sim.nconmax = 160
  cfg.sim.njmax = 1600
  cfg.decimation = 10
  for sensor in cfg.scene.sensors:
    if sensor.name == "foot_height_scan":
      sensor.frame = tuple(
        ObjRef(type="site", name=leg, entity="robot") for leg in LEGS
      )
    elif sensor.name == "feet_ground_contact":
      sensor.primary = ContactMatch(mode="body", pattern=FEET, entity="robot")

  cfg.actions["joint_pos"].scale = {
    ".*_hip_joint": 0.20,
    ".*_thigh_joint": 0.40,
    ".*_calf_joint": 0.45,
  }
  cfg.events = {key: cfg.events[key] for key in ("reset_base", "reset_robot_joints")}
  cfg.events["reset_base"].params["pose_range"] = {"yaw": (-math.pi, math.pi)}
  cfg.curriculum.clear()
  twist = cfg.commands["twist"]
  twist.heading_command = False
  twist.ranges.heading = None
  twist.rel_heading_envs = 0.0
  twist.rel_forward_envs = 0.0
  twist.rel_standing_envs = 0.10 if not play else 0.0
  twist.ranges.lin_vel_x = (0.35, 0.55) if not play else (0.0, 0.6)
  twist.ranges.lin_vel_y = (0.0, 0.0)
  twist.ranges.ang_vel_z = (0.0, 0.0)

  actor = cfg.observations["actor"]
  actor.terms.pop("base_lin_vel")
  actor.terms["gait_phase"] = ObservationTermCfg(func=phase_input)
  actor.enable_corruption = False
  cfg.observations["critic"].terms["gait_phase"] = ObservationTermCfg(func=phase_input)
  for name in ("upright", "body_ang_vel"):
    cfg.rewards[name].params["asset_cfg"].body_names = ("base_link",)
  for name in ("foot_clearance", "foot_slip"):
    cfg.rewards[name].params["asset_cfg"] = SceneEntityCfg(
      "robot", site_names=LEGS, preserve_order=True
    )
  cfg.rewards.pop("foot_swing_height")
  for name, weight in (
    ("foot_clearance", -1.0),
    ("foot_slip", -0.25),
    ("soft_landing", -0.001),
  ):
    cfg.rewards[name].weight = weight
    cfg.rewards[name].params["command_threshold"] = 0.1
  cfg.rewards["foot_clearance"].params["target_height"] = 0.1
  pose = cfg.rewards["pose"].params
  joint_patterns = (".*_hip_joint", ".*_thigh_joint", ".*_calf_joint")
  pose["std_standing"] = dict(zip(joint_patterns, (0.05, 0.10, 0.15), strict=True))
  pose["std_walking"] = dict(zip(joint_patterns, (0.15, 0.35, 0.50), strict=True))
  pose["std_running"] = pose["std_walking"].copy()
  pose["walking_threshold"] = 0.10
  cfg.rewards["foot_gait"] = RewardTermCfg(func=diagonal_contacts, weight=0.5)
  return cfg
