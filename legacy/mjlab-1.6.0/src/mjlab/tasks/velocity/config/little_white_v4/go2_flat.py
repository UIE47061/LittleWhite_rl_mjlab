"""Unitree Go2 Flat task recipe with Little White V4 geometry and actuators."""

import math
from dataclasses import dataclass, replace

import mujoco
import torch

from mjlab.asset_zoo.robots.little_white_v4.constants import LEGS, build_spec
from mjlab.envs import mdp as common_mdp
from mjlab.managers import (
  RewardTermCfg,
  SceneEntityCfg,
  TerminationTermCfg,
)
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp.velocity_command import (
  UniformVelocityCommand,
  UniformVelocityCommandCfg,
)
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

from .env_cfgs import little_white_v4_flat_env_cfg, moving

FOOT_COLLISIONS = r".*_Foot_.*collision"
STAGES = [
  {
    "step": 0,
    "lin_vel_x": (-0.5, 1.0),
    "lin_vel_y": (-0.5, 0.5),
    "ang_vel_z": (-1.0, 1.0),
  },
  {"step": 5000 * 24, "lin_vel_x": (-1.0, 2.0), "lin_vel_y": (-1.0, 1.0)},
]


class Go2VelocityCommand(UniformVelocityCommand):
  def _resample_command(self, env_ids):
    super()._resample_command(env_ids)
    values = self.vel_command_b[env_ids]
    active = values[:, :2].norm(dim=1) + values[:, 2].abs() > 0.1
    self.vel_command_b[env_ids] = values * active[:, None]
    self.vel_command_w[env_ids] *= active[:, None]


@dataclass(kw_only=True)
class Go2VelocityCommandCfg(UniformVelocityCommandCfg):
  def build(self, env):
    return Go2VelocityCommand(self, env)


def build_go2_flat_spec():
  spec = build_spec()
  spec.add_sensor(
    name="root_angmom",
    type=mujoco.mjtSensor.mjSENS_SUBTREEANGMOM,
    objtype=mujoco.mjtObj.mjOBJ_BODY,
    objname="base_link",
  )
  return spec


def track_linear(env, std=0.5):
  velocity = env.scene["robot"].data.root_link_lin_vel_b
  command = env.command_manager.get_command("twist")
  xy = (velocity[:, :2] - command[:, :2]).square().sum(1)
  return torch.exp(-(xy + 2.0 * velocity[:, 2].square()) / std**2)


def track_angular(env, inverse_variance=2.0):
  velocity = env.scene["robot"].data.root_link_ang_vel_b
  command = env.command_manager.get_command("twist")
  yaw = (velocity[:, 2] - command[:, 2]).square()
  roll_pitch = velocity[:, :2].square().sum(1)
  return torch.exp(-inverse_variance * (yaw + 0.05 * roll_pitch))


def tilt(env):
  return env.scene["robot"].data.projected_gravity_b[:, :2].square().sum(1)


def stand_deviation(env):
  data = env.scene["robot"].data
  return (data.joint_pos - data.default_joint_pos).square().sum(1) * ~moving(env)


def flat_foot_heights(env, asset_cfg):
  robot = env.scene[asset_cfg.name]
  return robot.data.site_pos_w[:, asset_cfg.site_ids, 2] - env.scene.env_origins[:, 2:3]


def flat_foot_clearance(env, asset_cfg):
  robot = env.scene[asset_cfg.name]
  speed = robot.data.site_lin_vel_w[:, asset_cfg.site_ids, :2].norm(dim=-1)
  return ((flat_foot_heights(env, asset_cfg) - 0.10).abs() * speed).sum(1) * moving(env)


def little_white_v4_go2_flat_env_cfg(play=False):
  cfg = little_white_v4_flat_env_cfg(play=play)
  std = make_velocity_env_cfg()
  cfg.scene.entities["robot"].spec_fn = build_go2_flat_spec
  cfg.scene.sensors = tuple(
    s for s in cfg.scene.sensors if s.name != "foot_height_scan"
  )
  cfg.scene.sensors += (
    ContactSensorCfg(
      name="nonfoot_ground_touch",
      primary=ContactMatch(
        mode="geom",
        pattern=r".*_collision\d*$",
        exclude=(FOOT_COLLISIONS,),
        entity="robot",
      ),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found", "force"),
      reduce="none",
      num_slots=1,
      history_length=4,
    ),
  )
  cfg.actions["joint_pos"].scale = 0.25
  cfg.commands["twist"] = Go2VelocityCommandCfg(
    entity_name="robot",
    resampling_time_range=(3.0, 8.0),
    rel_standing_envs=0.05,
    heading_command=True,
    rel_heading_envs=1.0,
    heading_control_stiffness=0.5,
    debug_vis=True,
    ranges=UniformVelocityCommandCfg.Ranges(
      lin_vel_x=(-0.5, 1.0),
      lin_vel_y=(-0.5, 0.5),
      ang_vel_z=(-0.5, 0.5) if play else (-1.0, 1.0),
      heading=(-math.pi, math.pi),
    ),
  )
  cfg.events = std.events
  cfg.events["reset_base"].params["pose_range"]["z"] = (0.0, 0.0)
  cfg.events["foot_friction"].params.update(
    asset_cfg=SceneEntityCfg("robot", geom_names=(FOOT_COLLISIONS,)),
    ranges=(0.3, 1.6),
  )
  cfg.events["push_robot"].interval_range_s = (5.0, 6.0)
  cfg.events["base_com"].params.update(
    asset_cfg=SceneEntityCfg("robot", body_names=("base_link",)),
    ranges={axis: (-0.05, 0.05) for axis in range(3)},
  )
  cfg.curriculum = {} if play else {"command_vel": std.curriculum["command_vel"]}
  if play:
    cfg.events.pop("push_robot")
  else:
    cfg.curriculum["command_vel"].params["velocity_stages"] = STAGES
  actor_order = (
    "base_ang_vel",
    "projected_gravity",
    "command",
    "gait_phase",
    "joint_pos",
    "joint_vel",
    "actions",
  )
  actor = cfg.observations["actor"]
  actor.terms = {name: actor.terms[name] for name in actor_order}
  actor.enable_corruption = not play
  critic = cfg.observations["critic"]
  critic.terms["foot_height"].func = flat_foot_heights
  critic.terms["foot_height"].params = {
    "asset_cfg": SceneEntityCfg("robot", site_names=LEGS, preserve_order=True),
  }
  critic.terms = {
    name: critic.terms[name]
    for name in (
      "base_lin_vel",
      *actor_order,
      "foot_height",
      "foot_air_time",
      "foot_contact",
      "foot_contact_forces",
    )
  }
  cfg.rewards.pop("upright")
  cfg.rewards.pop("air_time", None)
  cfg.rewards.update(
    {
      "track_linear_velocity": RewardTermCfg(func=track_linear, weight=1.0),
      "track_angular_velocity": RewardTermCfg(func=track_angular, weight=1.0),
      "body_orientation_l2": RewardTermCfg(func=tilt, weight=-1.0),
      "is_terminated": RewardTermCfg(func=common_mdp.is_terminated, weight=-200.0),
      "joint_acc_l2": RewardTermCfg(func=common_mdp.joint_acc_l2, weight=-2.5e-7),
      "stand_still": RewardTermCfg(func=stand_deviation, weight=-1.0),
      "foot_clearance": RewardTermCfg(
        func=flat_foot_clearance,
        weight=-1.0,
        params={
          "asset_cfg": SceneEntityCfg("robot", site_names=LEGS, preserve_order=True)
        },
      ),
    }
  )
  for name, weight in (
    ("body_ang_vel", -0.05),
    ("angular_momentum", -0.025),
    ("dof_pos_limits", -10.0),
    ("action_rate_l2", -0.05),
  ):
    cfg.rewards[name].weight = weight
  cfg.terminations["illegal_contact"] = TerminationTermCfg(
    func=mdp.illegal_contact,
    params={"sensor_name": "nonfoot_ground_touch", "force_threshold": 10.0},
  )
  return cfg


def go2_motor_env_cfg(play=False, strong_tracking=False):
  cfg = little_white_v4_go2_flat_env_cfg(play=play)
  articulation = cfg.scene.entities["robot"].articulation
  template = articulation.actuators[0]
  articulation.actuators = tuple(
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
  if strong_tracking:
    linear = cfg.rewards["track_linear_velocity"]
    angular = cfg.rewards["track_angular_velocity"]
    linear.weight = angular.weight = 3.0
    linear.params = {"std": 0.35}
    angular.params = {"inverse_variance": 1 / 0.35**2}
  return cfg
