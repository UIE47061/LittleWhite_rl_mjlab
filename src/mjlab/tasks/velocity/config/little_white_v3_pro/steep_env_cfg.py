"""The RoboGauge CTS-MoE task on harder ground: slopes to 48 degrees, stairs to 22 cm.

Meant to go on from a checkpoint of the normal task: robot, observations, actions and
network are the same. Everything that differs is in this file, ``steep_terms.py`` and
``mjlab/terrains/steep.py``.
"""

from __future__ import annotations

import math

from mjlab.asset_zoo.robots import little_white_v3_pro as v3_pro
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import (
  ObservationGroupCfg,
  ObservationTermCfg,
)
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl.config import RslRlOnPolicyRunnerCfg
from mjlab.sensor import GridPatternCfg, ObjRef, RayCastSensorCfg
from mjlab.terrains.steep import steep_stair_heights, steep_terrain_generator

from .env_cfg import v3_pro_robogauge_env_cfg
from .rl_cfg import v3_pro_robogauge_runner_cfg
from .steep_terms import (
  SteepVelocityCommandCfg,
  bad_orientation_on_slopes,
  belly_close_to_stairs,
  calm_steps,
  crossed_the_face,
  progress,
  push_gently_on_slopes,
  reset_base_facing_slope,
  stand_still_on_the_flat,
  start_on_the_face,
  steep_foot_friction,
  tilt_barrier_on_slopes,
)

STEEP_FRICTION = (1.2, 1.8)
"""Only on the steep columns. Below about 1.1 nobody could climb their upper levels."""


def v3_pro_steep_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = v3_pro_robogauge_env_cfg(play)
  # With mjlab's default friction model a loaded foot creeps 7 to 9 cm/s down a 45 degree
  # slope. Rubber does not, and a gait that counts on it tips over on feet that hold.
  cfg.sim.mujoco.cone = "elliptic"
  cfg.sim.mujoco.impratio = 10.0

  terrain = cfg.scene.terrain
  assert terrain is not None
  terrain.terrain_generator = steep_terrain_generator()
  terrain.max_init_terrain_level = None  # all levels; the easy ones are known already

  old = cfg.commands["twist"]
  cfg.commands["twist"] = SteepVelocityCommandCfg(
    **{name: getattr(old, name) for name in old.__dataclass_fields__}
  )
  # A 20 cm step down can only be walked forwards, like one up.
  cfg.commands["twist"].terrain_forward_names = ("stairs_up", "stairs_down")

  # Not an input of the network: only tells the action distribution when to be quiet.
  cfg.observations["calm_steps"] = ObservationGroupCfg(
    terms={
      "calm": ObservationTermCfg(
        func=calm_steps,
        params={"calm_time": 2.0, "noisy_time": 3.0, "nudge_every": 0.5},
      )
    },
    concatenate_terms=True,
    enable_corruption=False,
  )

  rewards = cfg.rewards
  rewards["progress"] = RewardTermCfg(
    func=progress, weight=1.0, params={"command_name": "twist", "steep_scale": 3.0}
  )
  # Standing, the belly is 21 cm above the ground: 1 cm too little room for a 20 cm step
  # that comes as a surprise. Falling on it ends the episode, which says too late what was
  # wrong. The legs have 8 cm to spare.
  cfg.scene.sensors = (
    *(cfg.scene.sensors or ()),
    RayCastSensorCfg(
      name="belly_scan",
      frame=ObjRef(type="body", name=v3_pro.BASE_BODY_NAME, entity="robot"),
      ray_alignment="base",
      pattern=GridPatternCfg(size=(0.36, 0.24), resolution=0.04),  # belly plus 4 cm
      max_distance=0.5,
      exclude_parent_body=True,
      include_geom_groups=(0,),
    ),
  )
  rewards["belly_close_to_stairs"] = RewardTermCfg(
    func=belly_close_to_stairs,
    weight=-2.0,
    params={"sensor_name": "belly_scan", "belly_depth": 0.05, "margin": 0.04},
  )
  rewards["stairs_up_height_gain"].params["step_height_levels"] = steep_stair_heights()
  still = rewards["stand_still_joint_deviation"]
  still.func = stand_still_on_the_flat
  still.params.update(
    sensor_name="foot_height_scan", free_degrees=10.0, full_degrees=25.0
  )
  rewards["root_tilt_barrier"] = RewardTermCfg(
    func=tilt_barrier_on_slopes,
    weight=rewards["root_tilt_barrier"].weight,
    params={
      "free_angle": math.radians(30.0),
      "margin": math.radians(10.0),
      "angle_scale": math.radians(10.0),
      "max_penalty": 25.0,
    },
  )
  cfg.terminations["bad_orientation"] = TerminationTermCfg(
    func=bad_orientation_on_slopes,
    params={"limit_angle": math.radians(60.0), "margin": math.radians(25.0)},
  )
  cfg.terminations["crossed_the_face"] = TerminationTermCfg(
    func=crossed_the_face, params={"distance": 5.5}, time_out=True
  )

  events = {}
  for name, term in cfg.events.items():
    events[name] = term
    if name == "foot_friction":  # right after it, since it overwrites part of it
      events["steep_foot_friction"] = EventTermCfg(
        mode="startup",
        func=steep_foot_friction,
        params={
          "ranges": STEEP_FRICTION,
          "asset_cfg": SceneEntityCfg(
            "robot", geom_names=v3_pro.FOOT_GEOM_NAMES, preserve_order=True
          ),
        },
      )
  cfg.events = events
  reset = cfg.events["reset_base"]
  reset.func = reset_base_facing_slope
  reset.params["steep_yaw"] = 0.25
  cfg.events["start_on_the_face"] = EventTermCfg(
    mode="reset",
    func=start_on_the_face,
    params={
      "share": 0.0 if play else 0.5,
      "distance": (1.6, 4.0),
      "asset_cfg": SceneEntityCfg(
        "robot", joint_names=v3_pro.JOINT_NAMES, preserve_order=True
      ),
    },
  )
  if "push_robot" in cfg.events:
    push = cfg.events["push_robot"]
    push.func = push_gently_on_slopes
    push.params["steep_scale"] = 0.4
  return cfg


def v3_pro_steep_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  cfg = v3_pro_robogauge_runner_cfg()
  cfg.experiment_name = "little_white_v3_pro_steep"
  # With noise on every step the policy learned to stand until the noise got it going, and
  # did not start walking without it.
  assert cfg.actor.distribution_cfg is not None
  cfg.actor.distribution_cfg["class_name"] = (
    "mjlab.rl.distributions:CalmStepsBetaDistribution"
  )
  cfg.algorithm.entropy_coef = 0.0
  return cfg
