"""Get-up task shared by the Little White robots.

One policy without memory learns to get up from any pose within 5 s. Six of its 48 inputs
are always zero: they keep the places of the command, gait phase and height of a walking
policy, so that both kinds can run on the same inputs and older policies still load.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.recovery import mdp
from mjlab.tasks.recovery.mdp.rewards import RESET_TERM
from mjlab.tasks.velocity import mdp as velocity_mdp
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

STEPS_PER_ITERATION = 24
FOOT_COLLISIONS = r".*_Foot_.*collision"


@dataclass(frozen=True)
class RecoveryStage:
  """What changes at one training iteration."""

  iteration: int
  poses: dict[str, float]
  """Share of each kind of start pose, see ``mdp.KINDS``."""
  rewards: dict[str, dict[str, Any]] = field(default_factory=dict)
  """New ``weight`` or ``params`` of a reward."""


@dataclass(frozen=True)
class RecoveryRobot:
  """The numbers that depend on the size and weight of the robot."""

  cfg: EntityCfg
  feet: tuple[str, ...]  # bodies
  foot_sites: tuple[str, ...]
  action_scale: float  # rad per unit of action
  target_limits: dict[str, tuple[float, float]]  # rad, just inside the joint range
  stand_height: float  # m
  foot_load: float  # N, a foot carries weight above this
  lift_range: tuple[float, float]  # m, lying height and the way up from there
  body_force: tuple[float, float]  # N, free up to and scale of the penalty
  foot_force: tuple[float, float]  # N
  joint_limit_weight: float
  prone_height: float  # m, highest base when it lies on its belly


def recovery_env_cfg(
  robot: RecoveryRobot,
  stages: tuple[RecoveryStage, ...],
  num_envs: int,
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  feet = SceneEntityCfg("robot", site_names=robot.foot_sites, preserve_order=True)
  noise = {
    "base_ang_vel": Unoise(n_min=-0.2, n_max=0.2),
    "projected_gravity": Unoise(n_min=-0.05, n_max=0.05),
    "joint_pos": Unoise(n_min=-0.01, n_max=0.01),
    "joint_vel": Unoise(n_min=-1.5, n_max=1.5),
  }

  def proprioception(biased: bool) -> dict[str, ObservationTermCfg]:
    return {
      "base_ang_vel": ObservationTermCfg(
        func=mdp.builtin_sensor, params={"sensor_name": "robot/imu_ang_vel"}
      ),
      "projected_gravity": ObservationTermCfg(func=mdp.projected_gravity),
      "command": ObservationTermCfg(func=mdp.zeros, params={"size": 3}),
      "gait_phase": ObservationTermCfg(func=mdp.zeros, params={"size": 2}),
      "joint_pos": ObservationTermCfg(
        func=mdp.joint_pos_rel, params={"biased": True} if biased else {}
      ),
      "joint_vel": ObservationTermCfg(func=mdp.joint_vel_rel),
      "actions": ObservationTermCfg(func=mdp.last_action),
    }

  actor = proprioception(biased=True)
  for name, term_noise in noise.items():
    actor[name].noise = term_noise
  height = {"height_offset": ObservationTermCfg(func=mdp.zeros, params={"size": 1})}
  contact = {"sensor_name": "feet_ground_contact"}
  critic = {
    "base_lin_vel": ObservationTermCfg(
      func=mdp.builtin_sensor, params={"sensor_name": "robot/imu_lin_vel"}
    ),
    **proprioception(biased=False),
    "foot_height": ObservationTermCfg(func=mdp.foot_height, params={"asset_cfg": feet}),
    "foot_air_time": ObservationTermCfg(
      func=velocity_mdp.foot_air_time, params=dict(contact)
    ),
    "foot_contact": ObservationTermCfg(
      func=velocity_mdp.foot_contact, params=dict(contact)
    ),
    "foot_contact_forces": ObservationTermCfg(
      func=velocity_mdp.foot_contact_forces, params=dict(contact)
    ),
    **height,
  }

  rewards = {
    "righting": RewardTermCfg(func=mdp.righting, weight=0.65),
    "supported_stand": RewardTermCfg(
      func=mdp.supported_stand,
      weight=1.0,
      params={
        "stand_height": robot.stand_height,
        "foot_load": robot.foot_load,
        "lift_range": robot.lift_range,
      },
    ),
    "righting_in_flight": RewardTermCfg(func=mdp.righting_in_flight, weight=0.25),
    "roll_progress": RewardTermCfg(
      func=mdp.roll_progress,
      weight=1.0,
      params={
        "start_below": -0.25,
        "stop_at": 0.45,
        "gain": 18.0,
        "crossing": 6.0,
        "rocking": 0.0,
      },
    ),
    "impact_cost": RewardTermCfg(
      func=mdp.impact_cost,
      weight=-0.7,
      params={
        "body_force": robot.body_force,
        "foot_force": robot.foot_force,
        "max_force": 1800.0,
        "joint_speed_weight": 0.24,
        "lying_factor": 1.0,
      },
    ),
    "joint_pos_limits": RewardTermCfg(
      func=mdp.joint_pos_limits, weight=robot.joint_limit_weight
    ),
    "joint_torques_l2": RewardTermCfg(func=mdp.joint_torques_l2, weight=-6.0e-5),
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.012),
  }

  changes: dict[str, list[dict[str, Any]]] = {}
  for stage in stages:
    for name, change in stage.rewards.items():
      step = stage.iteration * STEPS_PER_ITERATION
      changes.setdefault(name, []).append({"step": step, **change})

  # When playing, every kind of pose comes up equally often.
  last_poses = {name: 1.0 for name, share in stages[-1].poses.items() if share}
  pose_stages = (
    [{"step": 0, "mix": last_poses}]
    if play
    else [
      {"step": stage.iteration * STEPS_PER_ITERATION, "mix": dict(stage.poses)}
      for stage in stages
    ]
  )
  events = {
    "foot_friction": EventTermCfg(
      mode="startup",
      func=dr.geom_friction,
      params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=(FOOT_COLLISIONS,)),
        "operation": "abs",
        "ranges": (0.3, 1.6),
        "shared_random": True,
      },
    ),
    "encoder_bias": EventTermCfg(
      mode="startup",
      func=dr.encoder_bias,
      params={"asset_cfg": SceneEntityCfg("robot"), "bias_range": (-0.015, 0.015)},
    ),
    "base_com": EventTermCfg(
      mode="startup",
      func=dr.body_com_offset,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=("base_link",)),
        "operation": "add",
        "ranges": {axis: (-0.015, 0.015) for axis in range(3)},
      },
    ),
    RESET_TERM: EventTermCfg(
      mode="reset",
      func=mdp.reset_to_fallen_pose,
      params={
        "stages": pose_stages,
        "poses_per_kind": 64 if play else 384,
        "prone_height": robot.prone_height,
        "seed": 8731 if play else 175,
      },
    ),
  }

  ground = ContactMatch(mode="body", pattern="terrain")
  sensors = (
    ContactSensorCfg(
      name="feet_ground_contact",
      primary=ContactMatch(mode="body", pattern=robot.feet, entity="robot"),
      secondary=ground,
      fields=("found", "force"),
      reduce="netforce",
      num_slots=1,
      track_air_time=True,
      history_length=10,
    ),
    ContactSensorCfg(
      name="nonfoot_ground_touch",
      primary=ContactMatch(
        mode="geom",
        pattern=r".*_collision\d*$",
        exclude=(FOOT_COLLISIONS,),
        entity="robot",
      ),
      secondary=ground,
      fields=("found", "force"),
      reduce="none",
      num_slots=1,
      history_length=10,
    ),
  )

  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      num_envs=num_envs,
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={"robot": robot.cfg},
      sensors=sensors,
      extent=2.0,
    ),
    observations={
      "actor": ObservationGroupCfg(
        terms={**actor, **height}, enable_corruption=not play
      ),
      "critic": ObservationGroupCfg(terms=critic, enable_corruption=False),
    },
    actions={
      "joint_pos": JointPositionActionCfg(
        entity_name="robot",
        actuator_names=(".*",),
        scale=robot.action_scale,
        use_default_offset=True,
        clip=robot.target_limits,
      )
    },
    events=events,
    rewards=rewards,
    terminations={"time_out": TerminationTermCfg(func=mdp.time_out, time_out=True)},
    curriculum={
      name: CurriculumTermCfg(
        func=mdp.reward_curriculum, params={"reward_name": name, "stages": stage_list}
      )
      for name, stage_list in changes.items()
      if not play
    },
    metrics={
      # Share of the robots that stand still when the episode ends.
      "standing_at_end": MetricsTermCfg(
        func=mdp.standing,
        reduce="last",
        params={"stand_height": robot.stand_height, "foot_load": robot.foot_load},
      ),
      "mean_action_acc": MetricsTermCfg(func=mdp.mean_action_acc),
    },
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="base_link",
      distance=1.5,
      elevation=-10.0,
      azimuth=90.0,
    ),
    sim=SimulationCfg(
      nconmax=160,
      njmax=1600,
      contact_sensor_maxmatch=64,
      mujoco=MujocoCfg(
        timestep=0.002,
        iterations=50,
        ls_iterations=45,
        ccd_iterations=50,
        impratio=10,
        cone="elliptic",
      ),
    ),
    decimation=10,
    episode_length_s=6.0 if play else 5.0,
  )
