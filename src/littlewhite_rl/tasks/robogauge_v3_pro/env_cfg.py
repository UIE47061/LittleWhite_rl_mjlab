"""RoboGauge CTS-MoE velocity task for Little White V3 Pro.

Adapted from ``Mjlab-Velocity-RoboGauge-BigRedDog-Plus-CTS-MoE`` in
https://github.com/morrisx28/bigreddog_rl_mjlab (Apache-2.0), commit 8bdb92d, which
reproduces the training half of arXiv 2602.00678. Terrains, teacher/student split,
observations, reward terms and curricula are the reference's. What differs is marked
with "V3 Pro:" below and listed in docs/differences.md; tests/test_reference.py fails
when a difference is not on that list.
"""

from __future__ import annotations

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.robogauge.terrains import (
  robogauge_stair_heights,
  robogauge_terrain_generator,
)
from mjlab.scene import SceneCfg
from mjlab.sensor import (
  ContactMatch,
  ContactSensorCfg,
  GridPatternCfg,
  ObjRef,
  RayCastSensorCfg,
  RingPatternCfg,
  TerrainHeightSensorCfg,
)
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.config.big_reddog_plus._robogauge_commands import (
  RoboGaugeVelocityCommandCfg,
)
from mjlab.tasks.velocity.config.big_reddog_plus._robogauge_rewards import (
  track_angular_velocity_command_scaled,
  track_linear_velocity_command_scaled,
)
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from littlewhite_rl.robots import little_white_v3_pro as v3_pro
from littlewhite_rl.robots.little_white_v3_pro import real_params as real
from littlewhite_rl.robots.little_white_v3_pro.constants import PHYSICS_TIMESTEP

from .curriculums import command_levels, terrain_levels
from .events import motor_output

HISTORY_LENGTH = 5
ACTOR_TERM_DIMS = (3, 3, 3, 12, 12, 12)
"""Angular velocity, gravity direction, command, joint position, joint speed, action."""

# V3 Pro: commands. The reference goes to 1.0 m/s in x and y. Here x stops at the speed
# the real robot has walked with these motors, and y at what the hips can follow at
# 5.2 rad/s. Training starts at START_LIN_VEL_X and widens while tracking stays good.
MAX_LIN_VEL_X = 0.8  # m/s
MAX_LIN_VEL_Y = 0.5  # m/s
MAX_ANG_VEL_Z = 1.0  # rad/s
START_LIN_VEL_X = 0.5  # m/s
# V3 Pro: the real robot tilts most when the command changes suddenly or drops to zero,
# so commands change more often than the reference's fixed 10 s.
COMMAND_TIME = (3.0, 8.0)  # s
STANDING_SHARE = 0.15  # reference: 0.10

# V3 Pro: sizes. Its legs are 0.38 m long against the reference robot's 0.42 m, and it
# weighs 9 kg (8 kg plus the middle of the added mass) against 16.9 kg.
BASE_HEIGHT_TARGET = v3_pro.HOME_HEIGHT  # reference: 0.33 m
FOOT_CLEARANCE_TARGET = 0.09  # m, reference: 0.10
FORCE_RATIO = 9.0 / 16.9

# V3 Pro: pushes. The reference's published default has none, but its best run trained
# with pushes up to 0.75 m/s. Scaled to the smaller robot.
PUSH_SPEEDS = (0.3, 0.4, 0.5)  # m/s at iteration 0, 500 and 1000

TERRAIN_SCAN_MAX_DISTANCE = 5.0
TRACKING_STD = 0.5

# Penalties grow in PENALTY_STAGES equal ratios between these control steps (24 per
# iteration), and stop halfway to their final weight: at full weight the reference
# robot stopped walking.
PENALTY_START_STEP = 12_000
PENALTY_END_STEP = 60_000
PENALTY_STAGES = 24
PENALTY_CAP = 0.5
PENALTIES = {  # first weight, weight at the end of a ramp without the cap
  "lin_vel_z_l2": (-1.0, -2.0),
  "ang_vel_xy_l2": (-0.025, -0.60),
  "joint_vel_l2": (-1.0e-4, -1.0e-3),
  "action_rate_l2": (-0.005, -0.05),
  "action_smoothness": (-0.0025, -0.03),
  "touchdown_impact": (-0.001, -0.20),
  "touchdown_tangential_impact": (-0.001, -0.30),
  "touchdown_foot_velocity": (-0.001, -0.20),
  "feet_tangential_contact_force": (-0.001, -0.25),
  "root_tilt_barrier": (-0.001, -1.0),
}


def _joints() -> SceneEntityCfg:
  return SceneEntityCfg("robot", joint_names=v3_pro.JOINT_NAMES, preserve_order=True)


def _base() -> SceneEntityCfg:
  return SceneEntityCfg("robot", body_names=(v3_pro.BASE_BODY_NAME,))


def _foot_sites() -> SceneEntityCfg:
  return SceneEntityCfg("robot", site_names=v3_pro.FOOT_SITE_NAMES, preserve_order=True)


def _foot_geoms() -> SceneEntityCfg:
  return SceneEntityCfg("robot", geom_names=v3_pro.FOOT_GEOM_NAMES, preserve_order=True)


def _sensors() -> tuple:
  def ground_contact(name, bodies, history, **kwargs):
    return ContactSensorCfg(
      name=name,
      primary=ContactMatch(mode="body", pattern=bodies, entity="robot"),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found", "force"),
      num_slots=1,
      history_length=history,
      **kwargs,
    )

  return (
    # Four physics steps of history keep the peak of a landing between two actions.
    ground_contact(
      "feet_ground_contact",
      v3_pro.FOOT_BODY_NAMES,
      4,
      reduce="netforce",
      track_air_time=True,
    ),
    ground_contact("base_ground_contact", v3_pro.BASE_BODY_NAME, 4, reduce="netforce"),
    ground_contact(
      "undesired_leg_ground_contact", v3_pro.LEG_BODY_NAMES, 3, reduce="none"
    ),
    RayCastSensorCfg(
      name="terrain_scan",
      frame=ObjRef(type="body", name=v3_pro.BASE_BODY_NAME, entity="robot"),
      ray_alignment="yaw",
      pattern=GridPatternCfg(size=(1.6, 1.0), resolution=0.1),  # 17 x 11 points
      max_distance=TERRAIN_SCAN_MAX_DISTANCE,
      exclude_parent_body=True,
      include_geom_groups=(0,),
      debug_vis=True,
    ),
    TerrainHeightSensorCfg(
      name="foot_height_scan",
      frame=tuple(
        ObjRef(type="site", name=site, entity="robot")
        for site in v3_pro.FOOT_SITE_NAMES
      ),
      pattern=RingPatternCfg.single_ring(radius=0.03, num_samples=4),
      ray_alignment="yaw",
      max_distance=1.0,
      exclude_parent_body=True,
      include_geom_groups=(0,),
      debug_vis=True,
    ),
  )


def _observations(play: bool) -> dict[str, ObservationGroupCfg]:
  def shared_terms(biased: bool) -> dict[str, ObservationTermCfg]:
    # V3 Pro: noise is mjlab's default, about half the reference's. The sensors of the
    # real robot are quieter than either.
    return {
      "base_ang_vel": ObservationTermCfg(
        func=mdp.base_ang_vel, scale=0.25, noise=Unoise(n_min=-0.2, n_max=0.2)
      ),
      "projected_gravity": ObservationTermCfg(
        func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05)
      ),
      "command": ObservationTermCfg(
        func=mdp.generated_commands, params={"command_name": "twist"}
      ),
      "joint_pos": ObservationTermCfg(
        func=mdp.joint_pos_rel,
        params={"asset_cfg": _joints(), "biased": biased},
        noise=Unoise(n_min=-0.01, n_max=0.01),
      ),
      "joint_vel": ObservationTermCfg(
        func=mdp.joint_vel_rel,
        params={"asset_cfg": _joints()},
        scale=0.05,
        noise=Unoise(n_min=-1.5, n_max=1.5),
      ),
      "actions": ObservationTermCfg(func=mdp.last_action),
    }

  return {
    # What the robot itself can measure, five frames of it.
    "actor": ObservationGroupCfg(
      terms=shared_terms(biased=True),
      concatenate_terms=True,
      enable_corruption=not play,
      history_length=HISTORY_LENGTH,
      flatten_history_dim=True,
    ),
    # The teacher's extra knowledge, only available in simulation.
    "critic": ObservationGroupCfg(
      terms={
        "base_lin_vel": ObservationTermCfg(func=mdp.base_lin_vel, scale=2.0),
        **shared_terms(biased=False),
        "height_scan": ObservationTermCfg(
          func=envs_mdp.height_scan,
          params={"sensor_name": "terrain_scan"},
          scale=1.0 / TERRAIN_SCAN_MAX_DISTANCE,
        ),
        "foot_contact_forces": ObservationTermCfg(
          func=mdp.foot_contact_forces, params={"sensor_name": "feet_ground_contact"}
        ),
        "joint_torques": ObservationTermCfg(
          func=mdp.joint_torques, params={"asset_cfg": _joints()}, scale=0.05
        ),
        "joint_acc": ObservationTermCfg(
          func=mdp.joint_acc,
          params={"asset_cfg": _joints()},
          scale=0.0025,
          clip=(-10.0, 10.0),
        ),
      },
      concatenate_terms=True,
      enable_corruption=False,
      history_length=None,
      flatten_history_dim=True,
    ),
    # Three of four robots act as teachers, the rest as students.
    "cts_role": ObservationGroupCfg(
      terms={
        "teacher": ObservationTermCfg(
          func=mdp.cts_teacher_mask, params={"teacher_ratio": 0.75}
        )
      },
      concatenate_terms=True,
      enable_corruption=False,
    ),
  }


def _command() -> RoboGaugeVelocityCommandCfg:
  return RoboGaugeVelocityCommandCfg(
    entity_name="robot",
    resampling_time_range=COMMAND_TIME,
    heading_command=False,
    rel_standing_envs=STANDING_SHARE,
    rel_heading_envs=0.0,
    rel_forward_envs=0.0,
    rel_world_envs=0.0,
    rel_lateral_envs=0.0,
    debug_vis=True,
    ranges=mdp.UniformVelocityCommandCfg.Ranges(
      lin_vel_x=(-MAX_LIN_VEL_X, MAX_LIN_VEL_X),
      lin_vel_y=(-MAX_LIN_VEL_Y, MAX_LIN_VEL_Y),
      ang_vel_z=(-MAX_ANG_VEL_Z, MAX_ANG_VEL_Z),
      heading=None,
    ),
    rel_max_speed_envs=0.20,
    min_episode_command_distance=4.0,
    terrain_forward_names=("stairs_up",),
    terrain_forward_x_range=(0.3, 0.5),
    terrain_max_abs_yaw=0.1,
    terrain_reverse_prob=0.0,
  )


def _rewards() -> dict[str, RewardTermCfg]:
  contact = {"sensor_name": "feet_ground_contact"}
  tracking = {
    "base_std": TRACKING_STD,
    "command_name": "twist",
    "reference_speed": 0.5,
    "max_scale": 2.0,
  }
  rewards = {
    "track_linear_velocity": RewardTermCfg(
      func=track_linear_velocity_command_scaled, weight=2.0, params=tracking
    ),
    "track_angular_velocity": RewardTermCfg(
      func=track_angular_velocity_command_scaled, weight=1.0, params=dict(tracking)
    ),
    "terrain_upright": RewardTermCfg(
      func=mdp.upright,
      weight=1.0,
      params={
        "std": 0.25,
        "terrain_sensor_names": ("foot_height_scan",),
        "asset_cfg": _base(),
      },
    ),
    "base_height": RewardTermCfg(
      func=mdp.base_height_terrain_l2,
      weight=-1.0,
      params={
        "target_height": BASE_HEIGHT_TARGET,
        "sensor_name": "foot_height_scan",
        "asset_cfg": _base(),
      },
    ),
    "stairs_up_height_gain": RewardTermCfg(
      func=mdp.stair_height_gain,
      weight=3.0,
      params={
        "stair_terrain_names": ("stairs_up",),
        "step_height_levels": robogauge_stair_heights(),
        "height_sensor_name": "foot_height_scan",
        "num_steps": 4,
        "deadband": 0.01,
      },
    ),
    "feet_clearance": RewardTermCfg(
      func=mdp.feet_clearance_body,
      weight=-15.0,
      params={
        "target_height": FOOT_CLEARANCE_TARGET - BASE_HEIGHT_TARGET,
        "command_name": "twist",
        "command_threshold": 0.05,
        "asset_cfg": _foot_sites(),
      },
    ),
    "feet_air_time": RewardTermCfg(
      func=mdp.feet_air_time_at_touchdown,
      weight=0.5,
      params={
        **contact,
        "threshold": 0.35,
        "command_name": "twist",
        "command_threshold": 0.1,
      },
    ),
    "feet_slide": RewardTermCfg(
      func=mdp.feet_slip,
      weight=-0.1,
      params={
        **contact,
        "command_name": "twist",
        "command_threshold": 0.0,
        "asset_cfg": _foot_sites(),
      },
    ),
    "stand_still_joint_deviation": RewardTermCfg(
      func=mdp.stand_still_joint_deviation_l1,
      weight=-1.5,
      params={
        "command_name": "twist",
        "command_threshold": 0.06,
        "command_dim": 3,
        "asset_cfg": _joints(),
      },
    ),
    # V3 Pro: about half the torque of the reference robot, so four times the weight.
    "joint_torques_l2": RewardTermCfg(
      func=mdp.joint_torques_l2, weight=-1.0e-4, params={"asset_cfg": _joints()}
    ),
    "joint_acc_l2": RewardTermCfg(
      func=mdp.joint_acc_l2, weight=-2.5e-7, params={"asset_cfg": _joints()}
    ),
    "joint_pos_limits": RewardTermCfg(
      func=mdp.joint_pos_limits, weight=-3.0, params={"asset_cfg": _joints()}
    ),
    "undesired_leg_contacts": RewardTermCfg(
      func=mdp.self_collision_cost,
      weight=-1.0,
      params={"sensor_name": "undesired_leg_ground_contact", "force_threshold": 1.0},
    ),
    "termination_penalty": RewardTermCfg(func=mdp.is_terminated, weight=-200.0),
  }
  ramped = {
    "lin_vel_z_l2": (mdp.lin_vel_z_l2, {}),
    "ang_vel_xy_l2": (mdp.ang_vel_xy_l2, {}),
    "joint_vel_l2": (mdp.joint_vel_l2, {"asset_cfg": _joints()}),
    "action_rate_l2": (mdp.action_rate_l2, {}),
    "action_smoothness": (
      mdp.action_smoothness,
      {"action_name": "joint_pos", "max_penalty": 25.0},
    ),
    # V3 Pro: forces scale with the weight of the robot.
    "touchdown_impact": (
      mdp.touchdown_impact,
      {
        **contact,
        "force_threshold": 80.0 * FORCE_RATIO,
        "force_scale": 80.0 * FORCE_RATIO,
        "max_penalty": 25.0,
      },
    ),
    "touchdown_tangential_impact": (
      mdp.touchdown_tangential_impact,
      {
        **contact,
        "max_horizontal_ratio": 0.4,
        "force_scale": 40.0 * FORCE_RATIO,
        "max_penalty": 25.0,
      },
    ),
    "feet_tangential_contact_force": (
      mdp.feet_tangential_contact_force,
      {**contact, "max_horizontal_ratio": 0.6, "force_scale": 50.0 * FORCE_RATIO},
    ),
    "touchdown_foot_velocity": (
      mdp.touchdown_foot_velocity,
      {
        **contact,
        "speed_threshold": 0.2,
        "speed_scale": 0.5,
        "max_penalty": 25.0,
        "asset_cfg": _foot_sites(),
      },
    ),
    "root_tilt_barrier": (
      mdp.root_tilt_barrier,
      {
        "free_angle": math.radians(30.0),
        "angle_scale": math.radians(10.0),
        "max_penalty": 25.0,
        "asset_cfg": _base(),
      },
    ),
  }
  for name, (func, params) in ramped.items():
    rewards[name] = RewardTermCfg(func=func, weight=PENALTIES[name][0], params=params)
  return rewards


def _curriculum() -> dict[str, CurriculumTermCfg]:
  curriculum = {
    "terrain_levels": CurriculumTermCfg(
      func=terrain_levels,
      params={
        "move_up_ratio": 0.8,
        "move_down_ratio": 0.5,
        "min_command_distance": 1.0,
        "require_time_out": True,
        "exclude_promote_terms": ("sim_blowup", "nan_state"),
        "demote_on_fall_before_s": 10.0,
      },
    ),
    "command_levels": CurriculumTermCfg(
      func=command_levels,
      params={
        "command_name": "twist",
        "reward_name": "track_linear_velocity",
        "initial_ratio": START_LIN_VEL_X / MAX_LIN_VEL_X,
        "tracking_ratio": 0.8,
        "increment": (MAX_LIN_VEL_X - START_LIN_VEL_X) / 8,
        "min_completed_episodes": 1024,
        "consecutive_windows": 2,
      },
    ),
    "push_robot": CurriculumTermCfg(
      func=mdp.push_event_curriculum,
      params={
        "event_name": "push_robot",
        "stages": [
          {
            "step": step,
            "interval_range_s": interval,
            "velocity_range": {"x": (-speed, speed), "y": (-speed, speed)},
          }
          for step, interval, speed in zip(
            (0, 12_000, 24_000),
            ((5.0, 10.0), (4.0, 8.0), (3.0, 6.0)),
            PUSH_SPEEDS,
            strict=True,
          )
        ],
      },
    ),
  }
  for name, (first, last) in PENALTIES.items():
    fractions = [i / PENALTY_STAGES for i in range(PENALTY_STAGES + 1)]
    curriculum[name] = CurriculumTermCfg(
      func=mdp.reward_curriculum,
      params={
        "reward_name": name,
        "stages": [
          {
            "step": int(
              PENALTY_START_STEP + f * (PENALTY_END_STEP - PENALTY_START_STEP)
            ),
            "weight": first * (last / first) ** (f * PENALTY_CAP),
          }
          for f in fractions
        ],
      },
    )
  return curriculum


def _events() -> dict[str, EventTermCfg]:
  def once(func, **params):
    return EventTermCfg(mode="startup", func=func, params=params)

  def joints(kinds: str):
    return SceneEntityCfg("robot", joint_names=(f".*_({kinds})_joint",))

  return {
    # V3 Pro: every range below that comes from real_params was measured on the robot
    # and replaces the reference's own range for the same thing; none is added on top.
    "foot_friction": once(
      dr.geom_friction,
      asset_cfg=_foot_geoms(),
      operation="abs",
      ranges=real.FOOT_FRICTION_RANGE,
      shared_random=True,
    ),
    "add_base_mass": once(
      dr.body_mass,
      asset_cfg=_base(),
      operation="add",
      ranges=real.TRUNK_MASS_RANGE,
    ),
    "base_com": once(
      dr.body_com_offset,
      asset_cfg=_base(),
      operation="add",
      ranges=real.TRUNK_COM_RANGE,
    ),
    "randomize_link_mass": once(  # +-10 percent, as in the reference
      dr.pseudo_inertia,
      asset_cfg=SceneEntityCfg("robot", body_names=v3_pro.LINK_BODY_NAMES),
      alpha_range=(0.5 * math.log(0.9), 0.5 * math.log(1.1)),
    ),
    "joint_friction": once(
      dr.joint_friction,
      asset_cfg=joints("hip|thigh|calf"),
      operation="scale",
      ranges=real.FRICTION_SCALE_RANGE,
    ),
    "joint_armature": once(
      dr.joint_armature,
      asset_cfg=joints("hip|thigh|calf"),
      operation="scale",
      ranges=real.ARMATURE_SCALE_RANGE,
    ),
    "encoder_bias": once(
      dr.encoder_bias,
      asset_cfg=joints("hip|thigh"),
      bias_range=real.HIP_THIGH_BIAS_RANGE,
    ),
    "calf_encoder_bias": once(
      dr.encoder_bias, asset_cfg=joints("calf"), bias_range=real.CALF_BIAS_RANGE
    ),
    "foot_restitution": once(  # as in the reference
      mdp.randomize_contact_restitution,
      asset_cfg=_foot_geoms(),
      restitution_range=(0.0, 0.5),
      shared_random=True,
    ),
    "motor_output": EventTermCfg(
      mode="reset",
      func=motor_output,
      params={
        "robot_range": real.OUTPUT_ROBOT_RANGE,
        "joint_range": real.OUTPUT_JOINT_RANGE,
      },
    ),
    "reset_base": EventTermCfg(
      mode="reset",
      func=mdp.reset_root_state_uniform,
      params={
        "pose_range": {
          "x": (-0.5, 0.5),
          "y": (-0.5, 0.5),
          "yaw": (-math.pi, math.pi),
        },
        "velocity_range": {},
      },
    ),
    "reset_robot_joints": EventTermCfg(
      mode="reset",
      func=mdp.reset_joints_by_offset,
      params={
        "position_range": (0.0, 0.0),
        "velocity_range": (0.0, 0.0),
        "asset_cfg": _joints(),
      },
    ),
    "push_robot": EventTermCfg(
      mode="interval",
      func=mdp.push_by_setting_velocity,
      interval_range_s=(5.0, 10.0),
      params={
        "velocity_range": {
          axis: (-PUSH_SPEEDS[0], PUSH_SPEEDS[0]) for axis in ("x", "y")
        }
      },
    ),
  }


def _terminations() -> dict[str, TerminationTermCfg]:
  return {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "base_contact": TerminationTermCfg(
      func=mdp.illegal_contact,
      params={"sensor_name": "base_ground_contact", "force_threshold": 1.0},
    ),
    "bad_orientation": TerminationTermCfg(
      func=mdp.bad_orientation, params={"limit_angle": math.radians(60.0)}
    ),
    "out_of_terrain_bounds": TerminationTermCfg(
      func=mdp.out_of_terrain_bounds, time_out=True
    ),
    "sim_blowup": TerminationTermCfg(
      func=envs_mdp.root_velocity_out_of_range,
      params={"max_lin_vel": 20.0, "max_ang_vel": 60.0},
      time_out=True,
    ),
    "nan_state": TerminationTermCfg(func=envs_mdp.nan_detection, time_out=True),
  }


def _metrics() -> dict[str, MetricsTermCfg]:
  return {
    "mean_action_magnitude": MetricsTermCfg(func=mdp.mean_action_magnitude),
    "action_saturation": MetricsTermCfg(func=mdp.action_saturation),
    "mean_action_rate": MetricsTermCfg(func=mdp.mean_action_rate),
    "mean_action_acc": MetricsTermCfg(func=mdp.mean_action_acc),
    "max_root_tilt": MetricsTermCfg(func=mdp.root_tilt_angle, reduce="max"),
    "diagonal_support": MetricsTermCfg(
      func=mdp.diagonal_support,
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "twist",
        "command_threshold": 0.1,
      },
    ),
    # Feeds the terrain curriculum.
    "command_progress_integral": MetricsTermCfg(
      func=envs_mdp.command_aligned_progress_integral,
      params={"command_name": "twist"},
    ),
  }


def v3_pro_robogauge_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(
        terrain_type="generator",
        terrain_generator=robogauge_terrain_generator(),
        max_init_terrain_level=0,
      ),
      entities={"robot": v3_pro.get_v3_pro_robot_cfg()},
      sensors=_sensors(),
      num_envs=4096,
      env_spacing=2.5,
    ),
    observations=_observations(play),
    actions={
      "joint_pos": JointPositionActionCfg(
        entity_name="robot",
        actuator_names=v3_pro.JOINT_NAMES,
        scale=v3_pro.ACTION_SCALE,
        use_default_offset=True,
        preserve_order=True,
      )
    },
    commands={"twist": _command()},
    events=_events(),
    rewards=_rewards(),
    terminations=_terminations(),
    curriculum=_curriculum(),
    metrics=_metrics(),
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name=v3_pro.BASE_BODY_NAME,
      distance=2.0,
      elevation=-10.0,
      azimuth=90.0,
    ),
    sim=SimulationCfg(
      check_overflow=True,
      contact_sensor_maxmatch=64,
      # V3 Pro: buffer sizes only, the physics is the same. The reference's sizes made
      # one iteration take 10 s instead of 2 s on an RTX 4060 Ti. A buffer that is too
      # small stops the training with an error (check_overflow), it never hides contacts.
      nconmax=32,  # shared by all robots, 11 used per robot
      nccdmax=16,  # shared by all robots
      njmax=300,  # per robot, about 80 used
      # Largest part: the trunk box, 0.38 m across at most. On the finest heightfield
      # (5 cm cells) that is 9 x 9 cells of 2 triangles, 162 in any pose.
      hfield_candidate_capacity=168,
      epa_horizon_capacity=128,
      mujoco=MujocoCfg(
        timestep=PHYSICS_TIMESTEP, iterations=10, ls_iterations=20, ccd_iterations=50
      ),
    ),
    decimation=4,  # 50 Hz
    episode_length_s=20.0,
  )
  if play:
    cfg.scene.num_envs = 48
    cfg.episode_length_s = int(1e9)
    cfg.scene.terrain.max_init_terrain_level = None
    cfg.curriculum = {}
    for name in ("push_robot", "motor_output"):
      cfg.events.pop(name)
    cfg.metrics.pop("command_progress_integral")
  return cfg
