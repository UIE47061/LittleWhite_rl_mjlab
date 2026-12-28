"""The task equals the reference task except for the differences listed here.

Each entry is a path in the configuration; docs/differences.md says why.
"""

import pytest
from config_diff import flatten
from mjlab.tasks.velocity.config.big_reddog_plus.env_cfg_robogauge import (
  big_reddog_plus_robogauge_env_cfg,
)
from mjlab.tasks.velocity.config.big_reddog_plus.rl_cfg_robogauge import (
  big_reddog_plus_robogauge_runner_cfg,
)

from littlewhite_rl.tasks.robogauge_v3_pro.env_cfg import v3_pro_robogauge_env_cfg
from littlewhite_rl.tasks.robogauge_v3_pro.rl_cfg import v3_pro_robogauge_runner_cfg

ROBOT = (
  "/scene/entities/robot/",
  "/scene/sensors/undesired_leg_ground_contact/primary/pattern",  # link names
  "/events/randomize_link_mass/params/asset_cfg/body_names",  # link names
  "/viewer/distance",
)
COMMANDS = (
  "/commands/twist/ranges/lin_vel_x",
  "/commands/twist/ranges/lin_vel_y",
  "/commands/twist/rel_standing_envs",
  "/commands/twist/resampling_time_range",
  "/curriculum/command_levels/params/increment",
  "/curriculum/command_levels/params/initial_ratio",
)
RESUME = ("/curriculum/command_levels/func", "/curriculum/terrain_levels/func")
RANDOMIZATION = (
  "/events/actuator_gains",
  "/events/motor_strength",
  "/events/motor_output",
  "/events/add_base_mass/params/ranges",
  "/events/base_com/params/ranges",
  "/events/encoder_bias/params",
  "/events/calf_encoder_bias",
  "/events/foot_friction/params",
  "/events/joint_armature",
  "/events/joint_friction",
  "/events/push_robot",
  "/curriculum/push_robot",
)
NOISE = tuple(
  f"/observations/{group}/terms/{term}/noise/"
  for group in ("actor", "critic")
  for term in ("base_ang_vel", "projected_gravity", "joint_pos")
)
SIZE = (
  "/rewards/base_height/params/target_height",
  "/rewards/feet_clearance/params/target_height",
  "/rewards/feet_tangential_contact_force/params/force_scale",
  "/rewards/joint_torques_l2/weight",
  "/rewards/touchdown_impact/params/force_scale",
  "/rewards/touchdown_impact/params/force_threshold",
  "/rewards/touchdown_tangential_impact/params/force_scale",
)
BUFFERS = (
  "/sim/hfield_candidate_capacity",
  "/sim/nccdmax",
  "/sim/nconmax",
  "/sim/njmax",
)
EXPECTED = (*ROBOT, *COMMANDS, *RESUME, *RANDOMIZATION, *NOISE, *SIZE, *BUFFERS)


def _differences(own, reference) -> list[str]:
  own, reference = flatten(own), flatten(reference)
  missing = object()
  return [
    path
    for path in sorted(own.keys() | reference.keys())
    if own.get(path, missing) != reference.get(path, missing)
  ]


@pytest.mark.parametrize("play", (False, True))
def test_environment(play):
  paths = _differences(
    v3_pro_robogauge_env_cfg(play=play), big_reddog_plus_robogauge_env_cfg(play=play)
  )
  assert [p for p in paths if not p.startswith(EXPECTED)] == []
  if not play:
    assert [e for e in EXPECTED if not any(p.startswith(e) for p in paths)] == []


def test_learning_settings():
  paths = _differences(
    v3_pro_robogauge_runner_cfg(), big_reddog_plus_robogauge_runner_cfg()
  )
  assert paths == ["/experiment_name", "/upload_model"]
