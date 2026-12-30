"""The steep task: the terrain has the angles it claims, and only the steep columns change."""

import math

import mujoco
import numpy as np
import pytest
import torch
from rsl_rl.modules.distribution import BetaDistribution

from mjlab.asset_zoo.robots import little_white_v3_pro as v3_pro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl.distributions import CalmStepsBetaDistribution
from mjlab.tasks.velocity.config.little_white_v3_pro.steep_env_cfg import (
  STEEP_FRICTION,
  v3_pro_steep_env_cfg,
)
from mjlab.tasks.velocity.config.little_white_v3_pro.steep_terms import (
  belly_close_to_stairs,
  crossed_the_face,
  on_column,
  on_steep,
  start_on_the_face,
  steep_angle,
)
from mjlab.terrains.robogauge import ROBOGAUGE_TERRAIN_NAMES
from mjlab.terrains.steep import PLATFORM_WIDTH, steep_degrees, steep_stair_heights

ROBOTS = 60


@pytest.fixture(scope="module")
def env():
  torch.manual_seed(0)
  cfg = v3_pro_steep_env_cfg()
  cfg.scene.num_envs = ROBOTS
  built = ManagerBasedRlEnv(cfg, device="cpu")
  built.reset()
  yield built
  built.close()


def ground(env, x, y):
  model, data = env.sim.mj_model, env.sim.mj_data
  mujoco.mj_forward(model, data)
  hit = np.zeros(1, dtype=np.int32)
  only_terrain = [1, 0, 0, 0, 0, 0]
  down = [0, 0, -1.0]
  return 9.0 - mujoco.mj_ray(model, data, [x, y, 9.0], down, only_terrain, 1, -1, hit)


@pytest.mark.parametrize("name, sign", [("steep_up", 1), ("steep_down", -1)])
@pytest.mark.parametrize("level", [0, 8, 9])
def test_faces_have_the_angle_of_their_level(env, name, sign, level):
  terrain = env.scene.terrain
  column = list(terrain.cfg.terrain_generator.sub_terrains).index(name)
  x, y, z = terrain.terrain_origins[level, column].tolist()
  assert ground(env, x, y) == pytest.approx(z, abs=0.01)
  faces = ((1, 0), (-1, 0), (0, 1), (0, -1)) if sign > 0 else ((1, 0), (-1, 0))
  for dx, dy in faces:
    side = 0.7  # away from the middle line, too
    near, far = (
      ground(env, x + d * dx + side * dy, y + d * dy + side * dx) for d in (2.05, 4.05)
    )
    angle = math.degrees(math.atan2(far - near, 2.0))
    assert angle == pytest.approx(sign * steep_degrees(name)[level], abs=0.1)
    assert ground(env, x + 5.5 * dx, y + 5.5 * dy) == pytest.approx(0.0, abs=1e-3)


def test_the_goal_is_inside_the_levels():
  assert steep_degrees("steep_up")[-1] == pytest.approx(48.0)
  assert steep_degrees("steep_up")[-2] == pytest.approx(44.7, abs=0.1)
  assert steep_stair_heights()[-1] == pytest.approx(0.22)
  assert steep_stair_heights()[-2] == pytest.approx(0.20, abs=0.002)


def test_only_steep_columns_get_high_friction_and_wider_limits(env):
  steep = on_steep(env)
  feet = [env.sim.mj_model.geom(f"robot/{n}").id for n in v3_pro.FOOT_GEOM_NAMES]
  friction = env.sim.model.geom_friction[:, feet, 0]
  assert friction[steep].min() >= STEEP_FRICTION[0]
  assert friction[~steep].max() <= 1.2
  assert (friction == friction[:, :1]).all()
  assert (steep_angle(env)[~steep] == 0).all()
  assert (steep_angle(env)[steep] > 0.2).all()


def test_steep_robots_are_sent_straight_at_a_face(env):
  steep = on_steep(env)
  for _ in range(20):
    _, reward, *_ = env.step(0.1 * torch.randn(ROBOTS, 12))
    assert torch.isfinite(reward).all()
  command = env.command_manager.get_command("twist")
  assert (command[steep, 1] == 0).all()
  assert command[steep, 0].abs().max() <= 0.45
  # At the bottom of the pit nobody is told to climb backwards.
  height = env.scene["robot"].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  low = on_column(env, "steep_up") & (height < 0.4)
  assert low.any() and (command[low, 0] >= 0).all()


def test_levels_of_other_terrains_are_not_taken_over(env):
  terrain, manager = env.scene.terrain, env.curriculum_manager
  saved = manager.state_dict()
  before = terrain.terrain_levels.clone()
  old = {**saved, "terrain_levels": {"levels": torch.zeros(ROBOTS, dtype=torch.long)}}
  manager.load_state_dict(old)  # from before the terrain names were saved
  assert torch.equal(terrain.terrain_levels, before)
  old["terrain_levels"]["terrains"] = ROBOGAUGE_TERRAIN_NAMES
  manager.load_state_dict(old)
  assert torch.equal(terrain.terrain_levels, before)
  manager.load_state_dict(saved)
  assert torch.equal(terrain.terrain_levels, before)


def test_robots_that_start_on_a_face_stand_on_it(env):
  """Feet just above the face, body along it, and time enough for a policy to react."""
  cfg = env.cfg.events["start_on_the_face"].params["asset_cfg"]
  terrain, robot = env.scene.terrain, env.scene["robot"]
  terrain.terrain_levels[:] = 8  # 44.7 degrees up, 41.3 down
  terrain.env_origins[:] = terrain.terrain_origins[8, terrain.terrain_types]
  start_on_the_face(env, None, 1.0, (1.6, 4.0), cfg)
  env.sim.forward()
  steep, angle = on_steep(env), steep_angle(env)
  feet, _ = robot.find_geoms(v3_pro.FOOT_GEOM_NAMES, preserve_order=True)

  def above_face():
    offset = robot.data.geom_pos_w[:, feet] - env.scene.env_origins[:, None]
    is_up = on_column(env, "steep_up")[:, None]
    x, y = offset[..., 0].abs(), offset[..., 1].abs()
    out = torch.where(is_up, torch.maximum(x, y), x) - 0.5 * PLATFORM_WIDTH
    up = torch.where(is_up, 1.0, -1.0)
    drop = offset[..., 2] - up * out * torch.tan(angle)[:, None]
    return (drop * torch.cos(angle)[:, None])[steep] - 0.022  # radius of the foot

  assert above_face().min() > 0.0
  assert above_face().max() < 0.03
  gravity = robot.data.projected_gravity_b[steep, 2]
  assert torch.allclose(-gravity, torch.cos(angle[steep]), atol=0.01)

  home = robot.data.default_joint_pos[:, cfg.joint_ids]
  hold = (robot.data.joint_pos[:, cfg.joint_ids] - home) / v3_pro.ACTION_SCALE
  fell = torch.zeros(ROBOTS, dtype=torch.bool)
  for _ in range(10):
    env.step(hold)
    fell |= env.termination_manager.terminated
  assert not fell[steep].any()


def test_belly_close_to_stairs(env):
  robot, terrain = env.scene["robot"], env.scene.terrain
  stairs = on_column(env, "stairs_up") | on_column(env, "stairs_down")
  names = list(terrain.cfg.terrain_generator.sub_terrains)
  up = terrain.terrain_types == names.index("stairs_up")
  heights = torch.tensor(steep_stair_heights())[terrain.terrain_levels]

  def close(x, height):
    pose = torch.zeros(ROBOTS, 7)
    pose[:, 3] = 1.0
    pose[:, :3] = env.scene.env_origins + torch.tensor([x, 0.0, height])
    robot.write_root_link_pose_to_sim(pose)
    env.sim.forward()
    env.scene.update(env.physics_dt)
    env.sim.sense()
    return belly_close_to_stairs(env, "belly_scan", 0.05, 0.04)

  assert (close(0.0, 0.26) == 0.0).all()  # nothing near on the flat start
  assert torch.allclose(close(0.0, 0.07)[stairs], torch.tensor(0.5), atol=0.01)
  assert (close(0.0, 0.07)[~stairs] == 0.0).all()
  # Belly 21 cm up, its front edge just before the first step up.
  x, y, z = env.scene.env_origins[up][0].tolist()
  step = next(d for d in np.arange(0.0, 3.0, 0.01) if ground(env, x + d, y) > z + 0.02)
  expected = (1.0 - (0.21 - heights) / 0.04).clamp(0.0, 1.0)
  assert (expected[up] > 0.0).any()
  assert torch.allclose(close(step - 0.15, 0.26)[up], expected[up], atol=0.02)
  assert (close(step - 0.25, 0.26)[up] == 0.0).all()


def test_crossing_the_face_counts_as_a_success(env):
  robot, steep = env.scene["robot"], on_steep(env)
  pose = torch.cat((robot.data.root_link_pos_w, robot.data.root_link_quat_w), dim=1)
  pose[:, :3] = env.scene.env_origins + torch.tensor([5.6, 0.3, 0.0])
  robot.write_root_link_pose_to_sim(pose)
  env.sim.forward()
  crossed = crossed_the_face(env, 5.5)
  assert crossed[steep].all() and not crossed[~steep].any()
  assert env.cfg.terminations["crossed_the_face"].time_out


def test_calm_steps_play_the_mean_and_teach_nothing():
  policy, plain = (
    kind(3, action_range=(-3.0, 3.0))
    for kind in (CalmStepsBetaDistribution, BetaDistribution)
  )
  policy.calm = torch.tensor([[True], [False]])
  before = 2.0 + torch.randn(2, 2, 3).abs()  # above the floor
  after = (before + 0.3).requires_grad_()
  policy.update(before)
  actions, old = policy.sample(), policy.params
  old_log_prob = policy.log_prob(actions)
  assert torch.allclose(actions[0], plain.deterministic_output(before)[0])
  assert not torch.allclose(actions[1], plain.deterministic_output(before)[1])

  policy.update(after)
  plain.update(after)
  ratio = (policy.log_prob(actions) - old_log_prob).exp()
  assert ratio[0] == 1.0 and ratio[1] != 1.0
  assert policy.kl_divergence(old, policy.params)[0] == 0.0
  assert torch.allclose(policy.log_prob(actions)[1], plain.log_prob(actions)[1])
  (ratio.sum() + policy.entropy.sum()).backward()
  assert (after.grad[0] == 0.0).all() and (after.grad[1] != 0.0).any()


def test_share_of_calm_steps(env):
  share = torch.stack(
    [env.observation_manager.compute_group("calm_steps").mean() for _ in range(3000)]
  ).mean()
  assert share == pytest.approx(0.4 * 0.96, abs=0.06)


def test_outputs_in_the_dead_end_are_pulled_back():
  policy = CalmStepsBetaDistribution(3, action_range=(-3.0, 3.0))
  output = torch.tensor([[-1700.0, 5.0, 5.0], [5.0, 5.0, 5.0]]).repeat(4, 1, 1)
  output.requires_grad_()
  hidden = output * 1.0  # like the output of a network, not a leaf
  policy.update(hidden)
  (0.0 * policy.log_prob(torch.zeros(4, 3))).mean().backward()
  assert output.grad is not None
  assert torch.allclose(output.grad[:, 0, 0], torch.tensor(-policy.pull / 4))
  output.grad[:, 0, 0] = 0.0
  assert (output.grad == 0.0).all()
