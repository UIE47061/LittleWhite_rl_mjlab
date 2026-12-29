"""A small copy of the environment on the CPU: sizes, stepping, pause and resume."""

import pytest
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.velocity.config.little_white_v3_pro.env_cfg import (
  v3_pro_robogauge_env_cfg,
)


@pytest.fixture(scope="module")
def env():
  cfg = v3_pro_robogauge_env_cfg()
  cfg.scene.num_envs = 28
  built = ManagerBasedRlEnv(cfg, device="cpu")
  built.reset()
  yield built
  built.close()


def test_observation_sizes(env):
  obs = env.observation_manager.compute()
  assert obs["actor"].shape == (28, 45 * 5)
  assert obs["critic"].shape == (28, 45 + 3 + 17 * 11 + 3 * 12)
  assert obs["cts_role"].mean().item() == pytest.approx(0.75)


def test_steps_stay_finite(env):
  torch.manual_seed(0)
  for _ in range(20):
    obs, reward, *_ = env.step(torch.randn(28, 12))
    assert torch.isfinite(reward).all()
    assert all(torch.isfinite(group).all() for group in obs.values())


def test_a_checkpoint_keeps_terrain_and_command_levels(env):
  terrain = env.scene.terrain
  ranges = env.command_manager.get_term("twist").cfg.ranges
  assert ranges.lin_vel_x == pytest.approx((-0.5, 0.5))
  terrain.terrain_levels[:] = torch.arange(28) % 10
  ranges.lin_vel_x = (-0.7, 0.7)
  saved = env.curriculum_manager.state_dict()

  levels = terrain.terrain_levels.clone()
  terrain.terrain_levels[:] = 0
  ranges.lin_vel_x = (-0.5, 0.5)
  env.curriculum_manager.load_state_dict(saved)
  assert torch.equal(terrain.terrain_levels, levels)
  assert ranges.lin_vel_x == (-0.7, 0.7)
  expected = terrain.terrain_origins[levels, terrain.terrain_types]
  assert torch.equal(terrain.env_origins, expected)
