"""The get-up tasks: start poses, observation sizes, stages and the reward for rolling."""

import numpy as np
import pytest
import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.recovery import mdp
from mjlab.tasks.recovery.mdp.fallen_poses import QPOS, TILT
from mjlab.tasks.recovery.mdp.rewards import RESET_TERM
from mjlab.tasks.registry import load_env_cfg

TASKS = ("Mjlab-Recovery-LittleWhite-V3-Pro", "Mjlab-Recovery-LittleWhite-V4")
POSES = 4


@pytest.fixture(scope="module", params=TASKS)
def env(request):
  cfg = load_env_cfg(request.param)
  cfg.scene.num_envs = 16
  cfg.events[RESET_TERM].params["poses_per_kind"] = POSES
  built = ManagerBasedRlEnv(cfg, device="cpu")
  built.reset()
  yield built
  built.close()


def start(env):
  return env.event_manager.get_term_cfg(RESET_TERM).func


def test_sizes_and_finite_steps(env):
  torch.manual_seed(0)
  for _ in range(20):
    obs, reward, *_ = env.step(torch.randn(16, 12))
    assert obs["actor"].shape == (16, 48)
    assert obs["critic"].shape == (16, 75)
    assert torch.isfinite(obs["actor"]).all() and torch.isfinite(reward).all()


def test_poses_fit_their_name(env):
  bank = start(env).bank.numpy()
  tilt = {name: bank[k, :, TILT] for k, name in enumerate(start(env).kinds)}
  assert (tilt["stand"] < 3).all()
  assert (tilt["prone"] < 22).all()
  assert (np.abs(tilt["left"] - 90) < 31).all()
  assert (tilt["back"] > 145).all()


def test_robots_start_in_the_drawn_pose(env):
  env.reset()
  term, data = start(env), env.scene["robot"].data
  bank = term.bank[term.kind][..., QPOS]
  same = (bank[:, :, 7:] - data.joint_pos[:, None]).abs().amax(-1) < 1e-4
  assert same.any(1).all()
  up = -data.projected_gravity_b[:, 2]
  assert torch.allclose(up, term.start_cos, atol=1e-3)


def test_later_stages_draw_harder_poses(env):
  term, params = start(env), env.event_manager.get_term_cfg(RESET_TERM).params
  counter, ids = env.common_step_counter, torch.arange(16)
  try:
    for stage in params["stages"]:
      env.common_step_counter = stage["step"]
      allowed = {name for name, share in stage["mix"].items() if share}
      for _ in range(5):
        term(env, ids, **params)
        assert {term.kinds[k] for k in term.kind.tolist()} <= allowed
  finally:
    env.common_step_counter = counter


def test_rolling_over_pays_once(env):
  env.reset()
  term, robot = start(env), env.scene["robot"]
  progress = mdp.roll_progress(None, env)
  params = {"start_below": 0.0, "stop_at": 0.45, "gain": 10.0, "rocking": 0.0}

  def reward_at(degrees):
    pose = torch.zeros(16, 7)
    pose[:, 2] = 1.0
    half = torch.deg2rad(torch.tensor(degrees / 2))
    pose[:, 3], pose[:, 4] = torch.cos(half), torch.sin(half)
    robot.write_root_link_pose_to_sim(pose)
    env.sim.forward()
    return progress(env, crossing=100.0, **params)

  term.start_cos[:] = -1.0
  progress.reset()
  assert (reward_at(170.0) < 1.0).all()
  assert (reward_at(80.0) > 100.0).all()  # past 90 degrees
  reward_at(170.0)
  assert (reward_at(80.0) < 3.0).all()  # the second time does not count
