"""Little White V4: the model loads, and its four tasks are listed and can be built."""

import mujoco
import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import list_tasks, load_env_cfg

from littlewhite_rl.robots.little_white_v4 import FEET, build_spec

TASKS = [f"Mjlab-Velocity-{name}Flat-Little-White-V4" for name in
         ("", "Go2-", "Go2-Motor-", "Go2-Tracking-")]  # fmt: skip


def test_model():
  model = build_spec().compile()
  joints = [model.joint(i) for i in range(model.njnt)]
  assert sum(j.type[0] == mujoco.mjtJoint.mjJNT_HINGE for j in joints) == 12
  for foot in FEET:
    assert model.body(foot).id > 0


@pytest.mark.parametrize("task", TASKS)
def test_task(task):
  assert task in list_tasks()
  cfg = load_env_cfg(task)
  cfg.scene.num_envs = 4
  env = ManagerBasedRlEnv(cfg, device="cpu")
  try:
    env.reset()
    for _ in range(5):
      obs, reward, *_ = env.step(torch.zeros(4, 12))
    assert obs["actor"].shape == (4, 47)
    assert torch.isfinite(obs["actor"]).all() and torch.isfinite(reward).all()
  finally:
    env.close()
