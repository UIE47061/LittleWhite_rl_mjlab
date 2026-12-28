"""Evaluate the native V4 Flat checkpoint on held-out commands."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

import mjlab.tasks  # noqa: F401
from mjlab.asset_zoo.robots.little_white_v4.constants import FEET
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.tasks.velocity.config.little_white_v4 import TASK_ID

SAMPLES = 32
SPEEDS = {"stand": 0.0, "forward_04": 0.4, "forward_05": 0.5, "forward_06": 0.6}


def cycles(load):
  events = []
  delays = []
  for pair, (a, b) in enumerate(((1, 3), (0, 2))):
    first = np.flatnonzero(load[1:, a] & ~load[:-1, a]) + 1
    second = np.flatnonzero(load[1:, b] & ~load[:-1, b]) + 1
    i = j = 0
    while i < len(first) and j < len(second):
      delta = first[i] - second[j]
      if abs(delta) <= 3:
        tick = max(first[i], second[j])
        other = [id_ for id_ in range(4) if id_ not in (a, b)]
        window = load[tick : tick + 12]
        if (window[:, [a, b]].all(1) & ~window[:, other].any(1)).sum() >= 2:
          events.append((tick, pair))
          delays.append(abs(delta) * 0.02)
        i += 1
        j += 1
      elif delta < 0:
        i += 1
      else:
        j += 1
  order = [pair for _, pair in sorted(events)]
  return int(sum(a != b for a, b in zip(order, order[1:], strict=False)) // 2)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("checkpoint", type=Path)
  args = parser.parse_args()
  cfg = load_env_cfg(TASK_ID, play=True)
  cfg.scene.num_envs = SAMPLES * len(SPEEDS)
  cfg.commands["twist"].resampling_time_range = (100.0, 100.0)
  cfg.seed = 20121
  torch.set_num_threads(2)
  device = "cuda:0"
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device=device), clip_actions=1.0)
  try:
    raw = env.unwrapped
    sensor = raw.scene["feet_ground_contact"]
    assert tuple(p.rsplit("/", 1)[-1] for p in sensor.primary_names) == FEET
    runner = MjlabOnPolicyRunner(
      env, asdict(load_rl_cfg(TASK_ID)), str(args.checkpoint.parent), device
    )
    runner.load(str(args.checkpoint), map_location=device)
    policy = runner.get_inference_policy(device=device)
    target = torch.tensor(list(SPEEDS.values()), device=device).repeat_interleave(
      SAMPLES
    )
    env.reset()
    cmd = raw.command_manager.get_term("twist").command
    cmd[:, 0] = target
    raw.observation_manager.reset()
    raw.observation_manager.compute(update_history=True)
    data, contacts = [], []
    reset = torch.zeros_like(target, dtype=torch.bool)
    with torch.inference_mode():
      for tick in range(350):
        _, _, done, _ = env.step(policy(env.get_observations()))
        reset |= done.bool().reshape(-1)
        cmd[:, 0] = target
        if tick >= 150:
          robot = raw.scene["robot"].data
          speed = robot.root_link_lin_vel_b[:, :2]
          yaw = robot.root_link_ang_vel_b[:, 2].abs()
          data.append(torch.cat((speed, yaw[:, None]), 1))
          contacts.append(sensor.data.force[..., 2].abs() > 5.9)
    values = torch.stack(data).cpu().numpy()
    loaded = torch.stack(contacts).cpu().numpy()
    failed = reset.cpu().numpy()
    report = {"checkpoint": str(args.checkpoint), "seed": 20121, "cases": {}}
    for i, (name, command) in enumerate(SPEEDS.items()):
      cell = slice(i * SAMPLES, (i + 1) * SAMPLES)
      v = values[:, cell]
      error = np.linalg.norm(v[:, :, :2] - [command, 0.0], axis=2).mean(0)
      actual = v[:, :, 0].mean(0)
      good = (error <= 0.1) & (v[:, :, 2].mean(0) <= 0.2) & ~failed[cell]
      good &= (
        (actual >= 0.70 * command)
        if command
        else (np.linalg.norm(v[:, :, :2], axis=2).mean(0) <= 0.05)
      )
      gait = np.array([cycles(loaded[:, j]) for j in range(cell.start, cell.stop)])
      report["cases"][name] = {
        "tracking": int(good.sum()),
        "trot": int((good & (gait >= 4)).sum()) if command else None,
        "of": SAMPLES,
        "mean_vx_mps": float(actual.mean()),
        "resets": int(failed[cell].sum()),
        "mean_trot_cycles": float(gait.mean()),
      }
    output = args.checkpoint.parent / f"{args.checkpoint.stem}_flat_eval.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(output)
    print(json.dumps(report, indent=2))
  finally:
    env.close()


if __name__ == "__main__":
  main()
