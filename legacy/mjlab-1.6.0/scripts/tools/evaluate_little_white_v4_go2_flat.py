"""Independent held-out command probes and a synchronized V4 replay."""

import json
import os
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import torch
from evaluate_little_white_v4_flat import cycles

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

TASK = "Mjlab-Velocity-Go2-Flat-Little-White-V4"
FORWARD = [(f"Forward {v:.1f}", (v, 0.0, 0.0)) for v in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)]
MANEUVERS = [
  ("Left strafe", (0.0, 0.2, 0.0)),
  ("Right strafe", (0.0, -0.2, 0.0)),
  ("Turn left", (0.0, 0.0, 0.5)),
  ("Turn right", (0.0, 0.0, -0.5)),
  ("Forward + left", (0.4, 0.2, 0.0)),
  ("Forward + turn", (0.4, 0.0, 0.5)),
]
CASES = FORWARD + [("Reverse", (-0.3, 0.0, 0.0))] + MANEUVERS
torch.set_num_threads(2)


def setup(n, seed, checkpoint, clip_actions=1.0, height=False):
  cfg = load_env_cfg(TASK, play=True)
  if height:
    from mjlab.tasks.velocity.config.little_white_v4.height import configure
    configure(cfg,play=True)
  cfg.seed = seed
  cfg.scene.num_envs = n
  cfg.commands["twist"].resampling_time_range = (100.0, 100.0)
  cfg.commands["twist"].heading_command = False
  cfg.commands["twist"].ranges.heading = None
  cfg.commands["twist"].rel_standing_envs = 0.0
  cfg.events = {name: cfg.events[name] for name in ("reset_base", "reset_robot_joints")}
  env = RslRlVecEnvWrapper(
    ManagerBasedRlEnv(cfg, device="cuda:0"), clip_actions=clip_actions
  )
  runner = MjlabOnPolicyRunner(
    env, asdict(load_rl_cfg(TASK)), str(checkpoint.parent), "cuda:0"
  )
  runner.load(str(checkpoint), map_location="cuda:0")
  return env, runner.get_inference_policy(device="cuda:0")


def reset(env, targets):
  env.reset()
  raw = env.unwrapped
  term = raw.command_manager.get_term("twist")
  term.command[:] = targets
  raw.observation_manager.reset()
  raw.observation_manager.compute(update_history=True)
  return term.command


def measure(raw):
  state = raw.scene["robot"].data
  return torch.cat(
    (state.root_link_lin_vel_b[:, :2], state.root_link_ang_vel_w[:, 2:3]), 1
  )


def evaluate(checkpoint, clip_actions=1.0):
  samples = 32
  env, policy = setup(
    len(CASES) * samples, 20121, checkpoint, clip_actions=clip_actions
  )
  try:
    target = torch.tensor([v for _, v in CASES], device="cuda:0").repeat_interleave(
      samples, dim=0
    )
    command = reset(env, target)
    resets = torch.zeros(len(target), device="cuda:0", dtype=torch.bool)
    series, raw_actions, contacts = [], [], []
    loads = []
    raw = env.unwrapped
    robot = raw.scene["robot"]
    limits = torch.tensor([23.5, 23.5, 45.0] * 4, device="cuda:0")
    saturation = torch.zeros(len(target), 12, device="cuda:0")
    if TASK != "Mjlab-Velocity-Go2-Flat-Little-White-V4":
      assert [n.split("_")[1] for n in robot.joint_names] == [
        "hip",
        "thigh",
        "calf",
      ] * 4
      step = raw.sim.step

      def sample_step(*args, **kwargs):
        step(*args, **kwargs)
        if tick >= 150:
          saturation.add_(robot.data.qfrc_actuator.abs() >= limits - 0.01)

      raw.sim.step = sample_step
    with torch.inference_mode():
      for tick in range(350):
        action = policy(env.get_observations())
        _, _, done, _ = env.step(action)
        resets |= done.bool().reshape(-1)
        command[:] = target
        if tick >= 150:
          series.append(measure(env.unwrapped))
          raw_actions.append(action.clone())
          feet = env.unwrapped.scene["feet_ground_contact"].data
          loads.append(feet.force[..., 2].abs().clone())
          contacts.append(feet.current_contact_time > 0)
    velocity = torch.stack(series).cpu().numpy()
    reset_mask = resets.cpu().numpy()
    over_one = (torch.stack(raw_actions).abs() >= 1).float().mean((0, 2)).cpu().numpy()
    contact_rate = torch.stack(contacts).float().mean((0, 2)).cpu().numpy()
    force = torch.stack(loads).cpu().numpy()
    loaded = force > 5.9
    torque_fraction = saturation.cpu().numpy() / (len(series) * raw.cfg.decimation)
    scores = {}
    for index, (label, cmd) in enumerate(CASES):
      ids = slice(index * samples, (index + 1) * samples)
      v = velocity[:, ids, :]
      ref = np.array(cmd)
      planar = np.linalg.norm(v[:, :, :2] - ref[:2], axis=2).mean(0)
      yaw = np.abs(v[:, :, 2] - ref[2]).mean(0)
      success = (planar <= 0.1) & (yaw <= 0.2) & ~reset_mask[ids]
      if np.linalg.norm(ref[:2]) > 0:
        success &= (v[:, :, :2] @ ref[:2]).mean(0) >= 0.7 * np.dot(ref[:2], ref[:2])
      else:
        success &= np.linalg.norm(v[:, :, :2], axis=2).mean(0) <= 0.05
      if ref[2]:
        success &= v[:, :, 2].mean(0) * ref[2] >= 0.7 * ref[2] ** 2
      scores[label] = {
        "command": cmd,
        "mean_vertical_load_n": force[:, ids].mean((0, 1)).tolist(),
        "trot_cycles": [int(cycles(loaded[:, j])) for j in range(ids.start, ids.stop)],
        "actual_mean": v.mean(axis=(0, 1)).tolist(),
        "action_at_or_above_one": float(over_one[ids].mean()),
        "foot_contact_rate": float(contact_rate[ids].mean()),
        "passes": int(success.sum()),
        "samples": samples,
        "resets": int(reset_mask[ids].sum()),
      }
      if TASK != "Mjlab-Velocity-Go2-Flat-Little-White-V4":
        scores[label]["torque_limit_fraction"] = torque_fraction[ids].mean(0).tolist()
    return scores
  finally:
    env.close()


if __name__ == "__main__":
  import argparse

  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("checkpoint", type=Path)
  parser.add_argument("--no-action-clip", action="store_true")
  parser.add_argument("--output", type=Path)
  parser.add_argument("--motor-task", choices=("Motor", "Tracking"))
  parser.add_argument("--high-speed", action="store_true")
  args = parser.parse_args()
  if args.high_speed:
    CASES.extend((f"Forward {v:.1f}", (v, 0.0, 0.0)) for v in (1.2, 1.4, 1.6, 1.8, 2.0))
  if args.motor_task:
    TASK = f"Mjlab-Velocity-Go2-{args.motor_task}-Flat-Little-White-V4"
    args.no_action_clip = True
  checkpoint = args.checkpoint
  clip_actions = None if args.no_action_clip else 1.0
  report = {
    "task": TASK,
    "checkpoint": str(checkpoint),
    "seed": 20121,
    "clip_actions": clip_actions,
    "cases": evaluate(checkpoint, clip_actions),
  }
  output = args.output or checkpoint.with_name(checkpoint.stem + "_commands.json")
  output.write_text(json.dumps(report, indent=2) + "\n")
  print(output)
  print(json.dumps(report, indent=2))
