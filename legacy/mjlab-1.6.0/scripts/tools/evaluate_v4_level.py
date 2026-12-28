"""Evaluate stationary height, locomotion and transitions under height limits."""

import json
import sys
from dataclasses import asdict
from pathlib import Path

import evaluate_little_white_v4_go2_flat as probe
import torch

from mjlab.tasks.velocity.config.little_white_v4.level import (
  configure,
  interpolate,
  limit_twist,
)

task = "Mjlab-Velocity-Go2-Tracking-Flat-Little-White-V4"
p = Path(sys.argv[1])
depth = int(sys.argv[2])
cases = [(f"height_{h}", h, (0.0, 0.0, 0.0)) for h in range(-depth, 3)]
cases.extend((label, 0, v) for label, v in probe.CASES)
cases.extend((f"forward_{v}", 0, (v, 0.0, 0.0)) for v in [1.2, 1.4, 1.6, 1.8, 2.0])
for h in [-depth, 2]:
  for label, v in [
    ("fast", (2.0, 0.0, 0.0)),
    ("mixed", (0.4, 0.2, 0.5)),
    ("reverse", (-1.0, 0.0, 0.0)),
  ]:
    cases.append((f"{label}_{h}", h, v))
cases.append(("transition", 0, (2.0, 0.0, 0.0)))
n = 32
cfg = probe.load_env_cfg(task, play=True)
configure(cfg, depth, 2, play=True)
cfg.seed = 20121
cfg.scene.num_envs = n * len(cases)
cfg.events = {k: cfg.events[k] for k in ("reset_base", "reset_robot_joints")}
env = probe.RslRlVecEnvWrapper(
  probe.ManagerBasedRlEnv(cfg, device="cuda:0"), clip_actions=None
)
runner = probe.MjlabOnPolicyRunner(
  env, asdict(probe.load_rl_cfg(task)), str(p.parent), "cuda:0"
)
runner.load(str(p), map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")
raw = env.unwrapped
env.reset()
term = raw.command_manager.get_term("twist")
term.goal[:] = torch.tensor(
  [h * 0.01 for _, h, _ in cases], device="cuda"
).repeat_interleave(n)
term.request[:] = torch.tensor(
  [v for _, _, v in cases], device="cuda"
).repeat_interleave(n, 0)
reset = torch.zeros(cfg.scene.num_envs, dtype=torch.bool, device="cuda")
series = []
with torch.inference_mode():
  for i in range(600):
    if i == 130:
      term.goal[-n:] = -depth * 0.01
    if i == 330:
      term.goal[-n:] = 0.02
    if i == 480:
      term.goal[-n:] = 0
      term.request[-n:] = 0
    reset |= env.step(policy(env.get_observations()))[2].bool().flatten()
    data = raw.scene["robot"].data
    z = data.root_link_pos_w[:, 2] - raw.scene.env_origins[:, 2]
    g = data.projected_gravity_b
    force = raw.scene["feet_ground_contact"].data.force[..., 2].abs()
    limit = limit_twist(term.command, interpolate(term.offset, term.table))
    series.append(
      torch.cat(
        (
          z[:, None],
          term.offset[:, None],
          g[:, :2],
          force,
          probe.measure(raw),
          term.command,
          (term.command - limit).abs(),
        ),
        1,
      )
    )
  a = torch.stack(series)
  assert a[:, :, 14:].abs().max() < 1e-4
  report = {}
  for j, (label, _h, cmd) in enumerate(cases):
    ids = slice(j * n, (j + 1) * n)
    x = a[-200:, ids]
    v = x[:, :, 8:11]
    ref = x[:, :, 11:14]
    err = (v - ref).abs()
    success = (
      (err[:, :, :2].norm(dim=2).mean(0) <= 0.1)
      & (err[:, :, 2].mean(0) <= 0.2)
      & ~reset[ids]
    )
    if cmd[:2] == (0.0, 0.0):
      success &= v[:, :, :2].norm(dim=2).mean(0) <= 0.05
    else:
      success &= (v[:, :, :2] * ref[:, :, :2]).sum(2).mean(0) >= 0.7 * ref[
        :, :, :2
      ].square().sum(2).mean(0)
    if cmd[2]:
      success &= (v[:, :, 2] * ref[:, :, 2]).mean(0) >= 0.7 * ref[
        :, :, 2
      ].square().mean(0)
    report[label] = dict(
      resets=int(reset[ids].sum()),
      velocity_passes=int(success.sum()),
      measured=v.mean((0, 1)).tolist(),
      command=ref.mean((0, 1)).tolist(),
      height_mae_mm=float((x[:, :, 0] - 0.3055 - x[:, :, 1]).abs().mean() * 1000),
      pitch_roll_abs_deg=torch.rad2deg(x[:, :, 2:4].abs().clamp_max(1).asin())
      .mean((0, 1))
      .tolist(),
      pitch_sine=float(x[:, :, 2].mean()),
      four_contact=float((x[:, :, 4:8] > 5.9).all(2).float().mean()),
      load_n=x[:, :, 4:8].mean((0, 1)).tolist(),
    )
  mismatch = 301.7 * abs(
    report[f"height_{-depth}"]["pitch_sine"] - report["height_2"]["pitch_sine"]
  )
  result = dict(
    checkpoint=str(p), front_rear_travel_difference_mm=mismatch, samples=n, cases=report
  )
  p.with_suffix(".level.json").write_text(json.dumps(result, indent=2))
  print("completed", p, mismatch)
env.close()
