"""How a checkpoint walks: step rate, foot lift, body tilt, tracking, falls.

  python scripts/measure_gait.py <model_XXXX.pt>
  python scripts/measure_gait.py <model_XXXX.pt> --terrain stairs_up --level 5

It runs on the CPU, so it can be used while a training has the GPU. Randomized motors,
friction, mass and delay stay on; pushes are off. Each command runs for 7 s after 3 s
of settling. This is a quick look, not a test before the real robot.
"""

import argparse
from dataclasses import asdict

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.velocity.config.little_white_v3_pro import TASK_ID

COMMANDS = (  # forward m/s, left m/s, turn rad/s
  (0.3, 0.0, 0.0),
  (0.5, 0.0, 0.0),
  (0.8, 0.0, 0.0),
  (-0.5, 0.0, 0.0),
  (0.0, 0.3, 0.0),
  (0.0, 0.0, 0.8),
  (0.0, 0.0, 0.0),
)
SETTLE, MEASURE = 150, 350  # control steps of 20 ms


def build(args):
  cfg, agent = load_env_cfg(TASK_ID), load_rl_cfg(TASK_ID)
  cfg.scene.num_envs = len(COMMANDS) * args.robots
  cfg.episode_length_s = 1e9
  cfg.curriculum = {}
  cfg.metrics.pop("command_progress_integral")
  cfg.events.pop("push_robot")
  for name, terrain in cfg.scene.terrain.terrain_generator.sub_terrains.items():
    terrain.proportion = float(name == args.terrain)
  raw = ManagerBasedRlEnv(cfg, device=args.device)
  env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
  runner = load_runner_cls(TASK_ID)(env, asdict(agent), device=args.device)
  runner.load(
    args.checkpoint, load_cfg={"actor": True}, strict=True, map_location=args.device
  )
  terrain = raw.scene.terrain
  terrain.terrain_levels[:] = args.level
  terrain.env_origins[:] = terrain.terrain_origins[args.level, terrain.terrain_types]
  raw.reset()
  return raw, env, runner.get_inference_policy(device=args.device)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("checkpoint")
  parser.add_argument("--terrain", default="flat")
  parser.add_argument("--level", type=int, default=0, help="0 to 9")
  parser.add_argument("--robots", type=int, default=16, help="per command")
  parser.add_argument("--device", default="cpu")
  args = parser.parse_args()
  raw, env, policy = build(args)

  n = raw.num_envs
  command = torch.tensor(COMMANDS, device=args.device).repeat_interleave(args.robots, 0)
  twist = raw.command_manager.get_term("twist")
  robot = raw.scene["robot"].data
  contact = raw.scene["feet_ground_contact"]
  height = raw.scene["foot_height_scan"]

  def hold_command():
    twist.vel_command_b[:] = command
    twist.time_left[:] = 1e6

  names = ("landings", "swing", "lift", "speed", "turn", "wobble", "falls")
  total = {name: torch.zeros(n, device=args.device) for name in names}
  tilt = torch.zeros(n, device=args.device)
  peak = torch.zeros(n, 4, device=args.device)
  hold_command()
  for step in range(SETTLE + MEASURE):
    with torch.inference_mode():
      action = policy(env.get_observations())
    _, _, done, _ = env.step(action)
    hold_command()
    total["falls"] += done
    if step < SETTLE:
      continue
    on_ground = contact.data.found.view(n, 4) > 0
    landed = contact.compute_first_contact(dt=raw.step_dt).view(n, 4)
    peak = torch.where(on_ground, peak, peak.maximum(height.data.heights.view(n, 4)))
    total["landings"] += landed.sum(1)
    total["swing"] += (contact.data.last_air_time.view(n, 4) * landed).sum(1)
    total["lift"] += (peak * landed).sum(1)
    peak = torch.where(landed, 0.0, peak)
    velocity, spin = robot.root_link_lin_vel_b, robot.root_link_ang_vel_b
    total["speed"] += (velocity[:, :2] - command[:, :2]).norm(dim=1)
    total["turn"] += (spin[:, 2] - command[:, 2]).abs()
    total["wobble"] += spin[:, :2].norm(dim=1)
    up = -robot.projected_gravity_b[:, 2]
    tilt = tilt.maximum(torch.rad2deg(torch.acos(up.clamp(-1.0, 1.0))))

  print(f"\n{args.checkpoint}\n{args.terrain}, level {args.level}")
  print(
    f"{'command':<18}{'steps/s':>9}{'swing s':>9}{'lift cm':>9}{'speed err':>11}"
    f"{'turn err':>10}{'wobble':>8}{'max tilt':>10}{'falls':>7}"
  )
  for i, case in enumerate(COMMANDS):
    rows = slice(i * args.robots, (i + 1) * args.robots)
    mean = {name: value[rows].mean().item() for name, value in total.items()}
    landings = max(mean["landings"], 1e-6)
    print(
      f"{str(case):<18}{landings / 4 / (MEASURE * raw.step_dt):>9.1f}"
      f"{mean['swing'] / landings:>9.3f}{100 * mean['lift'] / landings:>9.1f}"
      f"{mean['speed'] / MEASURE:>11.2f}{mean['turn'] / MEASURE:>10.2f}"
      f"{mean['wobble'] / MEASURE:>8.2f}{tilt[rows].max().item():>10.1f}"
      f"{int(total['falls'][rows].sum()):>7}"
    )
  print("steps/s: of each foot; tilt in degrees against gravity, slopes included")
  env.close()


if __name__ == "__main__":
  main()
