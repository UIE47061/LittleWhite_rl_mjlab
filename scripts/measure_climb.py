"""How many robots get over a steep face or a flight of stairs, and how the others fail.

  python scripts/measure_climb.py <model_XXXX.pt> face_up 45
  python scripts/measure_climb.py <model_XXXX.pt> stairs_down 0.20 --friction 0.8 --speed 0.4

Slopes are in degrees and measured horizontally 4 m long, steps in metres and 0.31 m deep.
The policy runs as on the robot, without training noise, from a standstill on the flat.
Sensor noise and randomized motors, mass and delay stay on. It runs on the CPU, so it can
be used while a training has the GPU; 24 robots take about ten minutes.
"""

import argparse
import math
from dataclasses import asdict

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp import push_by_setting_velocity
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.velocity.config.little_white_v3_pro import TASK_ID
from mjlab.terrains.config import pyramid_stairs, pyramid_stairs_inv
from mjlab.terrains.steep import steep_faces

KINDS = ("face_up", "face_down", "stairs_up", "stairs_down")
FINISH = 5.2  # m from the start, on the flat behind the face or stairs


def terrain(kind: str, size: float):
  if kind.startswith("face"):
    return steep_faces(kind == "face_up", (size, size))
  stairs = pyramid_stairs_inv if kind == "stairs_up" else pyramid_stairs
  return stairs(
    proportion=1.0,
    step_height_range=(size, size),
    step_width=0.31,
    platform_width=3.0,
    border_width=0.5,
  )


def build(args):
  cfg, agent = load_env_cfg(TASK_ID), load_rl_cfg(TASK_ID)
  # As in the steep task: with the default friction model loaded feet creep downhill.
  cfg.sim.mujoco.cone, cfg.sim.mujoco.impratio = "elliptic", 10.0
  cfg.sim.nconmax, cfg.sim.njmax = 128, 500
  cfg.sim.hfield_candidate_capacity = 512
  generator = cfg.scene.terrain.terrain_generator
  generator.sub_terrains = {args.kind: terrain(args.kind, args.size)}
  generator.num_rows = generator.num_cols = 1
  cfg.scene.num_envs, cfg.seed, cfg.episode_length_s = args.robots, args.seed, 1e9
  cfg.curriculum, cfg.rewards, cfg.metrics = {}, {}, {}
  cfg.terminations = {k: v for k, v in cfg.terminations.items() if k == "time_out"}
  cfg.commands["twist"].terrain_forward_names = ()
  cfg.events["foot_friction"].params["ranges"] = (args.friction, args.friction)
  cfg.events["reset_base"].params["pose_range"] = {
    "x": (-0.2, 0.2),
    "y": (-0.3, 0.3),
    "yaw": (-args.yaw, args.yaw),
  }
  if args.push > 0.0:
    push = cfg.events["push_robot"]
    push.func, push.interval_range_s = push_by_setting_velocity, (2.0, 4.0)
    sides = (-args.push, args.push)
    push.params = {"velocity_range": {"x": sides, "y": sides}}
  else:
    cfg.events.pop("push_robot")
  raw = ManagerBasedRlEnv(cfg, device="cpu")
  env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
  runner = load_runner_cls(TASK_ID)(env, asdict(agent), device="cpu")
  runner.load(
    args.checkpoint, load_cfg={"actor": True}, strict=True, map_location="cpu"
  )
  return raw, env, runner.get_inference_policy(device="cpu")


def measure(args, each_step=lambda raw: None):
  raw, env, policy = build(args)
  raw.reset()
  twist, robot = raw.command_manager.get_term("twist"), raw.scene["robot"].data
  belly = raw.scene["base_ground_contact"].data
  n = raw.num_envs
  reached, flipped, touched = (torch.zeros(n, dtype=torch.bool) for _ in range(3))
  when = torch.full((n,), math.nan)

  def command():  # straight ahead, as a driver would steer
    turn = (-1.5 * robot.heading_w).clamp(-0.6, 0.6)
    forward, left = torch.full_like(turn, args.speed), torch.zeros_like(turn)
    twist.vel_command_b[:] = torch.stack((forward, left, turn), dim=1)
    twist.time_left[:] = 1e6
    twist.is_standing_env[:] = False

  command()
  for step in range(int(args.seconds / raw.step_dt)):
    with torch.inference_mode():
      action = policy(env.get_observations())
    env.step(action)
    command()
    each_step(raw)
    busy = ~(reached | flipped)
    flipped |= busy & (robot.projected_gravity_b[:, 2] > -math.cos(math.radians(80)))
    touched |= busy & (belly.force.norm(dim=-1).view(n, -1).amax(dim=1) > 1.0)
    distance = robot.root_link_pos_w[:, 0] - raw.scene.env_origins[:, 0]
    arrived = busy & ~flipped & (distance > FINISH)
    when[arrived] = (step + 1) * raw.step_dt
    reached |= arrived
  raw.close()
  return reached, flipped, touched, when


def parse(arguments=None):
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("checkpoint")
  parser.add_argument("kind", choices=KINDS)
  parser.add_argument("size", type=float, help="degrees, or step height in metres")
  parser.add_argument("--friction", type=float, default=1.5)
  parser.add_argument("--speed", type=float, default=0.3, help="m/s")
  parser.add_argument("--push", type=float, default=0.0, help="m/s, every 2 to 4 s")
  parser.add_argument("--yaw", type=float, default=0.1, help="crooked start, rad")
  parser.add_argument("--robots", type=int, default=24)
  parser.add_argument("--seconds", type=float, default=40.0)
  parser.add_argument("--seed", type=int, default=7)
  return parser.parse_args(arguments)


if __name__ == "__main__":
  args = parse()
  reached, flipped, touched, when = measure(args)
  print(
    f"{args.kind} {args.size:g}, friction {args.friction:g}, {args.speed:g} m/s: "
    f"{int(reached.sum())}/{args.robots} got over it in {when.nanmedian():.0f} s, "
    f"{int(flipped.sum())} flipped, {int(touched.sum())} touched it with the belly"
  )
