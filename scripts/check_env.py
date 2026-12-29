"""Build the training environment and read back what the simulator really uses.

Prints every randomized value next to the range that was asked for, measures the motor
delay and the torque limit by experiment, and exits with an error if anything is off.

  python scripts/check_env.py              # GPU when there is one
  python scripts/check_env.py --device cpu --num-envs 256
"""

import argparse
import sys

import torch

from mjlab.actuator import ActuatorCmd
from mjlab.asset_zoo.robots import little_white_v3_pro as v3_pro
from mjlab.asset_zoo.robots.little_white_v3_pro import real_params as real
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.velocity.config.little_white_v3_pro.env_cfg import (
  v3_pro_robogauge_env_cfg,
)

failures: list[str] = []


def report(name, values, low, high, tolerance=1e-3, fill=0.8):
  """Values must stay in [low, high] and spread over at least ``fill`` of it."""
  values = values.float()
  got = values.min().item(), values.max().item()
  inside = got[0] >= low - tolerance and got[1] <= high + tolerance
  spread = got[1] - got[0] >= fill * (high - low)
  ok = inside and spread
  if not ok:
    failures.append(name)
  print(
    f"{'ok ' if ok else 'BAD'} {name:<34} asked {low:8.3f} to {high:7.3f}   "
    f"got {got[0]:8.3f} to {got[1]:7.3f}   mean {values.mean().item():7.3f}"
  )


def check(name, ok, detail):
  if not ok:
    failures.append(name)
  print(f"{'ok ' if ok else 'BAD'} {name:<34} {detail}")


def check_randomization(env):
  robot, model, nominal = env.scene["robot"], env.sim.model, env.sim.mj_model
  joints, _ = robot.find_joints(v3_pro.JOINT_NAMES, preserve_order=True)
  dofs = robot.indexing.joint_v_adr[joints]
  kinds = {
    k: [i for i, n in enumerate(v3_pro.JOINT_NAMES) if k in n] for k in real.FRICTION
  }
  feet = [nominal.geom(f"robot/{n}").id for n in v3_pro.FOOT_GEOM_NAMES]
  base = nominal.body(f"robot/{v3_pro.BASE_BODY_NAME}").id
  links = [nominal.body(f"robot/{n}").id for n in v3_pro.LINK_BODY_NAMES]

  friction = model.geom_friction[:, feet, 0]
  report("foot friction", friction, *real.FOOT_FRICTION_RANGE)
  check("same friction on all four feet", bool((friction == friction[:, :1]).all()), "")
  report("foot contact damping ratio", model.geom_solref[:, feet, 1], 0.215, 1.0, 0.01)
  report(
    "trunk mass added (kg)",
    model.body_mass[:, base] - nominal.body_mass[base],
    *real.TRUNK_MASS_RANGE,
  )
  for axis, bounds in real.TRUNK_COM_RANGE.items():
    shift = model.body_ipos[:, base, axis] - nominal.body_ipos[base, axis]
    report(f"trunk center {'xyz'[axis]} moved (m)", shift, *bounds)
  report(
    "leg link mass (x nominal)",
    model.body_mass[:, links]
    / torch.tensor(nominal.body_mass[links], device=env.device),
    0.9,
    1.1,
  )
  for kind, ids in kinds.items():
    d = dofs[ids]
    report(
      f"{kind} friction (Nm)",
      model.dof_frictionloss[:, d],
      *(real.FRICTION[kind] * s for s in real.FRICTION_SCALE_RANGE),
    )
    report(
      f"{kind} armature (kg m2)",
      model.dof_armature[:, d],
      *(real.ARMATURE[kind] * s for s in real.ARMATURE_SCALE_RANGE),
    )
    bias = real.CALF_BIAS_RANGE if kind == "calf" else real.HIP_THIGH_BIAS_RANGE
    report(
      f"{kind} encoder bias (rad)",
      robot.data.encoder_bias[:, [joints[i] for i in ids]],
      *bias,
    )
  kp = torch.cat([m.stiffness for m in robot.actuators], dim=1)
  kd = torch.cat([m.damping for m in robot.actuators], dim=1)
  report("kp (x 25)", kp / real.KP, *real.OUTPUT_RANGE, fill=0.7)
  check("kd scaled with kp", torch.allclose(kp / real.KP, kd / real.KD), "")
  per_robot = (kp / real.KP).mean(dim=1)
  report("kp, mean of a robot (x 25)", per_robot, *real.OUTPUT_RANGE, fill=0.5)


def check_torque_limit(env):
  """What the motor delivers at a given speed when asked for far more."""
  motor = env.scene["robot"].actuators[0]
  params = {name: getattr(motor, name) for name in type(motor).param_names}
  zero = torch.zeros_like(motor.stiffness)
  for speed, expected in (
    (0.0, real.EFFORT_LIMIT),
    (real.CORNER_SPEED, real.EFFORT_LIMIT),
    (4.35, real.EFFORT_LIMIT / 2),
    (real.NO_LOAD_SPEED, 0.0),
  ):
    cmd = ActuatorCmd(zero + 100.0, zero, zero, pos=zero, vel=zero + speed)
    torque = type(motor).control_law(params, cmd)
    check(
      f"largest torque at {speed:.2f} rad/s",
      bool((torque - expected).abs().max() < 0.2),
      f"{torque.mean().item():.2f} Nm, expected {expected:.2f}",
    )


def check_delay(env):
  """Jump the target and count the physics steps until the torque follows."""
  env.reset()
  hold = torch.zeros(env.num_envs, 12, device=env.device)
  for _ in range(5):
    env.step(hold)
  arrival = torch.full((env.num_envs,), -1, device=env.device)
  env.action_manager.process_action(hold + 3.0)
  last = env.sim.data.ctrl.clone()
  for step in range(12):
    env.action_manager.apply_action()
    env.scene.write_data_to_sim()
    now = env.sim.data.ctrl.clone()
    jumped = (now - last).abs().max(dim=1).values > 8.0
    arrival = torch.where((arrival < 0) & jumped, step, arrival)
    last = now
    env.sim.step()
    env.scene.update(dt=env.physics_dt)
  low, high = (round(s / env.physics_dt) for s in real.DELAY_S)
  report(
    "measured motor delay (ms)",
    arrival * env.physics_dt * 1e3,
    low * env.physics_dt * 1e3,
    high * env.physics_dt * 1e3,
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
  )
  parser.add_argument("--num-envs", type=int, default=2048)
  args = parser.parse_args()

  cfg = v3_pro_robogauge_env_cfg()
  cfg.scene.num_envs = args.num_envs
  env = ManagerBasedRlEnv(cfg, device=args.device)
  env.reset()
  check_randomization(env)
  check_torque_limit(env)
  check_delay(env)
  heights = env.scene["robot"].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  print(f"base above its patch origin: {heights.min():.3f} to {heights.max():.3f} m")
  env.close()
  if failures:
    sys.exit("not as asked: " + ", ".join(failures))
  print("everything is as asked")


if __name__ == "__main__":
  main()
