"""Test a get-up policy from every kind of start pose.

The poses come from another random seed than the ones used in training. Prints how many
robots stand still at the end of 6 s, how long that took and how hard it was on the robot.

  python scripts/evaluate_recovery.py Mjlab-Recovery-LittleWhite-V4 <model_XXXX.pt>
"""

import argparse
from dataclasses import asdict

import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.recovery import mdp
from mjlab.tasks.recovery.mdp.rewards import RESET_TERM
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls

SECONDS = 6.0
HOLD = 0.5  # s of standing still before it counts as standing


def main() -> None:
  tasks = [task for task in list_tasks() if "Recovery" in task]
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("task", choices=tasks)
  parser.add_argument("checkpoint")
  parser.add_argument("--poses", type=int, default=64, help="robots per kind of pose")
  parser.add_argument("--seed", type=int, default=8731)
  parser.add_argument(
    "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
  )
  args = parser.parse_args()

  cfg, agent = load_env_cfg(args.task, play=True), load_rl_cfg(args.task)
  reset = cfg.events[RESET_TERM].params
  reset.update(in_order=True, poses_per_kind=args.poses, seed=args.seed)
  kinds = [name for name in mdp.KINDS if name in reset["stages"][0]["mix"]]
  cfg.scene.num_envs = args.poses * len(kinds)
  cfg.seed = args.seed
  cfg.episode_length_s = SECONDS + 1.0  # no reset during the test
  cfg.observations["actor"].enable_corruption = True
  env = RslRlVecEnvWrapper(
    ManagerBasedRlEnv(cfg, device=args.device), clip_actions=agent.clip_actions
  )
  runner_cls = load_runner_cls(args.task)
  assert runner_cls is not None
  runner = runner_cls(env, asdict(agent), device=args.device)
  runner.load(
    args.checkpoint, load_cfg={"actor": True}, strict=True, map_location=args.device
  )
  policy = runner.get_inference_policy(device=args.device)

  raw = env.unwrapped
  standing_params = cfg.metrics["standing_at_end"].params
  robot, body = raw.scene["robot"], raw.scene["nonfoot_ground_touch"]
  standing, joint_speed, body_force = [], [], []
  with torch.inference_mode():
    env.reset()
    for _ in range(round(SECONDS / raw.step_dt)):
      env.step(policy(env.get_observations()))
      standing.append(mdp.standing(raw, **standing_params) > 0)
      joint_speed.append(robot.data.joint_vel.abs().amax(1))
      body_force.append(body.data.force_history.norm(dim=-1).amax((1, 2)))
  hold = round(HOLD / raw.step_dt)
  held = torch.stack(standing).unfold(0, hold, 1).all(-1).T  # robot, time
  first = (held.long().argmax(1) + hold) * raw.step_dt
  speed, force = torch.stack(joint_speed).amax(0), torch.stack(body_force).amax(0)

  print(f"{'start pose':<11}{'standing at the end':>20}{'time':>8}", end="")
  print(f"{'joint speed':>14}{'body hit':>11}   (median)")
  for k, name in enumerate(kinds):
    ids = slice(k * args.poses, (k + 1) * args.poses)
    up = held[ids].any(1)
    time = f"{first[ids][up].median():.2f} s" if up.any() else "-"
    print(
      f"{name:<11}{int(held[ids, -1].sum()):>14} / {args.poses:<3}{time:>8}"
      f"{speed[ids].median():>8.0f} rad/s{force[ids].median():>9.0f} N"
    )
  print(f"{'all':<11}{int(held[:, -1].sum()):>14} / {held.shape[0]}")
  env.close()


if __name__ == "__main__":
  main()
