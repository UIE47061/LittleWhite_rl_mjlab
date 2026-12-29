"""Reset into a fallen pose. Which kinds come up how often depends on the stage."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

import torch

from mjlab.utils.lab_api.math import quat_apply

from .fallen_poses import KINDS, QPOS, QVEL, TILT, build_fallen_poses

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.event_manager import EventTermCfg


class PoseStage(TypedDict):
  step: int
  """First environment step of the stage."""
  mix: dict[str, float]
  """Share of each kind of pose, in any unit."""


class reset_to_fallen_pose:
  """Start every episode in a random fallen pose.

  The rewards read ``start_cos`` and ``in_flight`` from here, because both describe the
  start of the episode.
  """

  def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
    stages: list[PoseStage] = cfg.params["stages"]
    used = {name for stage in stages for name, share in stage["mix"].items() if share}
    self.kinds = tuple(name for name in KINDS if name in used)
    if used - set(self.kinds):
      raise ValueError(f"Unknown poses {sorted(used - set(self.kinds))}")
    bank = build_fallen_poses(
      env.cfg.scene.entities["robot"],
      self.kinds,
      cfg.params["poses_per_kind"],
      cfg.params["prone_height"],
      cfg.params["seed"],
    )
    self.bank = torch.tensor(bank, device=env.device)
    self._steps = [stage["step"] for stage in stages]
    self._shares = torch.tensor(
      [[stage["mix"].get(name, 0.0) for name in self.kinds] for stage in stages],
      device=env.device,
    )
    self._drops = torch.tensor([KINDS[k].drop for k in self.kinds], device=env.device)
    self.kind = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    self.start_cos = torch.ones(env.num_envs, device=env.device)

  @property
  def in_flight(self) -> torch.Tensor:
    """Robots that started the episode in the air."""
    return self._drops[self.kind]

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    stages: list[PoseStage],
    poses_per_kind: int,
    prone_height: float,
    seed: int,
    in_order: bool = False,
  ) -> None:
    """``in_order`` gives robot i pose i of the bank, for a repeatable evaluation."""
    del stages, prone_height, seed
    if in_order:
      kind = env_ids // poses_per_kind % len(self.kinds)
      row = env_ids % poses_per_kind
    else:
      stage = sum(env.common_step_counter >= step for step in self._steps) - 1
      kind = torch.multinomial(self._shares[stage], len(env_ids), replacement=True)
      row = torch.randint(poses_per_kind, (len(env_ids),), device=env.device)
    pose = self.bank[kind, row]
    qpos = pose[:, QPOS]
    robot = env.scene["robot"]
    robot.write_joint_state_to_sim(
      qpos[:, 7:], torch.zeros_like(qpos[:, 7:]), env_ids=env_ids
    )
    position = env.scene.env_origins[env_ids] + qpos[:, :3]
    robot.write_root_link_pose_to_sim(
      torch.cat((position, qpos[:, 3:7]), 1), env_ids=env_ids
    )
    linear, angular = pose[:, QVEL].split(3, dim=1)
    velocity = (quat_apply(qpos[:, 3:7], linear), quat_apply(qpos[:, 3:7], angular))
    robot.write_root_link_velocity_to_sim(torch.cat(velocity, 1), env_ids=env_ids)
    self.kind[env_ids] = kind
    self.start_cos[env_ids] = torch.cos(torch.deg2rad(pose[:, TILT]))
