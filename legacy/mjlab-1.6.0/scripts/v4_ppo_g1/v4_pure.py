"""G1. No teacher creation or imitation updates. All shaping is training only."""

import torch
from rsl_rl.algorithms import PPO
from mjlab.envs.mdp.events import push_by_setting_velocity
from mjlab.tasks.velocity.config.little_white_v4.level import LevelCfg, LevelCommand
from mjlab.utils.lab_api.math import quat_apply_inverse


class ResumePPO(PPO):
  def load(self, *args, **kwargs):
    result = super().load(*args, **kwargs)
    self.learning_rate = 3e-5
    for group in self.optimizer.param_groups:
      group["lr"] = self.learning_rate
    print("PURE_PPO resume learning_rate", self.learning_rate, flush=True)
    return result


class GaitCommand(LevelCommand):
  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self.last_push = torch.full_like(self.offset, -1000.0)
    self.phase_offsets = self.offset.new_tensor([0.0, 0.5, 0.0, 0.5])

  def reset(self, env_ids):
    self.last_push[env_ids] = -1000.0
    return super().reset(env_ids)

  def _resample_command(self, env_ids):
    super()._resample_command(env_ids)
    p = torch.rand(len(env_ids), device=self.device)
    ids = env_ids[p < 0.10]
    self.goal[ids] = -0.08
    self.request[ids] = 0.0
    self.request[ids, 0] = 0.15 + 0.15 * torch.rand(len(ids), device=self.device)
    self.time_left[ids] = 8.0 + 2 * torch.rand(len(ids), device=self.device)
    ids = env_ids[(p >= 0.10) & (p < 0.14)]
    self.goal[ids] = -0.08
    self.request[ids] = self.request.new_tensor([-0.2, 0.0, 0.0])


class GaitCfg(LevelCfg):
  def build(self, env):
    return GaitCommand(self, env)


def ramp_push(env, env_ids, velocity_range):
  t = env.command_manager.get_term("twist")
  step = env.common_step_counter
  t.last_push[env_ids] = step
  scale = 1.0 + 0.5 * max(0.0, min(1.0, (step / 24 - 500) / 1000))
  push_by_setting_velocity(
    env,
    env_ids,
    {k: (lo * scale, hi * scale) for k, (lo, hi) in velocity_range.items()},
  )


def style(env, asset_cfg, mode):
  t = env.command_manager.get_term("twist")
  data = env.scene["robot"].data
  x, y, w = t.command.unbind(1)
  v = x.clamp(0.4, 2.0)
  # Fade out during recovery, turning, lateral motion and height transitions.
  gate = ((env.common_step_counter - t.last_push - 30) / 20).clamp(0, 1)
  gate = gate * (1 - y.abs() / 0.2).clamp_min(0) * (1 - w.abs() / 0.5).clamp_min(0)
  gate = gate * (x > 0.12) * ((t.goal - t.offset).abs() < 0.002)
  pos = data.site_pos_w[:, asset_cfg.site_ids]
  if mode == "swing":
    # Foot site is at the centre of the 21 mm radius cylinder.
    # A smooth mid-swing target avoids paying for extra airtime.
    phase = (env.episode_length_buf[:, None] * env.step_dt / 0.6 + t.phase_offsets) % 1
    window = torch.sin(torch.pi * ((phase - 0.56) / 0.44).clamp(0, 1)).square()
    z = pos[:, :, 2] - env.scene.env_origins[:, 2:3] - 0.021
    deficit = ((0.018 * window - z) / 0.018).clamp(0, 1.2)
    return (
      gate
      * ((-t.offset - 0.05) / 0.03).clamp(0, 1)
      * (window * deficit.square()).sum(1)
    )
  gate = gate * (1 - t.offset.abs() / 0.02).clamp_min(0)
  if mode == "width":
    local = quat_apply_inverse(
      data.root_link_quat_w[:, None, :].expand(-1, 4, -1).reshape(-1, 4),
      (pos - data.root_link_pos_w[:, None, :]).reshape(-1, 3),
    ).reshape(-1, 4, 3)
    lat = local[:, :, 1]
    # FR FL RL RR, fit to 4500 at 0.4..2 m/s, allow 2 cm deadband.
    front = lat[:, 1] - lat[:, 0] - (0.244 - 0.007 * v)
    rear = lat[:, 2] - lat[:, 3] - (0.276 + 0.019 * v)
    return gate * (
      ((torch.stack([front, rear], 1).abs() - 0.02) / 0.04).clamp(0, 2).square().mean(1)
    )
  if mode == "bounce":
    return gate * (data.root_link_lin_vel_w[:, 2] / (0.06 + 0.07 * v)).square().clamp(
      max=4.0
    )
  if mode == "sync":
    contact = env.scene["feet_ground_contact"].data.found.reshape(-1, 4) > 0
    return gate * (contact[:, :2] != contact[:, 2:]).float().mean(1)
  raise ValueError(mode)
