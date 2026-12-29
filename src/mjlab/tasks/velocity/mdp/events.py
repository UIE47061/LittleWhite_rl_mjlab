"""Velocity-task reset events."""

from __future__ import annotations

import math

import torch

from mjlab.envs.mdp.events import resolve_env_ids
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import sample_uniform

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


@requires_model_fields("geom_solref")
def randomize_contact_restitution(
  env,
  env_ids: torch.Tensor | None,
  restitution_range: tuple[float, float],
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  shared_random: bool = True,
  min_damping_ratio: float = 0.1,
) -> None:
  """Randomize MuJoCo contact damping from a restitution-coefficient range.

  MuJoCo has no direct restitution field.  For its positive ``solref`` format,
  the second value is a damping ratio.  We map a requested coefficient of
  restitution to the equivalent linear second-order damping ratio and preserve
  the model's contact time constant.  The mapping is exact for the linear
  reference system and is the closest simulator-native counterpart for the
  paper's ``restitution=[0, 1]`` randomization. ``min_damping_ratio`` caps the
  nearly elastic endpoint because a zero-damping contact is numerically
  unstable at finite simulation time steps.
  """
  lo, hi = restitution_range
  if lo < 0.0 or hi > 1.0 or hi < lo:
    raise ValueError(
      f"restitution_range must satisfy 0 <= min <= max <= 1, got {restitution_range}"
    )
  if not 0.0 < min_damping_ratio <= 1.0:
    raise ValueError(f"min_damping_ratio must be in (0, 1], got {min_damping_ratio}")
  env_ids = resolve_env_ids(env, env_ids)
  asset = env.scene[asset_cfg.name]
  geom_ids = asset.indexing.geom_ids[asset_cfg.geom_ids].to(
    device=env_ids.device, dtype=env_ids.dtype
  )
  sample_shape = (len(env_ids), 1 if shared_random else len(geom_ids))
  restitution = sample_uniform(lo, hi, sample_shape, env.device)
  if shared_random:
    restitution = restitution.expand(-1, len(geom_ids))

  # For an underdamped second-order contact, e = exp(-pi*zeta/sqrt(1-zeta^2)).
  # Invert it, with the endpoints represented by critical and near-zero damping.
  log_e = torch.log(restitution.clamp(min=1.0e-6, max=1.0 - 1.0e-6))
  damping_ratio = -log_e / torch.sqrt(math.pi**2 + log_e.square())
  damping_ratio = torch.where(
    restitution <= 1.0e-6,
    torch.ones_like(damping_ratio),
    damping_ratio.clamp_min(min_damping_ratio),
  )
  env_grid, geom_grid = torch.meshgrid(env_ids, geom_ids, indexing="ij")
  env.sim.model.geom_solref[env_grid, geom_grid, 1] = damping_ratio
