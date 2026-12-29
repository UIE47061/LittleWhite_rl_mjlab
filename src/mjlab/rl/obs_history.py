"""Helpers for stacked observation histories."""

from __future__ import annotations

from collections.abc import Sequence

import torch


def term_major_to_time_major(
  obs_flat: torch.Tensor, obs_term_dims: Sequence[int], history_length: int
) -> torch.Tensor:
  """Reorder a term-major flattened observation history into time-major.

  mjlab (like IsaacLab) concatenates observation terms **term-major**, flattening
  each term's history oldest->newest::

      [term0_t0 .. term0_t{H-1}, term1_t0 .. term1_t{H-1}, ...]

  See ``ObservationTermCfg.flatten_history_dim`` in
  ``mjlab/managers/observation_manager.py`` and ``CircularBuffer`` (index 0 is
  oldest, -1 is newest). History encoders instead need each timestep to hold the
  full one-step observation.

  Args:
    obs_flat: ``(N, sum(obs_term_dims) * history_length)`` term-major observation.
    obs_term_dims: Per-term single-step widths, in concatenation order.
    history_length: Number of stacked frames.

  Returns:
    ``(N, history_length, sum(obs_term_dims))``, ordered oldest->newest, so
    ``[:, -1, :]`` is the most recent observation.
  """
  num_envs = obs_flat.shape[0]
  chunks = []
  offset = 0
  for dim in obs_term_dims:
    # (N, H*d) term-major block -> (N, H, d)
    chunks.append(
      obs_flat[:, offset : offset + history_length * dim].reshape(
        num_envs, history_length, dim
      )
    )
    offset += history_length * dim
  # Join term features within each timestep.
  return torch.cat(chunks, dim=-1)
