"""Latent-level mixture-of-experts encoder over the proprioceptive history."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
from rsl_rl.modules import MLP


class MoEHistoryEncoder(nn.Module):
  """Mix ``num_experts`` expert encodings with a softmax gate.

  Implements the paper's ``z_s = sum_k omega_k E_k(o_{t-H:t})`` with
  ``omega = softmax(g(o_{t-H:t}))``: the gate and every expert read the same
  flattened observation history, and the mixture happens in latent space rather
  than at the output, so the shared policy head sees a single context vector
  whatever the gate decides.
  """

  def __init__(
    self,
    input_dim: int,
    latent_dim: int,
    num_experts: int = 4,
    expert_hidden_dims: Sequence[int] = (512, 256),
    gate_hidden_dims: Sequence[int] = (128,),
    activation: str = "elu",
  ) -> None:
    super().__init__()
    if num_experts < 1:
      raise ValueError("num_experts must be positive")
    self.num_experts = int(num_experts)
    self.experts = nn.ModuleList(
      MLP(input_dim, latent_dim, list(expert_hidden_dims), activation)
      for _ in range(self.num_experts)
    )
    self.gate = MLP(input_dim, self.num_experts, list(gate_hidden_dims), activation)
    # Zero the gate head so the mixture starts exactly uniform and the
    # load-balancing loss starts at zero. A randomly initialised head would
    # prefer an expert before any data arrived, which is the collapse the
    # balancing term exists to prevent.
    final = [m for m in self.gate.modules() if isinstance(m, nn.Linear)][-1]
    nn.init.zeros_(final.weight)
    nn.init.zeros_(final.bias)

  def forward(self, flat_history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the mixed latent and the gate weights that produced it."""
    weights = torch.softmax(self.gate(flat_history), dim=-1)
    experts = torch.stack([expert(flat_history) for expert in self.experts], dim=-2)
    return (weights.unsqueeze(-1) * experts).sum(dim=-2), weights

  def load_balancing_loss(self, weights: torch.Tensor) -> torch.Tensor:
    """The paper's Equation 3: squared deviation of mean usage from uniform."""
    mean_usage = weights.mean(dim=0)
    return ((mean_usage - 1.0 / self.num_experts) ** 2).sum()
