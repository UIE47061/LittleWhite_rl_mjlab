"""CTS actor whose deployable student encoder is a mixture of experts.

The paper substitutes the MoE for the student encoder of Concurrent
Teacher-Student and changes nothing else about the framework, so this subclass
keeps the attribute name ``proprioceptive_encoder``. That is load-bearing:
:class:`~mjlab.rl.cts.algorithm.CTSPPO` builds its reconstruction optimizer,
its gradient clipping and its multi-GPU reduction from
``actor.proprioceptive_encoder.parameters()``, so preserving the name is what
puts the gate and every expert under the right optimizer with no edit to CTS.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict

from mjlab.rl.cts.model import CTSActorModel
from mjlab.rl.distributions import CalmStepsBetaDistribution
from mjlab.rl.obs_history import term_major_to_time_major
from mjlab.rl.robogauge.encoder import MoEHistoryEncoder


class RoboGaugeActorModel(CTSActorModel):
  """CTS actor with a gated mixture of student encoders."""

  adaptation_method = "robogauge_moe_cts_student"
  policy_architecture = "cts_moe_student"
  # No action_distribution attribute on purpose. get_policy_metadata derives it
  # from the distribution instance and then lets _DEPLOYMENT_METADATA_FIELDS
  # override it from the policy, so a hardcoded value here silently wins over
  # the truth. It did: with the head switched to Beta the metadata still read
  # "gaussian" while action_distribution_range carried Beta's own field. This
  # was the only model in the repo that pinned it.

  def __init__(
    self,
    obs: TensorDict,
    obs_groups: dict[str, list[str]],
    obs_set: str,
    output_dim: int,
    obs_term_dims: Sequence[int],
    history_length: int,
    latent_dim: int = 32,
    privileged_hidden_dims: Sequence[int] = (512, 256),
    proprio_hidden_dims: Sequence[int] = (512, 256),
    num_experts: int = 4,
    gate_hidden_dims: Sequence[int] = (128,),
    load_balancing_coef: float = 0.01,
    **mlp_kwargs: Any,
  ) -> None:
    if load_balancing_coef < 0.0:
      raise ValueError("load_balancing_coef must be nonnegative")
    super().__init__(
      obs,
      obs_groups,
      obs_set,
      output_dim,
      obs_term_dims=obs_term_dims,
      history_length=history_length,
      latent_dim=latent_dim,
      privileged_hidden_dims=privileged_hidden_dims,
      proprio_hidden_dims=proprio_hidden_dims,
      **mlp_kwargs,
    )
    # Replace the single-MLP student encoder CTS just built. It is discarded
    # before any optimizer exists, so nothing ends up owning dead parameters.
    # proprio_hidden_dims sizes each expert, which makes num_experts=1 an exact
    # reproduction of plain CTS and therefore a free control arm.
    self.proprioceptive_encoder = MoEHistoryEncoder(
      self.student_input_dim,
      self.latent_dim,
      num_experts=num_experts,
      expert_hidden_dims=proprio_hidden_dims,
      gate_hidden_dims=gate_hidden_dims,
      activation=mlp_kwargs.get("activation", "elu"),
    )
    self.load_balancing_coef = float(load_balancing_coef)
    self.actor_history_length = self.history_length
    self.actor_observation_dim = self.student_input_dim

  def forward(self, obs: TensorDict, *args: Any, **kwargs: Any) -> torch.Tensor:
    if isinstance(self.distribution, CalmStepsBetaDistribution):
      self.distribution.calm = cast(torch.Tensor, obs["calm_steps"]) > 0.5
    return super().forward(obs, *args, **kwargs)

  @property
  def moe_encoder(self) -> MoEHistoryEncoder:
    return cast(MoEHistoryEncoder, self.proprioceptive_encoder)

  @property
  def num_experts(self) -> int:
    return self.moe_encoder.num_experts

  def encode_student_with_gate(
    self, flat_history: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode and also return the gate weights.

    Returned rather than stashed on ``self``: a stashed copy would be wrong the
    moment two forward passes interleave, which the reconstruction epochs and
    the PPO epochs both do.
    """
    latent, weights = self.moe_encoder(flat_history)
    # Normalise after mixing, not per expert. The teacher latent is normalised
    # post-hoc in encode_teacher, and the reconstruction MSE compares the two,
    # so they have to live on the same sphere.
    return F.normalize(latent, p=2.0, dim=-1), weights

  def encode_student(self, flat_history: torch.Tensor) -> torch.Tensor:
    latent, _ = self.encode_student_with_gate(flat_history)
    return latent

  def reconstruction_loss(
    self, obs: TensorDict
  ) -> tuple[torch.Tensor | None, dict[str, float]]:
    """Fit the mixture to the teacher context and keep expert usage balanced.

    The balancing term belongs here rather than in the PPO loss. CTS detaches
    the student context on the policy path and computes the critic's context
    under ``no_grad``, so the only gradient that ever reaches the gate or the
    experts is this one; adding Equation 3 to the PPO objective would attach it
    to an optimizer that owns none of these parameters and silently do nothing.
    """
    student_mask = ~self.teacher_mask(obs).squeeze(-1)
    student_fraction = student_mask.float().mean().item()
    if not bool(student_mask.any()):
      return None, {"student_fraction": student_fraction}

    history = self.actor_history(obs)[student_mask].flatten(1)
    privileged = cast(torch.Tensor, obs[self.privileged_obs_group])[student_mask]
    student, weights = self.encode_student_with_gate(history)
    with torch.no_grad():
      teacher = self.encode_teacher(privileged)

    reconstruction = F.mse_loss(student, teacher)
    balance = self.moe_encoder.load_balancing_loss(weights)
    loss = reconstruction + self.load_balancing_coef * balance

    with torch.no_grad():
      usage = weights.mean(dim=0)
      entropy = -(usage * usage.clamp_min(1e-12).log()).sum()
      cosine = F.cosine_similarity(student.detach(), teacher, dim=-1).mean()
    diagnostics = {
      "student_fraction": student_fraction,
      "latent_cosine": cosine.item(),
      "recon_mse": reconstruction.item(),
      "load_balance": balance.item(),
      "gate_entropy": entropy.item(),
      # 1.0 means perfectly uniform usage, 0.0 means one expert took everything.
      "gate_normalized_entropy": (entropy / math.log(self.num_experts)).item()
      if self.num_experts > 1
      else 1.0,
      "gate_max_mass": usage.max().item(),
      "gate_min_mass": usage.min().item(),
    }
    for index in range(self.num_experts):
      diagnostics[f"gate_k{index}"] = usage[index].item()
    return loss, diagnostics

  def as_jit(self) -> nn.Module:
    return _TorchRoboGaugeStudent(self)

  def as_onnx(self, verbose: bool) -> nn.Module:
    return _OnnxRoboGaugeStudent(self, verbose)


class _RoboGaugeStudentExport(nn.Module):
  """Deployable student-only policy: gate, experts and the shared head.

  Carries no privileged encoder, no role mask and no gate output. The graph
  takes the flattened term-major history the sim2sim harness assembles and
  returns actions, so the deployment contract is unchanged from plain CTS.
  """

  def __init__(self, model: RoboGaugeActorModel) -> None:
    super().__init__()
    self.proprioceptive_encoder = copy.deepcopy(model.moe_encoder)
    self.mlp = copy.deepcopy(model.mlp)
    if model.distribution is not None:
      self.deterministic_output = model.distribution.as_deterministic_output_module()
    else:
      self.deterministic_output = nn.Identity()
    self.obs_term_dims = model.obs_term_dims
    self.history_length = model.history_length
    self.input_size = model.student_input_dim

  def forward(self, actor_obs: torch.Tensor) -> torch.Tensor:
    history = term_major_to_time_major(
      actor_obs, self.obs_term_dims, self.history_length
    )
    latent, _ = self.proprioceptive_encoder(history.flatten(1))
    context = F.normalize(latent, p=2.0, dim=-1)
    output = self.mlp(torch.cat((history[:, -1, :], context), dim=-1))
    return self.deterministic_output(output)


class _TorchRoboGaugeStudent(_RoboGaugeStudentExport):
  @torch.jit.export
  def reset(self) -> None:
    pass


class _OnnxRoboGaugeStudent(_RoboGaugeStudentExport):
  is_recurrent: bool = False

  def __init__(self, model: RoboGaugeActorModel, verbose: bool) -> None:
    super().__init__(model)
    self.verbose = verbose

  # Read by the runner's exporter. Without it the graph pins batch size 1, which
  # the one-robot sim2sim loop would not notice but a batched evaluator would.
  dynamic_axes = {"obs": {0: "batch"}, "actions": {0: "batch"}}

  def get_dummy_inputs(self) -> tuple[torch.Tensor]:
    return (torch.zeros(1, self.input_size),)

  @property
  def input_names(self) -> list[str]:
    return ["obs"]

  @property
  def output_names(self) -> list[str]:
    return ["actions"]
