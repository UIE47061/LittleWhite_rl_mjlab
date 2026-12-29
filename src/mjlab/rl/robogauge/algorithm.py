"""PPO for the RoboGauge CTS-MoE policy.

Deliberately thin. The mixture lives inside the CTS student encoder, and the
balancing term lives inside the reconstruction loss, so the update loop is
:class:`~mjlab.rl.cts.algorithm.CTSPPO`'s unchanged. What this class adds is the
invariant that keeps the arrangement honest: PPO must not own a single mixture
parameter.
"""

from __future__ import annotations

from typing import Any

from rsl_rl.models import MLPModel
from rsl_rl.storage.rollout_storage import RolloutStorage

from mjlab.rl.cts.algorithm import CTSPPO
from mjlab.rl.robogauge.model import RoboGaugeActorModel

_MOE_DIAGNOSTIC_KEYS = (
  "recon_mse",
  "load_balance",
  "gate_entropy",
  "gate_normalized_entropy",
  "gate_max_mass",
  "gate_min_mass",
)


class RoboGaugePPO(CTSPPO):
  """CTS PPO with a mixture-of-experts student encoder."""

  def __init__(
    self,
    actor: MLPModel,
    critic: MLPModel,
    storage: RolloutStorage,
    **kwargs: Any,
  ) -> None:
    if not isinstance(actor, RoboGaugeActorModel):
      raise TypeError(
        f"RoboGaugePPO requires RoboGaugeActorModel, got {type(actor).__name__}"
      )
    super().__init__(actor, critic, storage, **kwargs)

    # PPO builds its optimizer from every registered actor parameter, so the
    # mixture arrives in both optimizers. Today PPO's gradients never reach it
    # (CTS detaches the student context) and Adam skips parameters whose grad is
    # None, so removing it changes no numbers -- but that is a property of the
    # PPO implementation, not an invariant. Make it one.
    moe_ids = {
      id(parameter)
      for parameter in self.robogauge_actor.proprioceptive_encoder.parameters()
    }
    for param_group in self.optimizer.param_groups:
      param_group["params"] = [
        parameter for parameter in param_group["params"] if id(parameter) not in moe_ids
      ]
    for parameter in list(self.optimizer.state):
      if id(parameter) in moe_ids:
        del self.optimizer.state[parameter]
    self._validate_optimizer_ownership()

  @property
  def robogauge_actor(self) -> RoboGaugeActorModel:
    return self._raw_actor  # type: ignore[return-value]

  def _validate_optimizer_ownership(self) -> None:
    ppo_ids = {
      id(parameter)
      for group in self.optimizer.param_groups
      for parameter in group["params"]
    }
    reconstruction_ids = {
      id(parameter)
      for group in self.reconstruction_optimizer.param_groups
      for parameter in group["params"]
    }
    overlap = ppo_ids & reconstruction_ids
    if overlap:
      raise RuntimeError(
        f"ppo and reconstruction optimizers share {len(overlap)} parameters"
      )
    moe_ids = {
      id(parameter)
      for parameter in self.robogauge_actor.proprioceptive_encoder.parameters()
    }
    missing = moe_ids - reconstruction_ids
    if missing:
      raise RuntimeError(
        f"{len(missing)} mixture parameters have no optimizer; the gate would "
        "never train"
      )

  def update(self) -> dict[str, float]:
    losses = super().update()
    # CTS prefixes every reconstruction diagnostic with cts/. Re-key the ones
    # that describe the mixture so a training run can be read at a glance.
    for key in _MOE_DIAGNOSTIC_KEYS:
      value = losses.pop(f"cts/{key}", None)
      if value is not None:
        losses[f"moe/{key}"] = value
    for index in range(self.robogauge_actor.num_experts):
      value = losses.pop(f"cts/gate_k{index}", None)
      if value is not None:
        losses[f"moe/gate_k{index}"] = value
    return losses

  def get_deployment_metadata(self) -> dict[str, str]:
    actor = self.robogauge_actor
    return {
      "moe_num_experts": str(actor.num_experts),
      "moe_load_balancing_coef": str(actor.load_balancing_coef),
      "moe_latent_mixing": "latent",
    }
