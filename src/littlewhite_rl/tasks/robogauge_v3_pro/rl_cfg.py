"""PPO, teacher/student and mixture-of-experts settings, equal to the reference task."""

from mjlab.rl.config import (
  RslRlCtsCriticModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlRoboGaugeActorModelCfg,
  RslRlRoboGaugePpoAlgorithmCfg,
)

from .env_cfg import ACTOR_TERM_DIMS, HISTORY_LENGTH

ACTION_CLIP = 3.0
"""Largest action. Times the action scale this moves a joint target 0.75 rad."""


def v3_pro_robogauge_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    seed=42,
    obs_groups={
      "actor": ("actor", "critic", "cts_role"),
      "critic": ("critic", "actor", "cts_role"),
    },
    actor=RslRlRoboGaugeActorModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=False,
      distribution_cfg={
        "class_name": "BetaDistribution",
        "action_range": (-ACTION_CLIP, ACTION_CLIP),
      },
      obs_term_dims=ACTOR_TERM_DIMS,
      history_length=HISTORY_LENGTH,
      latent_dim=32,
      privileged_hidden_dims=(512, 256),
      proprio_hidden_dims=(512, 256),  # of each expert
      gate_hidden_dims=(128,),
      num_experts=4,
      load_balancing_coef=0.01,
    ),
    critic=RslRlCtsCriticModelCfg(
      hidden_dims=(512, 256, 128), activation="elu", obs_normalization=False
    ),
    algorithm=RslRlRoboGaugePpoAlgorithmCfg(
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      desired_kl=0.01,
      gamma=0.99,
      lam=0.95,
      entropy_coef=0.005,
      clip_param=0.2,
      max_grad_norm=1.0,
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      reconstruction_learning_rate=1.0e-3,
      reconstruction_max_grad_norm=10.0,
      num_reconstruction_epochs=5,
    ),
    clip_actions=ACTION_CLIP,
    num_steps_per_env=24,
    max_iterations=20000,
    save_interval=500,
    experiment_name="little_white_v3_pro_robogauge",
    run_name="moe_cts",
    logger="tensorboard",
    upload_model=False,
    restore_env_state_on_resume=True,
  )
