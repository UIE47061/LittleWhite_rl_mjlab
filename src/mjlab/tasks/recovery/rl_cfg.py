"""PPO settings for the get-up tasks."""

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from .recovery_env_cfg import STEPS_PER_ITERATION


def recovery_runner_cfg(
  experiment_name: str, max_iterations: int, save_interval: int, entropy: float
) -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    seed=175,
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      num_learning_epochs=5,
      num_mini_batches=8,
      learning_rate=5.0e-4,
      schedule="adaptive",
      desired_kl=0.01,
      gamma=0.99,
      lam=0.95,
      entropy_coef=entropy,
      clip_param=0.2,
      max_grad_norm=1.0,
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
    ),
    num_steps_per_env=STEPS_PER_ITERATION,
    max_iterations=max_iterations,
    save_interval=save_interval,
    experiment_name=experiment_name,
    logger="tensorboard",
    upload_model=False,
  )
