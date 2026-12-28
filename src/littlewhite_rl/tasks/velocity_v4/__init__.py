"""The four existing Little White V4 tasks, moved here from mjlab 1.6.0."""

from copy import deepcopy

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .base_cfg import go1_ppo_runner_cfg
from .env_cfgs import little_white_v4_flat_env_cfg
from .go2_flat import go2_motor_env_cfg, little_white_v4_go2_flat_env_cfg

TASK_ID = "Mjlab-Velocity-Flat-Little-White-V4"
runner = go1_ppo_runner_cfg()
runner.experiment_name = "little_white_v4_flat"
runner.save_interval = 250
runner.logger = "tensorboard"
runner.upload_model = False
runner.clip_actions = 1.0
runner.max_iterations = 1000
runner.actor.distribution_cfg["init_std"] = 0.18
runner.algorithm.learning_rate = 3e-4
register_mjlab_task(
  task_id=TASK_ID,
  env_cfg=little_white_v4_flat_env_cfg(),
  play_env_cfg=little_white_v4_flat_env_cfg(play=True),
  rl_cfg=runner,
  runner_cls=VelocityOnPolicyRunner,
)


GO2_TASK_ID = "Mjlab-Velocity-Go2-Flat-Little-White-V4"
go2_runner = go1_ppo_runner_cfg()
go2_runner.experiment_name = "little_white_v4_go2_flat"
go2_runner.save_interval = 100
go2_runner.logger = "tensorboard"
go2_runner.upload_model = False
go2_runner.clip_actions = 1.0
go2_runner.max_iterations = 10001
register_mjlab_task(
  task_id=GO2_TASK_ID,
  env_cfg=little_white_v4_go2_flat_env_cfg(),
  play_env_cfg=little_white_v4_go2_flat_env_cfg(play=True),
  rl_cfg=go2_runner,
  runner_cls=VelocityOnPolicyRunner,
)


for variant in ("Motor", "Tracking"):
  motor_runner = deepcopy(go2_runner)
  motor_runner.clip_actions = None
  motor_runner.save_interval = 500
  motor_runner.experiment_name = f"little_white_v4_go2_{variant.lower()}"
  strong = variant == "Tracking"
  register_mjlab_task(
    task_id=f"Mjlab-Velocity-Go2-{variant}-Flat-Little-White-V4",
    env_cfg=go2_motor_env_cfg(strong_tracking=strong),
    play_env_cfg=go2_motor_env_cfg(play=True, strong_tracking=strong),
    rl_cfg=motor_runner,
    runner_cls=VelocityOnPolicyRunner,
  )
