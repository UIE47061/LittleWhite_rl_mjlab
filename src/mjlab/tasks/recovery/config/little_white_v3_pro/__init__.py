from mjlab.tasks.recovery.rl_cfg import recovery_runner_cfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfg import little_white_v3_pro_recovery_env_cfg

register_mjlab_task(
  task_id="Mjlab-Recovery-LittleWhite-V3-Pro",
  env_cfg=little_white_v3_pro_recovery_env_cfg(),
  play_env_cfg=little_white_v3_pro_recovery_env_cfg(play=True),
  rl_cfg=recovery_runner_cfg(
    "little_white_v3_pro_recovery",
    max_iterations=1500,
    save_interval=100,
    entropy=0.008,
  ),
  runner_cls=VelocityOnPolicyRunner,
)
