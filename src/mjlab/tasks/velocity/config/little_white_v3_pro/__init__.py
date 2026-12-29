"""RoboGauge CTS-MoE velocity task for Little White V3 Pro."""

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfg import v3_pro_robogauge_env_cfg
from .rl_cfg import v3_pro_robogauge_runner_cfg

TASK_ID = "Mjlab-Velocity-RoboGauge-LittleWhite-V3-Pro-CTS-MoE"

register_mjlab_task(
  task_id=TASK_ID,
  env_cfg=v3_pro_robogauge_env_cfg(),
  play_env_cfg=v3_pro_robogauge_env_cfg(play=True),
  rl_cfg=v3_pro_robogauge_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
