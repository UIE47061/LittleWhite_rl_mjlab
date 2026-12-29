"""The parts of mjlab 1.6.0's Unitree Go1 flat task that the V4 tasks build on.

The mjlab fork this repo uses has no Go1. Only what the V4 tasks keep is here: they
replace the robot, action scale, events, curriculum, commands and pose reward themselves.
"""

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import TerminationTermCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, RingPatternCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg


def go1_flat_base_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = make_velocity_env_cfg()
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.mujoco.impratio = 10
  cfg.sim.mujoco.cone = "elliptic"
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None
  cfg.viewer.distance = 1.5
  cfg.viewer.elevation = -10.0

  sensors = [s for s in cfg.scene.sensors if s.name != "terrain_scan"]
  for sensor in sensors:
    if sensor.name == "foot_height_scan":
      sensor.pattern = RingPatternCfg.single_ring(radius=0.04, num_samples=4)
  feet = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(mode="body", pattern=(), entity="robot"),  # set by the task
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  cfg.scene.sensors = (*sensors, feet)
  for group in ("actor", "critic"):
    del cfg.observations[group].terms["height_scan"]

  cfg.rewards["upright"].params.pop("terrain_sensor_names", None)
  for name in ("body_ang_vel", "angular_momentum", "air_time"):
    cfg.rewards[name].weight = 0.0
  cfg.terminations.pop("out_of_terrain_bounds", None)
  cfg.terminations["fell_over"] = TerminationTermCfg(
    func=mdp.bad_orientation, params={"limit_angle": math.radians(70.0)}
  )
  if play:
    cfg.episode_length_s = int(1e9)
  return cfg


def go1_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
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
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.01,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    num_steps_per_env=24,
  )
