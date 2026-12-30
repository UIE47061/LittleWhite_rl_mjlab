"""The reference task's two curricula, made to survive a pause.

mjlab saves a curriculum in the checkpoint only when it has ``state_dict``. These two do
not, so a resumed run would put every robot back on the easiest terrain and shrink the
commands to their first range. Training itself is unchanged.
"""

from mjlab.tasks.velocity.mdp import (
  command_levels_lin_vel,
  terrain_levels_command_progress,
)
from mjlab.terrains.robogauge import ROBOGAUGE_TERRAIN_NAMES


class terrain_levels:
  def __init__(self, cfg, env):
    self._terrain = env.scene.terrain

  def __call__(self, env, env_ids, **params):
    return terrain_levels_command_progress(env, env_ids, **params)

  def state_dict(self):
    return {
      "levels": self._terrain.terrain_levels.cpu().clone(),
      "terrains": self._names(),
    }

  def _names(self):
    return tuple(self._terrain.cfg.terrain_generator.sub_terrains)

  def load_state_dict(self, state):
    terrain, levels = self._terrain, state["levels"]
    # Checkpoints from before the names were saved all have the seven terrains.
    if tuple(state.get("terrains", ROBOGAUGE_TERRAIN_NAMES)) != self._names():
      print("[WARN] Other terrains than before: terrain levels start over.")
      return
    if levels.shape != terrain.terrain_levels.shape:
      print("[WARN] Another number of robots than before: terrain levels start over.")
      return
    terrain.terrain_levels[:] = levels.to(terrain.terrain_levels.device)
    terrain.env_origins[:] = terrain.terrain_origins[
      terrain.terrain_levels, terrain.terrain_types
    ]


class command_levels(command_levels_lin_vel):
  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self._ranges = env.command_manager.get_term(cfg.params["command_name"]).cfg.ranges

  def state_dict(self):
    return {"x": self._ranges.lin_vel_x, "y": self._ranges.lin_vel_y}

  def load_state_dict(self, state):
    # The first reset has already shrunk the range by now, so this is not undone.
    self._ranges.lin_vel_x = state["x"]
    self._ranges.lin_vel_y = state["y"]
