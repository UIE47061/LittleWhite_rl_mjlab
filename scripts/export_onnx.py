"""Turn one checkpoint into the ONNX file the robot runs, and time it.

Training also writes an ONNX file, but only for its newest checkpoint. The file carries
its own description: joint order, stance, action scale, gains and observation list. The
joint order is checked here, because legs in another order would make the robot fall.

  python scripts/export_onnx.py logs/rsl_rl/little_white_v3_pro_robogauge/<run>/model_19999.pt

Adapted from scripts/tools/export_checkpoint_onnx.py of morrisx28/bigreddog_rl_mjlab.
"""

import argparse
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import onnxruntime

from mjlab.asset_zoo.robots import little_white_v3_pro as v3_pro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import (
  attach_metadata_to_onnx,
  get_base_metadata,
  get_policy_metadata,
)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.velocity.config.little_white_v3_pro import TASK_ID


def export(checkpoint: Path, out: Path) -> None:
  env_cfg, agent_cfg = load_env_cfg(TASK_ID), load_rl_cfg(TASK_ID)
  env_cfg.scene.num_envs = 4
  env = RslRlVecEnvWrapper(
    ManagerBasedRlEnv(env_cfg, device="cpu"), clip_actions=agent_cfg.clip_actions
  )
  runner = load_runner_cls(TASK_ID)(env, asdict(agent_cfg), device="cpu")
  runner.load(
    str(checkpoint), load_cfg={"actor": True}, strict=True, map_location="cpu"
  )
  runner.export_policy_to_onnx(str(out.parent), out.name)
  metadata = get_base_metadata(env.unwrapped, checkpoint.parent.name, env.clip_actions)
  metadata |= get_policy_metadata(runner.alg.get_policy())
  metadata |= getattr(runner.alg, "get_deployment_metadata", dict)()
  metadata["source_checkpoint"] = checkpoint.name
  attach_metadata_to_onnx(str(out), metadata)
  env.close()


def check(out: Path) -> None:
  options = onnxruntime.SessionOptions()
  options.intra_op_num_threads = 1
  session = onnxruntime.InferenceSession(
    str(out), options, providers=["CPUExecutionProvider"]
  )
  metadata = session.get_modelmeta().custom_metadata_map
  order = tuple(metadata["joint_names"].split(","))
  if order != v3_pro.JOINT_NAMES:
    out.unlink()
    raise SystemExit(f"joint order is not the robot's, file removed: {order}")
  feed = {
    i.name: np.zeros([d if isinstance(d, int) else 1 for d in i.shape], np.float32)
    for i in session.get_inputs()
  }
  times = []
  for _ in range(2000):
    start = time.perf_counter()
    action = session.run(None, feed)[0]
    times.append(time.perf_counter() - start)
  print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
  print(
    f"inputs {[(i.name, i.shape) for i in session.get_inputs()]}, output {action.shape}"
  )
  print(f"one step on one core of this computer: {np.median(times) * 1e3:.3f} ms")
  for key, value in sorted(metadata.items()):
    print(f"  {key}: {value}")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("checkpoint", type=Path)
  parser.add_argument("--out", type=Path)
  args = parser.parse_args()
  checkpoint = args.checkpoint.resolve()
  out = args.out or checkpoint.with_name(
    f"{checkpoint.parent.name}_{checkpoint.stem}.onnx"
  )
  export(checkpoint, out.resolve())
  check(out.resolve())


if __name__ == "__main__":
  main()
