import json
import sys
from pathlib import Path
import torch
import evaluate_little_white_v4_go2_flat as e

e.TASK = "Mjlab-Velocity-Go2-Tracking-Flat-Little-White-V4"
p = Path(sys.argv[1])
env, policy = e.setup(160, 20121, p, None, height=True)
raw = env.unwrapped
e.reset(env, torch.zeros(160, 3, device="cuda"))
term = raw.command_manager.get_term("twist")
term.is_standing_env[:] = True
term.goal[:] = torch.linspace(-0.02, 0.02, 5, device="cuda").repeat_interleave(32)
heights = []
reset = torch.zeros(160, device="cuda", dtype=torch.bool)
with torch.inference_mode():
  for i in range(300):
    reset |= env.step(policy(env.get_observations()))[2].bool().flatten()
    if i >= 150:
      heights.append(
        raw.scene["robot"].data.root_link_pos_w[:, 2] - raw.scene.env_origins[:, 2]
      )
  z = torch.stack(heights).reshape(150, 5, 32)
  target = torch.linspace(0.2855, 0.3255, 5, device="cuda")
  report = dict(
    target=target.tolist(),
    actual=z.mean((0, 2)).tolist(),
    mae=(z - target[None, :, None]).abs().mean((0, 2)).tolist(),
    resets=int(reset.sum()),
  )
  print(report)
  p.with_suffix(".height.json").write_text(json.dumps(report, indent=2))
env.close()
