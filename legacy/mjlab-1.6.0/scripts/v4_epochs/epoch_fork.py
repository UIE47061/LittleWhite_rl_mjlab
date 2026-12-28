from copy import deepcopy
import os,torch,json
from pathlib import Path
from g2_algo import Guided

class Fork(Guided):
 def update(self):
  d=Path(os.environ["EPOCH_ROOT"])
  rng=torch.get_rng_state(),torch.cuda.get_rng_state()
  original=deepcopy(self.save())
  start=self.storage.step
  obs=self.storage.observations.flatten(0,1)
  assert obs["actor"].shape==(6144,48)
  torch.save(dict(actor_obs=obs["actor"],actions=self.storage.actions,advantages=self.storage.advantages,returns=self.storage.returns),d/"batch.pt")
  actors={'base':deepcopy(self.actor.state_dict())}
  with torch.no_grad():ref=self.get_policy()(obs).clone()
  output={}
  for e in range(1,6):
   self.load(deepcopy(original),None,True)
   self.storage.step=start
   self.optimizer.zero_grad(set_to_none=True)
   torch.set_rng_state(rng[0]);torch.cuda.set_rng_state(rng[1])
   self.num_learning_epochs=e
   calls=[]
   h=self.optimizer.register_step_post_hook(lambda *args:calls.append(1))
   log=super().update()
   h.remove()
   assert len(calls)==4*e+4
   actors[f'E{e}']=deepcopy(self.actor.state_dict())
   with torch.no_grad():diff=(self.get_policy()(obs)-ref).abs()
   output[f'E{e}']=dict(updates=len(calls),action_rms=float(diff.square().mean().sqrt()),p99=float(diff.quantile(.99)))
   print(e,output[f'E{e}'],flush=True)
  torch.save(actors,d/'actors.pt')
  (d/'delta.json').write_text(json.dumps(output,indent=2))
  return log

