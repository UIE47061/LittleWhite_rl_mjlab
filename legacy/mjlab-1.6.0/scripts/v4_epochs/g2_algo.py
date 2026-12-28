import os, torch
from mjlab.tasks.velocity.config.little_white_v4.guided import GuidedPPO
from rsl_rl.algorithms import PPO

class Restore:
  def load(self,*args,**kwargs):
    result=super().load(*args,**kwargs)
    self.learning_rate=1e-5
    for group in self.optimizer.param_groups:
      group['lr']=self.learning_rate
    self.steps=int(os.environ["G2_STEPS"])
    print("G2",type(self).__name__,self.steps,"teacher steps, LR",self.learning_rate,flush=True)
    return result

class Pure(Restore,PPO):
  pass

class Guided(Restore,GuidedPPO):
  def update(self):
    # Keep the rollout before PPO resets the storage cursor.
    obs = self.storage.observations.flatten(0, 1)
    x = obs["actor"]
    assert x.shape[1] == 48
    moving = x[:, 6:9].norm(dim=1) > 0.10
    nominal = moving & (x[:, -1].abs() < 0.001)
    stationary = x[:, 6:9].norm(dim=1) < 0.01
    with torch.no_grad():
      target = torch.where(stationary[:, None], self.stand(obs), self.walk(obs))
    log = PPO.update(self)
    # Each teacher sees its own frozen observation normalization.
    for _ in range(self.steps):
      mse = (self.get_policy()(obs) - target).square().mean(1)
      walking = (mse * nominal).sum() / nominal.sum().clamp_min(1)
      standing = (mse * stationary).sum() / stationary.sum().clamp_min(1)
      loss = walking + 0.35 * standing
      self.optimizer.zero_grad()
      loss.backward()
      torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
      self.optimizer.step()
    log.update(
      imitation_steps=float(self.steps),
      walk_imitation=walking.item(),
      stand_imitation=standing.item(),
      nominal_fraction=nominal.float().mean().item(),
    )
    return log


