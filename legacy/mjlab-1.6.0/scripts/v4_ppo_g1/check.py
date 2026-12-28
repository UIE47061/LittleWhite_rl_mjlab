from pathlib import Path
import json,torch
import evaluate_little_white_v4_go2_flat as probe
from dataclasses import asdict
from mjlab.tasks.velocity.config.little_white_v4.level import configure
task="Mjlab-Velocity-Go2-Tracking-Flat-Little-White-V4"
root=Path(__import__("sys").argv[4])
cfg=probe.load_env_cfg(task)
configure(cfg,8,2,play=True)
import sys
seed=int(sys.argv[1])
cfg.seed=seed
n=64
cases=[(0.,0.),(.6,0.),(.25,-.08),(.4,.02)]
N=n*len(cases)
cfg.scene.num_envs=N
push=cfg.events.pop("push_robot")
env=probe.RslRlVecEnvWrapper(probe.ManagerBasedRlEnv(cfg,device="cuda:0"),clip_actions=None)
runner=probe.MjlabOnPolicyRunner(env,asdict(probe.load_rl_cfg(task)),str(root),"cuda:0")
raw=env.unwrapped
term=raw.command_manager.get_term("twist")
robot=raw.scene["robot"]
ref=torch.tensor(cases,device="cuda").repeat_interleave(n,0)
kick=(2*torch.rand(N,6,device="cuda")-1)*torch.tensor([v[1] for v in push.params['velocity_range'].values()],device="cuda")
results=[]
for num in [4500,5000,5500,6000,6499]:
 runner.load(sys.argv[2] if num==4500 else str(Path(sys.argv[3])/f"model_{num}.pt"),map_location="cuda:0")
 policy=runner.get_inference_policy(device="cuda:0")
 for scale in [0,1,1.5,2]:
  with torch.inference_mode():
   torch.manual_seed(seed+8801)
   env.reset()
   term.request.zero_()
   term.request[:,0]=ref[:,0]
   term.goal[:]=ref[:,1]
   term.command.zero_()
   raw.observation_manager.compute(update_history=True)
   term.time_left.fill_(100.)
   reset=torch.zeros(N,dtype=torch.bool,device="cuda")
   v=[]
   for i in range(500 if scale==0 else 300):
    if i==150:
     robot.write_root_link_velocity_to_sim(robot.data.root_link_vel_w+kick*scale)
    reset |= env.step(policy(env.get_observations()))[2].bool().flatten()
    if i==299: reset6=reset.clone()
    if i>=100:
     v.append(probe.measure(raw))
   vel=torch.stack(v)
   vel[:,:,0]-=ref[:,0]
   def ok(a):
    return (a[:,:,:2].norm(dim=2).mean(0)<=.1)&(a[:,:,2].abs().mean(0)<=.2)
   pre=ok(vel[:50])
   end=ok(vel[150:200])&~reset6
   if scale==0:
    ids=slice(2*n,3*n)
    metrics=[]
    for start in [0,150,350]:
     u=vel[start:start+50,ids]
     metrics.append(dict(second=3+start//50,pass_velocity_only=int(ok(u).sum()),vx=float(u[:,:,0].mean()+.25),abs_vy=float(u[:,:,1].abs().mean()),abs_yaw=float(u[:,:,2].abs().mean())))
    long=dict(model=num,seed=seed,metrics=metrics,resets=int(reset[ids].sum()),final_pass=int((ok(vel[-50:,ids])&~reset[ids]).sum()))
    Path(f"{sys.argv[4]}/low_{seed}_{num}.json").write_text(json.dumps(long,indent=2))
    print("LOW",long,flush=True)
   counts=torch.stack([pre,reset6,end,pre&end],1).view(4,n,4).sum(1).tolist()
   print("RESULT",num,scale,counts,flush=True)
   results.append([num,scale,counts])
   (Path(sys.argv[4])/f'push_{seed}.json').write_text(json.dumps(results))
env.close()
