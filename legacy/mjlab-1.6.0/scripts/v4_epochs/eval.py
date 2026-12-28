from pathlib import Path
import sys,os,copy,csv,json,torch,numpy as np
from dataclasses import asdict
import evaluate_little_white_v4_go2_flat as probe
from mjlab.tasks.velocity.config.little_white_v4.level import configure
import mujoco as mj
D=Path(os.environ['STEP_DIR'])
task="Mjlab-Velocity-Go2-Tracking-Flat-Little-White-V4"
cases=probe.CASES+[(f"fast{v}",(v,0.,0.)) for v in [1.2,1.4,1.6,1.8,2.]]+[("low",(.25,0.,0.))]
n=32
M=n*len(cases)
models=torch.load(D/'actors.pt',map_location='cuda',weights_only=False)
batches=[['base','E1','E2'],['E3','E4','E5']]
cfg=probe.load_env_cfg(task,play=True)
configure(cfg,8,2,play=True)
cfg.seed=20121
cfg.scene.num_envs=M*3
cfg.events={k:cfg.events[k] for k in ("reset_base","reset_robot_joints")}
cfg.episode_length_s=60
env=probe.RslRlVecEnvWrapper(probe.ManagerBasedRlEnv(cfg,device="cuda:0"),clip_actions=None)
runner=probe.MjlabOnPolicyRunner(env,asdict(probe.load_rl_cfg(task)),str(D),"cuda:0")
raw=env.unwrapped
t=raw.command_manager.get_term("twist")
robot=raw.scene['robot']
mj.mj_saveModel(raw.sim.mj_model,str(D/'flat.mjb'))
rows=[]
with torch.inference_mode():
 for group in batches:
  actors=[]
  for name in group:
   act=copy.deepcopy(runner.get_inference_policy(device='cuda:0'))
   act.load_state_dict(models[name])
   actors.append(act)
  torch.manual_seed(20121)
  env.reset()
  t.command.zero_()
  t.offset.zero_()
  t.time_left.fill_(100.)
  t.request[:]=torch.tensor([v for _,v in cases],device='cuda').repeat_interleave(n,0).repeat(3,1)
  t.goal[:]=0.
  t.goal.reshape(3,M)[:,-n:]=-.08
  reset=torch.zeros(3*M,dtype=torch.bool,device='cuda')
  series=[];legs=[]
  print(group,flush=True)
  for i in range(600):
   obs=env.get_observations()
   action=torch.cat([act(obs[j*M:(j+1)*M]) for j,act in enumerate(actors)])
   reset |= env.step(action)[2].bool().flatten()
   if i>=180:
    q=raw.sim.data.qpos.clone()
    q[:,:3]-=raw.scene.env_origins
    found=raw.scene['feet_ground_contact'].data.found.reshape(-1,4)
    legs.append(torch.cat([q,found],1).reshape(3,len(cases),n,-1)[:,[5,18],:4,:])
   if i>=400:series.append(torch.cat([probe.measure(raw),t.command],1))
  A=torch.stack(series).view(200,3,len(cases),n,6).cpu().numpy()
  R=reset.reshape(3,len(cases),n).cpu().numpy()
  L=torch.stack(legs).cpu().numpy()
  for j,name in enumerate(group):
   np.savez_compressed(D/(name+'.npz'),a=A[:,j],reset=R[j],legs=L[:,j])
   counts=[]
   for k,(label,cmd) in enumerate(cases):
    v=A[:,j,k,:,:3];ref=A[:,j,k,:,3:]
    xy=np.linalg.norm(v[:,:,:2]-ref[:,:,:2],axis=-1).mean(0)
    yaw=np.abs(v[:,:,2]-ref[:,:,2]).mean(0)
    other=(yaw<=.2)&~R[j,k]
    if cmd[:2]==(0.,0.):other &= np.linalg.norm(v[:,:,:2],axis=-1).mean(0)<=.05
    else:other &= (v[:,:,:2]*ref[:,:,:2]).sum(2).mean(0)>=.7*(ref[:,:,:2]**2).sum(2).mean(0)
    if cmd[2]:other &= (v[:,:,2]*ref[:,:,2]).mean(0)>=.7*(ref[:,:,2]**2).mean(0)
    passes=[int(((xy<=threshold)&other).sum()) for threshold in [.09,.1,.11,.12]]
    counts.append(passes[1])
    rows.append(dict(model=name,case=label,cmd=cmd[0],vx=v[:,:,0].mean(),vy=v[:,:,1].mean(),xy_mae=xy.mean(),xy_p95=np.percentile(np.linalg.norm(v[:,:,:2]-ref[:,:,:2],axis=-1),95),lateral_abs=np.abs(v[:,:,1]-ref[:,:,1]).mean(),yaw_mae=yaw.mean(),vx_sd=v[:,:,0].std(0).mean(),resets=R[j,k].sum(),pass09=passes[0],pass10=passes[1],pass11=passes[2],pass12=passes[3]))
   print(name,sum(counts[:13]),counts[13:],flush=True)
  with open(D/'detail.csv','w') as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
env.close()

