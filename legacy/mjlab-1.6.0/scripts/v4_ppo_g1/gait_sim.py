from pathlib import Path
import os
os.environ['MUJOCO_GL']='egl'
import numpy as np, torch, mujoco as mj, imageio.v2 as io
from PIL import Image,ImageFont,ImageDraw
src=Path("scripts/tools/evaluate_v4_level.py").read_text()
exec(src[:src.index('p = Path(sys.argv')])
root=Path(sys.argv[1])
cfg=probe.load_env_cfg(task,play=True)
configure(cfg,8,2,play=True)
cfg.seed=20121
cfg.episode_length_s=240
cfg.scene.num_envs=200
cfg.events={k:cfg.events[k] for k in ("reset_base","reset_robot_joints")}
cfg.events['reset_base'].params['pose_range']={'yaw':(0.,0.)}
exec(src[src.index("env = probe.Rsl"):src.index("runner.load")].replace("str(p.parent)","str(root)"))
raw=env.unwrapped
t=raw.command_manager.get_term('twist')

import copy,json
t.cfg.resampling_time_range=(240.,240.)
actors=[]
folder,=root.glob("level/*_G1")
for num in [4500,5000,5500,6000,6499]:
 p=(root/"level/input/model_4500.pt") if num==4500 else folder/f"model_{num}.pt"
 print(p)
 runner.load(str(p),map_location="cuda:0")
 actors.append(copy.deepcopy(runner.get_inference_policy(device="cuda:0")))
cases=[(0,0),(0,.4),(0,.6),(0,1.),(0,1.4),(0,1.8),(0,2.),(-8,.25),(2,.4),(-8,-.2)]
robot=raw.scene['robot']
rows=[]
with torch.inference_mode():
 env.reset()
 ref=torch.tensor(cases,device='cuda').repeat_interleave(4,0).repeat(5,1)
 t.command.zero_()
 t.goal[:]=ref[:,0]*.01
 t.request.zero_()
 t.request[:,0]=ref[:,1]
 t.time_left.fill_(240.)
 print('reset',cfg.events,raw.step_dt)
 q=raw.sim.data.qpos.clone()
 q[:,:3]-=raw.scene.env_origins
 print('init diff',q.std(0))
 raw.observation_manager.compute(update_history=True)
 for i in range(600):
  obs=env.get_observations()
  act=torch.cat([policy(obs[k*40:(k+1)*40]) for k,policy in enumerate(actors)])
  _,_,done,_=env.step(act)
  q=raw.sim.data.qpos.clone()
  q[:,:3]-=raw.scene.env_origins
  c=raw.scene['feet_ground_contact'].data
  rows.append(torch.cat([q,t.command,t.offset[:,None],robot.data.root_link_lin_vel_b,robot.data.root_link_ang_vel_w[:,2:3],c.force[...,2].abs(),robot.data.qfrc_actuator,act,raw.sim.data.qvel.clone(),c.found.reshape(200,4).float(),done.reshape(200,1).float()],1))
  if i%100==0:print(i)
 a=torch.stack(rows).cpu().numpy()
 print(a.shape,'resets',a[:,:,-1].sum())
 np.save(root/'gait.npy',a)
 mj.mj_saveModel(raw.sim.mj_model,str(root/'gait.mjb'))
env.close()
