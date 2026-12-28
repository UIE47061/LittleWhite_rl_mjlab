import sys,csv,json,os
from pathlib import Path
import numpy as np,mujoco as mj
root=Path(sys.argv[1])
def save(path,rows):
 with path.open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def peak(q):
 z=[]
 for pose in q:
  d.qpos[:]=pose[:19]
  mj.mj_fwdPosition(m,d)
  pos=d.geom_xpos[ids,2]
  axis=np.abs(d.geom_xmat[ids,8])
  lowest=pos-h*axis-r*np.sqrt(np.maximum(0,1-axis**2))
  lowest[:,3]=pos[:,3]-r[:,3]
  z.append(lowest.min(1)*1000)
 z=np.array(z)
 result=[]
 for j in range(2):
  off=q[:,21+j]==0
  edges=np.flatnonzero(np.diff(np.r_[False,off,False].astype(int))).reshape(-1,2)
  peaks=[z[s:e,j].max() for s,e in edges if s>0 and e<len(q) and e-s>=3]
  result.append(np.median(peaks) if peaks else 0)
 return result
out=[]
for label in ['shared','4525','4550','4575','4599']:
 D=root/label
 if not (D/'detail.csv').exists():continue
 m=mj.MjModel.from_binary_path(str(D/'flat.mjb'))
 d=mj.MjData(m)
 ids=np.array([m.geom('robot/'+x+'_Foot_collision').id for x in ['RL','RR']])[:,None]+np.arange(4)
 r,h=m.geom_size[ids,:2].transpose(2,0,1)
 rows=list(csv.DictReader((D/'detail.csv').open()))
 if len(rows)!=114:continue
 for name in ['base','E1','E2','E3','E4','E5']:
  c=[x for x in rows if x['model']==name]
  s=c[13:18]
  a=np.load(D/(name+'.npz'))
  l=a['legs']
  rl,rr=np.mean([peak(l[:,1,i]) for i in range(4)],0)
  v=a['a'][:,13:18]
  err=np.linalg.norm(v[:,:,:,:2]-v[:,:,:,3:5],axis=-1)
  out.append(dict(stage=label,model=name,basic=sum(int(x['pass10']) for x in c[:13]),fast=sum(int(x['pass10']) for x in s),fast11=sum(int(x['pass11']) for x in s),xy_mm_s=round(float(err.mean()*1000),2),xy95_mm_s=round(float(np.percentile(err,95)*1000),2),lateral_mm_s=round(float(np.abs(v[:,:,:,1]).mean()*1000),2),vx2=round(float(s[-1]['vx']),4),bounce_mm=round(float(l[:,0,:,2].std(0).mean()*1000),3),RL_mm=round(rl,2),RR_mm=round(rr,2),resets=int(a['reset'].sum())))
  print(*out[-1].values())
if out:save(root/'trend.csv',out)

