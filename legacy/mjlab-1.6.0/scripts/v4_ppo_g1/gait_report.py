from pathlib import Path
import numpy as np, mujoco as mj,csv
import sys
root=Path(sys.argv[1])
a=np.load(root/'gait.npy')
m=mj.MjModel.from_binary_path(str(root/'gait.mjb'))
d=mj.MjData(m)
g=np.array([m.geom('robot/'+x+'_Foot_collision').id for x in ['FR','FL','RL','RR']])
ids=g[:,None]+np.arange(4)
r,h=m.geom_size[ids,:2].transpose(2,0,1)
J=np.empty((3,m.nv))
lookup={int(v):i for i,z in enumerate(ids) for v in z}
def kine(q):
 d.qpos[:]=q[:19]
 d.qvel[:]=q[55:73]
 mj.mj_fwdPosition(m,d)
 pos=d.geom_xpos[ids]
 axis=abs(d.geom_xmat[ids,8])
 z=pos[:,:,2]-h*axis-r*np.sqrt(np.maximum(0,1-axis**2))
 z[:,3]=pos[:,3,2]-r[:,3]
 feet=(pos[:,0]-q[:3])@d.xmat[m.body('robot/base_link').id].reshape(3,3)
 slip=[]
 for c in d.contact:
  j=lookup.get(int(c.geom2),lookup.get(int(c.geom1)))
  if j is not None and c.dist<=0:
   mj.mj_jac(m,d,J,None,c.pos,m.geom_bodyid[g[j]])
   slip.append(np.linalg.norm(J[:2]@d.qvel))
 return np.r_[feet.T.ravel(),z.min(1),np.mean(slip) if slip else np.nan]
def rms(x):return np.sqrt(np.mean(x*x))
def analyse(q):
 co=q[:,73:77]>0
 F=q[:,27:31]
 duty=co.mean(0)*100
 diag=(co[:,0:2]==co[:,2:]).mean()*100
 trot=((co[:,0]==co[:,2])&(co[:,1]==co[:,3])&(co[:,0]!=co[:,1])).mean()*100
 phase=((np.arange(len(q))+1+180)[:,None]/30+np.array([0,.5,0,.5]))%1
 w,l,p,z=q[:,3:7].T
 roll=np.degrees(np.arctan2(2*(w*l+p*z),1-2*(l*l+p*p)))
 pitch=np.degrees(np.arcsin(np.clip(2*(w*p-z*l),-1,1)))
 k=np.stack([kine(u) for u in q])
 x,y,cl=k[:,:4],k[:,4:8],k[:,12:16]*1000
 freq=np.mean([np.argmax(abs(np.fft.rfft(s-s.mean()))[1:])+1 for s in cl.T])*50/len(q)
 hip=q[:,7:19:3]*[1,-1,-1,1]
 widths=np.array([y[:,1]-y[:,0],y[:,2]-y[:,3]])*1000
 clr=np.percentile(cl,95,axis=0)
 vel=q[:,61:73]
 lr=np.degrees(q[:,7:19].reshape(-1,4,3).mean(0))*[[1,1,1],[-1,1,1],[-1,1,1],[1,1,1]]
 if not q[:,19].any():freq=0
 vals=dict(vx=q[:,23].mean(),vy=q[:,24].mean(),yaw=q[:,26].mean(),height_mm=q[:,2].mean()*1000,bounce_sd_mm=q[:,2].std()*1000,roll_rms=rms(roll),pitch_rms=rms(pitch),diag_match=diag,exact_trot=trot,phase_match=100*((phase<.56)==co).mean(),flight=100*(~co.any(1)).mean(),cycle_hz=freq,duty_gap=duty.max()-duty.min(),width_F_mm=widths[0].mean(),width_R_mm=widths[1].mean(),width_sd=widths.std(1).mean(),front_hip_deg=np.degrees(hip[:,:2].mean()),rear_hip_deg=np.degrees(hip[:,2:].mean()),joint_LR_deg=np.abs(lr[[0,2]]-lr[[1,3]]).mean(),fore_aft_mm=(x[:,:2].mean()-x[:,2:].mean())*1000,foot_mid_mm=x.mean()*1000,clearance95_mm=clr.mean(),clearance_gap=clr.max()-clr.min(),slip_mps=np.nanmean(k[:,-1]),action_delta=rms(np.diff(q[:,43:55],axis=0)),joint_acc_rms=rms(np.diff(vel,axis=0)*50),abs_power_W=np.abs(q[:,31:43]*vel).sum(1).mean(),load99_N=np.percentile(F,99),front_load=100*F[:,:2].sum()/F.sum(),load_gap_N=np.ptp(F.mean(0)))
 for name,u in [('duty',duty),('load',F.mean(0)),('clear',clr),('hip',np.degrees(hip.mean(0))),('thigh',lr[:,1]),('calf',lr[:,2])]:
  for leg,v in zip(['FR','FL','RL','RR'],u):vals[name+'_'+leg]=v
 for i,side in enumerate(["RL","RR"]):
  edges=np.flatnonzero(np.diff(np.r_[False,~co[:,2+i],False].astype(int))).reshape(-1,2)
  peaks=[cl[s:e,2+i].max() for s,e in edges if s>0 and e<len(q) and e-s>=3]
  vals["swing_peak_"+side]=np.median(peaks) if peaks else 0.
 vals["reset_count"]=q[:,-1].sum()
 return vals
rows=[]
for ci,case in enumerate(['stand','0.4','0.6','1.0','1.4','1.8','2.0','low','high','low_reverse']):
 for j,n in enumerate([4500,5000,5500,6000,6499]):
  runs=[analyse(a[180:,j*40+4*ci+i]) for i in range(4)]
  row=dict(case=case,model=n,**{k:round(float(np.mean([s[k] for s in runs])),4) for k in runs[0]})
  rows.append(row)
  print(case,n,*[round(row[k],2) for k in list(row)[2:15]])
 with (root/'V4-gait.csv').open('w') as f:
  writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader();writer.writerows(rows)
