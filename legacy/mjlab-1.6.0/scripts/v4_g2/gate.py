import csv,json,sys,numpy as np
from pathlib import Path
stage=Path(sys.argv[1])
mode=sys.argv[2]
models=[Path(f) for f in sys.argv[3:]]
gait={(r["model"],r["case"]):r for r in csv.DictReader((stage/"V4-gait.csv").open())}
resets=np.load(stage/"gait.npy")[:,:,-1].reshape(600,len(models),40).sum((0,2))
rows=[]
passed=[]
for i,p in enumerate(models):
 n=p.stem.split('_')[-1]
 data=json.loads(p.with_suffix(".level.json").read_text())
 c=list(data['cases'].values())
 assert len(c)==36
 r=dict(checkpoint=str(p))
 for k,x,y in [('basic',11,24),('fast',24,29),('extreme',29,35)]:
  r[k]=sum(z['velocity_passes'] for z in c[x:y])
 r['flat_resets']=sum(z['resets'] for z in c)
 r['height_mm']=max(z['height_mae_mm'] for z in c[:11])
 r['gait_resets']=int(resets[i])
 for k in ('bounce_sd_mm','diag_match','duty_gap','abs_power_W','slip_mps'):
  r[k]=float(gait[n,'1.0'][k])
 for k in ('swing_peak_RL','swing_peak_RR'):
  r[k]=float(gait[n,'low'][k])
 gates=dict(basic=r['basic']==416,fast=r['fast']>=81,extreme=r['extreme']==192,
  flat=r['flat_resets']==0,height=r['height_mm']<=5,gait=r['gait_resets']==0,
  bounce=r['bounce_sd_mm']<=1.5,diag=r['diag_match']>=90,duty=r['duty_gap']<=5,
  rear=min(r['swing_peak_RL'],r['swing_peak_RR'])>=15)
 if mode=='final' and all(gates.values()):
  seeds=[75031,75032,75033,85041]
  r['low10']=sum(json.loads((stage/f'low_{s}_{n}.json').read_text())['final_pass'] for s in seeds)
  gates['low10']=r['low10']>=244
  push=[json.loads((stage/f'push_{s}.json').read_text()) for s in seeds]
  for scale,limit in [(1.5,40),(2,193)]:
   v=[row for seed in push for model,k,row in seed if str(model)==n and k==scale]
   assert len(v)==4
   counts=np.sum(v,(0,1))
   r[f'resets_{scale}']=int(counts[1])
   r[f'end_pass_{scale}']=int(counts[2])
   gates[str(scale)]=bool(counts[1]<=limit)
 r['failed']=[k for k,v in gates.items() if not v]
 if not r['failed']:passed.append(r)
 rows.append(r)
 print(n,r['basic'],r['fast'],r['extreme'],r['failed'])
(stage/(mode+'.json')).write_text(json.dumps(rows,indent=2,allow_nan=False))
with (stage/(mode+'.csv')).open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
 w.writeheader();w.writerows(rows)
if mode=='screen':
 (stage/'shortlist').write_text(''.join(x['checkpoint']+'\n' for x in passed))
elif passed:
 best=max(passed,key=lambda x:(x['end_pass_1.5']+x['end_pass_2'],x['fast'],-x['bounce_sd_mm']))
 (stage/'selected').write_text(best['checkpoint']+'\n')

