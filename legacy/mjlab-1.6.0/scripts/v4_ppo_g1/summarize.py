from pathlib import Path
import sys,json,csv,numpy as np
root=Path(sys.argv[1])
folder,=root.glob("level/*_G1")
gait={(int(r['model']),r['case']):r for r in csv.DictReader((root/'V4-gait.csv').open())}
resets=np.load(root/'gait.npy')[:,:,-1].reshape(600,5,40).sum((0,2))
out=[]
for idx,n in enumerate([4500,5000,5500,6000,6499]):
  seeds=[75031,75032,75033,85041]
  low=[json.loads((root/f'low_{s}_{n}.json').read_text()) for s in seeds]
  push=[json.loads((root/f'push_{s}.json').read_text()) for s in seeds]
  row={'model':n,'low10_pass_256':sum(x['final_pass'] for x in low),'low10_vx':round(np.mean([x['metrics'][-1]['vx'] for x in low]),4)}
  for scale in [1.5,2]:
    records=[r for seed in push for num,k,r in seed if num==n and k==scale]
    assert len(records)==4
    counts=np.sum(records,(0,1))
    row[f'reset_{scale}_1024']=int(counts[1])
    row[f'end_pass_{scale}_1024']=int(counts[2])
  for key in ['bounce_sd_mm','diag_match','duty_gap','abs_power_W','slip_mps']:
    row[key]=float(gait[n,'1.0'][key])
  row['min_rear_swing_mm']=min(float(gait[n,'low']['swing_peak_'+s]) for s in ['RL','RR'])
  row['gait_resets']=int(resets[idx])
  if n!=4500:
    doc=json.loads((folder/f'model_{n}.level.json').read_text())
    c=list(doc['cases'].values())
    assert len(c)==36
    for label,i,j in [('basic',11,24),('fast',24,29),('extreme',29,35)]:
      row[label]=sum(t['velocity_passes'] for t in c[i:j])
    row['height_mm']=max(x['height_mae_mm'] for x in c[:11])
    row['flat_resets']=sum(x['resets'] for x in c)
    row['pass']=all([not row['gait_resets'],not row['flat_resets'],row['basic']==416,row['fast']>=81,row['extreme']==192,row['height_mm']<=5,row['low10_pass_256']>=244,row['reset_1.5_1024']<=40,row['reset_2_1024']<=193,row['bounce_sd_mm']<=1.5,row['diag_match']>=90,row['duty_gap']<=5,row['min_rear_swing_mm']>=15])
  out.append(row)
with (root/'summary.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(out[-1]));w.writeheader();w.writerows(out)
print(out)

