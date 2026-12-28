import hashlib,json,shutil,sys
from pathlib import Path
root=Path(sys.argv[1])
archive=root/'provenance'
archive.mkdir(exist_ok=True)
steps=[]
def note(label,pattern,n,parent):
 folders=list(Path('logs').glob(pattern))
 assert len(folders)==1,(label,folders)
 d=folders[0]
 f=d/f'model_{n}.pt'
 folder=archive/label
 folder.mkdir(exist_ok=True)
 if (d/'params').exists():shutil.copytree(d/'params',folder,dirs_exist_ok=True)
 record=dict(stage=label,parent=parent,path=str(f),sha256=hashlib.sha256(f.read_bytes()).hexdigest())
 steps.append(record)
t='little_white_v4_overnight/20261213_005602/little_white_v4_go2_tracking/'
note("tracking",t+"*_Tracking_seed11",5000,[])
note("1A",t+"*_phase1a_20261213_113223",6000,["tracking"])
note("1B",t+"*_phase1b_20261213_121629",6500,["1A"])
h='v4_level/20261213_131946/level/'
note("transfer",h+"transfer",0,["1B"])
for label,n,parent in [('C2A',1999,'transfer'),('C2B',3998,'C2A'),('C2C',6997,'C2B')]:note(label,h+'*_'+label,n,[parent])
note("walk","v4_distill/level/transfer",0,["1B"])
for label,n,parent in [('small',1499,'walk'),('middle',2998,'small'),('deep',4500,'middle'),('mixed',4500,'deep')]:
 note(label,"v4_distill/level/*155443_"+label,n,[parent,"C2C","walk"])
note("robust","v4_distill/level/*185827",7000,["mixed"])
note("balance","v4_distill/level/*194335",7400,["robust"])
note("G1_input",str(root.relative_to('logs'))+"/level/input",4500,["mixed"])
assert steps[-1]["sha256"]==steps[-4]["sha256"]
shutil.copytree(next(root.glob('level/*_G1/params')),archive/"G1",dirs_exist_ok=True)
(archive/'lineage.json').write_text(json.dumps(steps,indent=2))
for f in ['git.txt','changes.txt','packages.txt','machine.txt','input.sha256','source.tar.gz']:
 shutil.copy2(root/f,archive/f)
print(len(steps),'verified checkpoints')

