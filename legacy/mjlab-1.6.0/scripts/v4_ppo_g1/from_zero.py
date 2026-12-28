"""Replay the selected historical ancestry in a fresh output tree. No existing weights needed."""
from pathlib import Path
import subprocess,sys,os,json,hashlib,datetime
from argparse import ArgumentParser
p=ArgumentParser()
p.add_argument("--execute",action="store_true")
p.add_argument("--root",type=Path,default=Path("logs/rebuild_v4"))
args=p.parse_args()
base=args.root.resolve()
if not args.execute:
 print("Plan only: tracking 5000 -> phase1a 6000 -> phase1b 6500 -> transfer -> C2A/B/C 6997 + guided small/middle/deep/mixed -> mixed 4500 -> G1.")
 sys.exit()
base.mkdir(exist_ok=False,parents=True)
generated=base/"scripts"
generated.mkdir()
old=Path("scripts")
os.environ["PYTHONPATH"]=os.pathsep.join(map(str,[generated,old.resolve(),(old/"tools").resolve()]))
track=base/"tracking"
levels=base/"height"
distill=base/"distill"
task="Mjlab-Velocity-Go2-Tracking-Flat-Little-White-V4"
def run(label,*cmd):
 print(datetime.datetime.now(),label,cmd,flush=True)
 with (base/(label+".log")).open("w") as f:
  subprocess.run(list(map(str,cmd)),stdout=f,stderr=subprocess.STDOUT,check=True)
def record(label,f):
 assert f.is_file(),f
 with (base/"lineage.jsonl").open("a") as out:
  print(json.dumps(dict(stage=label,checkpoint=str(f),sha256=hashlib.sha256(f.read_bytes()).hexdigest())),file=out)
 return f
def select(root,pattern,n):
 folder,=root.glob(pattern)
 return record(folder.name,folder/f"model_{n}.pt")
def patch(name,subs):
 s=(old/name).read_text()
 for a,b in subs:
  assert a in s,a
  s=s.replace(a,b)
 compile(s,name,"exec")
 dest=generated/name
 dest.write_text(s)
 return dest
run("tracking","train",task,"--env.scene.num-envs","256","--agent.seed","11","--agent.run-name","Tracking_seed11","--log-root",track)
t=track/"little_white_v4_go2_tracking"
src=select(t,"*_Tracking_seed11",5000)
oldroot="logs/little_white_v4_overnight/20261213_005602"
for tag,prev,n in [("phase1a","2026-12-13_02-15-38_Tracking_seed11",6000),("phase1b","2026-12-13_11-32-26_phase1a_20261213_113223",6500)]:
 script=patch("train_v4_"+tag+".py",[(oldroot,str(track)),(prev,src.parent.name)])
 run(tag,sys.executable,script,"--name",tag)
 src=select(t,"*_"+tag,n)
patch("train_v4_phase1c.py",[("2026-12-13_12-16-32_phase1b_20261213_121629",src.parent.name)])
level=patch("train_v4_level.py",[])
for i,(label,n) in enumerate([("C2A",1999),("C2B",3998),("C2C",6997)]):
 run(label,sys.executable,level,levels,i)
 stand=select(levels/"level","*_"+label,n)
walk=distill/"level/transfer/model_0.pt"
walk.parent.mkdir(parents=True)
import shutil
shutil.copy2(levels/"level/transfer/model_0.pt",walk)
record("transfer",walk)
script=patch("train_v4_guided.py",[('log_root="logs/v4_distill"',f'log_root={str(distill)!r}'),('  guided.configure(',f'  guided.STAND=Path({str(stand)!r})\n  guided.WALK=Path({str(walk)!r})\n  guided.configure(')])
src=walk
for label,depth,mode,count,n in [("small",2,1,1500,1499),("middle",4,1,1500,2998),("deep",8,1,2000,4500),("mixed",8,2,2500,4500)]:
 run(label,sys.executable,script,label,src,depth,mode,count)
 src=select(distill/"level","*_"+label,n)
run("baseline_eval",sys.executable,old/"tools/evaluate_v4_level.py",src,8)
subprocess.run(["bash","scripts/v4_ppo_g1/all.sh",str(src)],check=True)

