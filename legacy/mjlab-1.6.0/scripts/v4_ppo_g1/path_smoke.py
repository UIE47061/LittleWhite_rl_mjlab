"""Test path resolution only. No optimizer steps or model validation."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys,runpy
with TemporaryDirectory() as tmp:
 root=Path(tmp)/"test"
 def fake(cmd,**kw):
  args=list(map(str,cmd))
  if args[0]=="train":dest=root/"tracking/little_white_v4_go2_tracking/t_Tracking_seed11/model_5000.pt"
  elif args[0]=="bash":
   assert Path(args[2]).exists()
   return
  elif "evaluate_v4_level" in args[1]:
   assert Path(args[2]).exists()
   return
  elif "phase1" in args[1]:
   name=args[-1]
   dest=root/f"tracking/little_white_v4_go2_tracking/t_{name}/model_{6000 if name=='phase1a' else 6500}.pt"
  elif "train_v4_level" in args[1]:
   i=int(args[-1])
   dest=root/("height/level/t_"+["C2A","C2B","C2C"][i])/f"model_{[1999,3998,6997][i]}.pt"
   if not i:
    t=root/"height/level/transfer/model_0.pt"
    t.parent.mkdir(parents=True);t.touch()
  else:
   assert Path(args[3]).exists()
   name=args[2]
   n=dict(small=1499,middle=2998,deep=4500,mixed=4500)[name]
   dest=root/f"distill/level/t_{name}/model_{n}.pt"
  dest.parent.mkdir(parents=True);dest.touch()
 with patch("subprocess.run",fake),patch.object(sys,'argv',['from_zero.py','--execute','--root',str(root)]):
  runpy.run_path(str(Path(__file__).with_name('from_zero.py')),run_name='__main__')
 print("Path smoke OK")
