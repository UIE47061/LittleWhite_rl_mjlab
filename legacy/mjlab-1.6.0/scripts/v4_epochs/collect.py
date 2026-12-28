import torch,sys
from pathlib import Path
names=['base','E1','E2','E3','E4','E5']
models={}
for k,p in zip(names,sys.argv[2:],strict=True):
 if k!='base':assert f'/{k}/level/' in p
 models[k]=torch.load(p,map_location='cpu',weights_only=False)['actor_state_dict']
torch.save(models,Path(sys.argv[1])/'actors.pt')
