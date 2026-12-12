"""Development-only validation partition. Never uses final test tasks."""
from tune_n import *
import sys
if __name__=='__main__':
    torch.set_num_threads(1);r=random.Random(917);tr=json.loads((ROOT/'n_training.json').read_text());m=Model(ROOT/'stories260K-n.bin',tr['checkpoint_sha256']);print('step',tr['steps'],flush=True)
    for n in (1,4,8):
        for cond in (False,True):
            ts=unique(r,n,16,'val',cond)
            for mode in ('P','C'):
                out=evaluate(m,ts,mode);print(n,cond,mode,out['exact'],out['n'],out['failures'],flush=True)
