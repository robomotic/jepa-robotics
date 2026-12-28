import os; ROOT=os.path.expanduser(os.environ.get('LEWM_ROOT','~/lewm'))  # holds le-wm/, swm/ (STABLEWM_HOME), px112.u8, meta.npz
import h5py,hdf5plugin,numpy as np,torch,time
from torchvision.transforms.v2.functional import resize
f=h5py.File(ROOT+'/swm/datasets/pusht_expert_train.h5'); d=f['pixels']; n=len(d)
o=np.memmap(ROOT+'/px112.u8',np.uint8,'w+',shape=(n,112,112,3)); t=time.time()
np.savez(ROOT+'/meta.npz',action=f['action'][:],ep=f['episode_idx'][:],ep_len=f['ep_len'][:],ep_offset=f['ep_offset'][:])
B=1000
for i in range(0,n,B):
    x=torch.from_numpy(d[i:i+B]).cuda().permute(0,3,1,2).float()
    o[i:i+B]=resize(x,[112,112],antialias=True).round().clamp(0,255).byte().permute(0,2,3,1).cpu().numpy()
    if i%100000==0: print(i,round(time.time()-t),flush=True)
o.flush(); print('DONE',time.time()-t)
