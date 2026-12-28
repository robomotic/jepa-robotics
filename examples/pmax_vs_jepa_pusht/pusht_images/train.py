"""LeWM pilot: same architecture and loss as lucas-maes/le-wm, one switch for the target. Args: target lambda steps seed out"""
import os; ROOT=os.path.expanduser(os.environ.get('LEWM_ROOT','~/lewm'))  # holds le-wm/, swm/ (STABLEWM_HOME), px112.u8, meta.npz
import sys,json,copy,time,math,threading,queue,numpy as np,torch
sys.path.insert(0,ROOT+'/le-wm')
from hydra.utils import instantiate; from module import SIGReg
from stable_worldmodel.wm.utils import save_pretrained
import os
tgt,lam,steps,seed,out=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]; MOM=.996; LR=float(sys.argv[6]) if len(sys.argv)>6 else 5e-5
torch.manual_seed(seed); rng=np.random.default_rng(seed); torch.backends.cuda.matmul.allow_tf32=True
m=np.load(ROOT+'/meta.npz'); act=m['action']; ok=~np.isnan(act).any(1); act=((act-act[ok].mean(0))/act[ok].std(0)).astype(np.float32); act=np.nan_to_num(act)
FB=112*112*3; fd=os.open(ROOT+'/px112.u8',os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_RANDOM); NW=16
def frame(r,buf): os.preadv(fd,[buf],int(r)*FB)
starts=np.concatenate([np.arange(o,o+l-20+1) for o,l in zip(m['ep_offset'],m['ep_len']) if l>=20])   # clips of 4 frames, frameskip 5, 4 action blocks
cfg=json.load(open(ROOT+'/swm/hf_pusht/config.json')); cfg['encoder']['image_size']=112
net=instantiate(cfg).cuda().train(); reg=SIGReg().cuda()
T=copy.deepcopy(torch.nn.ModuleDict(dict(e=net.encoder,p=net.projector))).requires_grad_(False)
opt=torch.optim.AdamW(net.parameters(),lr=LR,weight_decay=1e-3); warm=max(1,steps//100)
sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda k:min(1,(k+1)/warm)*.5*(1+math.cos(math.pi*max(0,k-warm)/(steps-warm))))
idx=[rng.choice(starts,128) for _ in range(steps)]; qs=[queue.Queue(3) for _ in range(NW)]
def work(w):
    for k in range(w,steps,NW):
        i=np.sort(idx[k]); g=(i[:,None]+np.arange(0,20,5)); x=np.empty((512,112,112,3),np.uint8); [frame(r,memoryview(x[j]).cast('B')) for j,r in enumerate(g.ravel())]; x=x.reshape(128,4,112,112,3)
        a=act[i[:,None]+np.arange(20)].reshape(128,4,10); qs[w].put((torch.from_numpy(x).pin_memory(),torch.from_numpy(a).pin_memory()))
for w in range(NW): threading.Thread(target=work,args=(w,),daemon=True).start()
mu=torch.tensor([.485,.456,.406],device='cuda')[:,None,None]; sd=torch.tensor([.229,.224,.225],device='cuda')[:,None,None]
def save(name):
    d=ROOT+f'/swm/checkpoints/{out}/{name}'; os.makedirs(d,exist_ok=True); json.dump(cfg,open(d+'/config.json','w')); torch.save(net.state_dict(),d+'/weights.pt')
log=[]; t0=time.time()
for k in range(steps):
    x,a=qs[k%NW].get(); x=(x.cuda(non_blocking=True).permute(0,1,4,2,3).float()/255-mu)/sd; a=a.cuda(non_blocking=True)
    with torch.autocast('cuda',torch.bfloat16):
        q=net.encode({'pixels':x,'action':a}); z=q['emb']; p=net.predict(z[:,:3],q['act_emb'][:,:3])
        if tgt=='ema':
            with torch.no_grad(): y=T['p'](T['e'](x[:,1:].flatten(0,1),interpolate_pos_encoding=True).last_hidden_state[:,0]).view(128,3,-1)
        else: y=z[:,1:] if tgt=='grad' else z[:,1:].detach()
    pl=(p.float()-y.float()).pow(2).mean(); sl=reg(z.float().transpose(0,1)); l=pl+lam*sl
    opt.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); sch.step()
    if tgt=='ema':
        with torch.no_grad():
            for o_,t_ in zip([*net.encoder.parameters(),*net.projector.parameters()],T.parameters()): t_.lerp_(o_,1-MOM)
    if k%100==0 or k==steps-1:
        with torch.no_grad(): f=z.float().flatten(0,1); f=f-f.mean(0); s=torch.linalg.svdvals(f); s=s/s.sum(); er=float(torch.exp(-(s*s.clamp_min(1e-12).log()).sum()))
        r=dict(step=k,pred=pl.item(),sig=sl.item(),std=f.std(0).mean().item(),erank=er,t=time.time()-t0); log.append(r); print(json.dumps(r),flush=True)
    if (k+1)%3000==0 and k+1<steps: save(f'k{(k+1)//1000}')
save('final'); json.dump(log,open(ROOT+f'/swm/checkpoints/{out}/log.json','w')); print('DONE')
