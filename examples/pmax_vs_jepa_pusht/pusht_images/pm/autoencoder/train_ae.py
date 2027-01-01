"""Gradient into target, with the auto-encoder of the 1992 PMAX report (section 2.2, equation 7) as the term D.
A small decoder rebuilds the input image from the outputs, which have no limit. Loss for the model: prediction error + weight * D.
Args: weight steps seed out lr. STOP=n ends after n steps of the schedule. OUT is the folder for pictures of the reconstructions."""
import os,sys,json,time,math,threading,queue,numpy as np,torch
D0=os.environ['LEWM_ROOT']; sys.path[:0]=[D0+'/le-wm',os.path.dirname(os.path.abspath(__file__))]; STOP=int(os.environ.get('STOP','0')); PIC=os.environ.get('OUT','.')
from hydra.utils import instantiate; from frames import Store; from torchvision.utils import save_image; nn=torch.nn
lam,steps,seed,out,LR=float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],float(sys.argv[5])
torch.manual_seed(seed); rng=np.random.default_rng(seed); torch.backends.cuda.matmul.allow_tf32=True
m=np.load(f'{D0}/meta.npz'); act=m['action']; ok=~np.isnan(act).any(1); act=((act-act[ok].mean(0))/act[ok].std(0)).astype(np.float32); act=np.nan_to_num(act)
ST=Store(D0); NW=16
def frame(r,buf): ST.read(int(r),buf)
starts=np.concatenate([np.arange(o,o+l-20+1) for o,l in zip(m['ep_offset'],m['ep_len']) if l>=20]); starts=starts[starts<=len(ST)-20]   # clips of 4 frames, frameskip 5, 4 action blocks
cfg=json.load(open(f'{D0}/swm/hf_pusht/config.json')); cfg['encoder']['image_size']=112
class Decoder(nn.Module):
    """192 outputs -> 7x7 -> 14 -> 28 -> 56 -> image of 112x112. Used only in training."""
    def __init__(self,d=192):
        super().__init__(); self.inp=nn.Linear(d,256*49); up=lambda a,b: nn.Sequential(nn.Upsample(scale_factor=2),nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(8,b),nn.GELU())
        self.net=nn.Sequential(nn.GroupNorm(8,256),nn.GELU(),up(256,128),up(128,64),up(64,32),nn.Conv2d(32,12,3,padding=1),nn.PixelShuffle(2))
    def forward(self,z): return self.net(self.inp(z).view(-1,256,7,7))
net=instantiate(cfg).cuda().train(); dec=Decoder().cuda()
PAR=[p for p in net.parameters()]; gn=lambda g: torch.sqrt(sum((x.float()**2).sum() for x in g if x is not None))
def norms(a,b): return [gn(torch.autograd.grad(q,PAR,retain_graph=True,allow_unused=True)).item() for q in (a,b)]
opt=torch.optim.AdamW([dict(params=net.parameters()),dict(params=dec.parameters())],lr=LR,weight_decay=1e-3); warm=max(1,steps//100)
sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda k:min(1,(k+1)/warm)*.5*(1+math.cos(math.pi*max(0,k-warm)/(steps-warm))))
idx=[rng.choice(starts,128) for _ in range(steps)]; qs=[queue.Queue(3) for _ in range(NW)]
def work(w):
    for k in range(w,steps,NW):
        i=np.sort(idx[k]); g=(i[:,None]+np.arange(0,20,5)); x=np.empty((512,112,112,3),np.uint8); [frame(r,memoryview(x[j]).cast('B')) for j,r in enumerate(g.ravel())]; x=x.reshape(128,4,112,112,3)
        a=act[i[:,None]+np.arange(20)].reshape(128,4,10); qs[w].put((torch.from_numpy(x).pin_memory(),torch.from_numpy(a).pin_memory()))
for w in range(NW): threading.Thread(target=work,args=(w,),daemon=True).start()
mu=torch.tensor([.485,.456,.406],device='cuda')[:,None,None]; sd=torch.tensor([.229,.224,.225],device='cuda')[:,None,None]
def save(name):
    d=f'{D0}/swm/checkpoints/{out}/{name}'; os.makedirs(d,exist_ok=True); json.dump(cfg,open(d+'/config.json','w')); torch.save(net.state_dict(),d+'/weights.pt')
def picture(x,h,name):
    os.makedirs(PIC,exist_ok=True); f=lambda q:(q[:32:4].float()*sd+mu).clamp(0,1); save_image(torch.cat([f(x),f(h)]),f'{PIC}/{out}_{name}.png',nrow=8)   # originals above, reconstructions below
log=[]; t0=time.time()
for k in range(steps):
    x,a=qs[k%NW].get(); x=(x.cuda(non_blocking=True).permute(0,1,4,2,3).float()/255-mu)/sd; a=a.cuda(non_blocking=True)
    with torch.autocast('cuda',torch.bfloat16):
        q=net.encode({'pixels':x,'action':a}); z=q['emb']; p=net.predict(z[:,:3],q['act_emb'][:,:3])
    h=dec(z.flatten(0,1).float())   # 32-bit: T4 cards are slow with 16-bit convolutions of this type
    v=x.flatten(0,1); pl=(p.float()-z[:,1:].float()).pow(2).mean(); D=(h.float()-v).pow(2).mean(); l=pl+lam*D; g1n=g2n=None
    if k==0: assert h.shape==v.shape and p.shape==z[:,1:].shape; print('outputs',tuple(z.shape),'reconstruction',tuple(h.shape),'decoder parameters',sum(q_.numel() for q_ in dec.parameters()),flush=True)
    assert torch.isfinite(l) or k%100, 'loss is not finite'
    if k%100==0 or k==steps-1: g1n,g2n=norms(pl,lam*D)
    opt.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); sch.step()   # the limit covers the model, not the decoder
    if k%100==0 or k==steps-1:
        with torch.no_grad():
            f=z.float().flatten(0,1); s_=f.std(0); var=(s_**2).mean().item(); med=v[::4].median(0).values; ob=(v-med).abs().amax(1,keepdim=True).expand_as(v)>.5   # pixels that belong to something that moves
            e=(h.float()-v)**2; rel=(e[ob].mean()/((med-v)**2)[ob].mean()).item(); s=torch.linalg.svdvals(f-f.mean(0)); s=s/s.sum(); er=float(torch.exp(-(s*s.clamp_min(1e-12).log()).sum()))
        r=dict(step=k,pred=pl.item(),D=D.item(),std=s_.mean().item(),pred_rel=pl.item()/max(var,1e-12),recon_obj_rel=rel,dead=(s_<.05*s_.max()).float().mean().item(),erank=er,grad_pred=g1n,grad_D=g2n,t=time.time()-t0); log.append(r); print(json.dumps(r),flush=True)
    if k==500: assert (time.time()-t0)/k<float(os.environ.get('MAXSEC','9')), 'too slow for the GPU time that is left'
    if (k+1)%3000==0 or k==steps-1 or k+1==STOP: picture(v,h,f'step{k+1}')
    if k+1==STOP: print('STOPPED'); os._exit(0)
    if (k+1)%3000==0 and k+1<steps: save(f'k{(k+1)//1000}')
save('final'); json.dump(log,open(f'{D0}/swm/checkpoints/{out}/log.json','w')); print('DONE')
