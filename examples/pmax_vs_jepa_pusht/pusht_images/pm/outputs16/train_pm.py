"""Gradient into target with outputs in [0,1]. reg = pm (predictability minimization) or sigb (SIGReg before the sigmoid). Args: reg weight steps seed out lr
Environment: CLIP=sep limits the gradient of the prediction loss and of D separately (norm 1 each) instead of their sum.
FSIG=1 computes the sigmoid in 32-bit floats. AMP=bf16|fp16 sets the precision of the rest. Frames come from frames.Store.
DIM sets the number of outputs (default 192). The width inside the encoder and the predictor stays 192. The code of the 10 action numbers also gets DIM values."""
import os,sys,json,copy,time,math,threading,queue,numpy as np,torch
D0=os.environ['LEWM_ROOT']; sys.path[:0]=[D0+'/le-wm',os.path.dirname(os.path.abspath(__file__))]; CLIP=os.environ.get('CLIP','joint'); FSIG=os.environ.get('FSIG','0')=='1'; AMP=dict(bf16=torch.bfloat16,fp16=torch.float16)[os.environ.get('AMP','bf16')]
from hydra.utils import instantiate; from pm import PM; from module import SIGReg; from frames import Store, FB
tgt,lam,steps,seed,out=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]; MOM=.996; LR=float(sys.argv[6]) if len(sys.argv)>6 else 5e-5
torch.manual_seed(seed); rng=np.random.default_rng(seed); torch.backends.cuda.matmul.allow_tf32=True
m=np.load(f'{D0}/meta.npz'); act=m['action']; ok=~np.isnan(act).any(1); act=((act-act[ok].mean(0))/act[ok].std(0)).astype(np.float32); act=np.nan_to_num(act)
ST=Store(D0); NW=16
def frame(r,buf): ST.read(int(r),buf)
starts=np.concatenate([np.arange(o,o+l-20+1) for o,l in zip(m['ep_offset'],m['ep_len']) if l>=20]); starts=starts[starts<=len(ST)-20]   # clips of 4 frames, frameskip 5, 4 action blocks
cfg=json.load(open(f'{D0}/swm/hf_pusht/config.json')); cfg['encoder']['image_size']=112; DIM=int(os.environ.get('DIM','192'))
if DIM!=192: cfg['projector']['output_dim']=cfg['pred_proj']['output_dim']=cfg['predictor']['input_dim']=cfg['action_encoder']['emb_dim']=DIM   # the predictor sizes its action input by input_dim too
for k in ('projector','pred_proj'): cfg[k]={'_target_':'torch.nn.Sequential','_args_':[cfg[k],{'_target_':'torch.nn.Sigmoid'}]}
assert tgt in ('pm','sigb')
class FS(torch.nn.Module):
    def forward(self,x): return x.float().sigmoid()
net=instantiate(cfg).cuda().train()
if FSIG: net.projector[1]=FS(); net.pred_proj[1]=FS()
PAR=[p for p in net.parameters()]; gn=lambda g: torch.sqrt(sum((x.float()**2).sum() for x in g if x is not None))
def parts(a,b):
    g1=torch.autograd.grad(a,PAR,retain_graph=True,allow_unused=True); g2=torch.autograd.grad(b,PAR,retain_graph=True,allow_unused=True); return g1,g2,gn(g1).item(),gn(g2).item()
scaler=torch.amp.GradScaler('cuda',enabled=AMP==torch.float16); reg=SIGReg().cuda(); raw={}; net.projector[1].register_forward_pre_hook(lambda m,a: raw.update(z=a[0])); pm=PM(DIM).cuda(); popt=torch.optim.Adam(pm.parameters(),lr=3e-3)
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
    d=f'{D0}/swm/checkpoints/{out}/{name}'; os.makedirs(d,exist_ok=True); json.dump(cfg,open(d+'/config.json','w')); torch.save(net.state_dict(),d+'/weights.pt')
log=[]; t0=time.time()
for k in range(steps):
    x,a=qs[k%NW].get(); x=(x.cuda(non_blocking=True).permute(0,1,4,2,3).float()/255-mu)/sd; a=a.cuda(non_blocking=True)
    with torch.autocast('cuda',AMP):
        q=net.encode({'pixels':x,'action':a}); z=q['emb']; p=net.predict(z[:,:3],q['act_emb'][:,:3])
        y=z[:,1:]
    pl=(p.float()-y.float()).pow(2).mean(); f=z.float().flatten(0,1); pe=torch.zeros(())
    if tgt=='pm':
        qe=pm.predictor_loss(f); popt.zero_grad(set_to_none=True); qe.backward(); popt.step(); sl,pe=pm.D(f); l=pl+lam*sl; A,Bq=pl,lam*sl
    else: sl=reg(raw['z'].float().view(128,4,-1).transpose(0,1)); l=pl/.0434+lam*sl; A,Bq=pl/.0434,lam*sl
    if k==0: assert z.shape==p.shape[:1]+(4,DIM) and p.shape[1:]==(3,DIM); print('outputs',tuple(z.shape),'predictions',tuple(p.shape),flush=True)
    opt.zero_grad(set_to_none=True); g1n=g2n=None
    if CLIP=='sep':
        assert AMP!=torch.float16; g1,g2,g1n,g2n=parts(A,Bq)
        for p_,a_,b_ in zip(PAR,g1,g2):
            if a_ is None and b_ is None: continue
            p_.grad=(0 if a_ is None else a_*min(1,1/(g1n+1e-6)))+(0 if b_ is None else b_*min(1,1/(g2n+1e-6)))
        opt.step()
    else:
        if k%100==0 or k==steps-1: _,_,g1n,g2n=parts(A,Bq)
        scaler.scale(l).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(),1.); scaler.step(opt); scaler.update()
    sch.step()
    if k%100==0 or k==steps-1:
        with torch.no_grad(): h=f.mean(0); sat=((f<.1)|(f>.9)).float().mean().item(); dead=(f.std(0)<.05).float().mean().item(); ex1=(f==1).float().mean().item(); ex0=(f==0).float().mean().item(); f=f-h; s=torch.linalg.svdvals(f); s=s/s.sum(); er=float(torch.exp(-(s*s.clamp_min(1e-12).log()).sum()))
        r=dict(step=k,pred=pl.item(),sig=sl.item(),std=f.std(0).mean().item(),erank=er,guess_err=pe.item(),saturated=sat,dead=dead,exact1=ex1,exact0=ex0,grad_pred=g1n,grad_D=g2n,t=time.time()-t0); log.append(r); print(json.dumps(r),flush=True)
    if (k+1)%3000==0 and k+1<steps: save(f'k{(k+1)//1000}')
save('final'); json.dump(log,open(f'{D0}/swm/checkpoints/{out}/log.json','w')); print('DONE')
