"""Ridge probe of block pose from latents, and error of 25-step open-loop latent prediction read out through that probe."""
import os; ROOT=os.path.expanduser(os.environ.get('LEWM_ROOT','~/lewm'))  # holds le-wm/, swm/ (STABLEWM_HOME), px112.u8, meta.npz
import sys,json,h5py,hdf5plugin,numpy as np,torch
import stable_worldmodel as swm
H=h5py.File(ROOT+'/swm/datasets/pusht_expert_train.h5'); S=H['state'][:]; M=np.load(ROOT+'/meta.npz'); A=M['action']; ok=~np.isnan(A).any(1); A=np.nan_to_num((A-A[ok].mean(0))/A[ok].std(0)).astype(np.float32)
px=np.memmap(ROOT+'/px112.u8',np.uint8,'r',shape=(len(A),112,112,3)); rng=np.random.default_rng(123)
E=rng.permutation(len(M['ep_len'])); E=E[M['ep_len'][E]>=30]; st=np.array([M['ep_offset'][e]+rng.integers(0,M['ep_len'][e]-26) for e in E[:4500]]); order=np.argsort(st); st=st[order]; tr=rng.random(len(st))<.67
mu=torch.tensor([.485,.456,.406]).view(3,1,1).cuda(); sd=torch.tensor([.229,.224,.225]).view(3,1,1).cuda()
def lab(i): s=S[i]; return np.stack([s[:,0],s[:,1],s[:,2],s[:,3],np.cos(s[:,4]),np.sin(s[:,4])],1).astype(np.float64)
@torch.no_grad()
def run(name):
    big=name=='pusht/lewm'; m=swm.wm.utils.load_pretrained(name).cuda().eval(); m.interpolate_pos_encoding=True; src=H['pixels'] if big else px
    def enc(ix):
        out=[]
        for a in range(0,len(ix),250):
            x=torch.from_numpy(np.stack([src[int(i)] for i in ix[a:a+250]])).cuda().permute(0,3,1,2).float(); x=(x/255-mu)/sd
            out.append(m.encode({'pixels':x[:,None]})['emb'][:,0].float())
        return torch.cat(out)
    z0,z1=enc(st),enc(st+25); act=torch.from_numpy(A[st[:,None]+np.arange(25)].reshape(len(st),5,10)).cuda(); ae=m.action_encoder(act).float(); z=z0[:,None]
    for t in range(5): z=torch.cat([z,m.predict(z[:,-3:],ae[:,max(0,t-2):t+1])[:,-1:].float()],1)
    Z=np.concatenate([z0[tr].cpu(),z1[tr].cpu()]).astype(np.float64); Y=np.concatenate([lab(st[tr]),lab(st[tr]+25)]); m0,s0,y0=Z.mean(0),Z.std(0)+1e-6,Y.mean(0); X=(Z-m0)/s0
    B=np.linalg.solve(X.T@X+10*np.eye(X.shape[1]),X.T@(Y-y0)); f=lambda q:((q.cpu().numpy().astype(np.float64)-m0)/s0)@B+y0
    te=~tr; T=lab(st[te]+25); P,Q=f(z1[te]),f(z[te,-1]); r2=1-((P-T)**2).sum(0)/((T-T.mean(0))**2).sum(0)
    ang=lambda a,b: np.degrees(np.abs(np.angle(np.exp(1j*(np.arctan2(a[:,5],a[:,4])-np.arctan2(b[:,5],b[:,4])))))); d=lambda a,b: np.linalg.norm(a[:,2:4]-b[:,2:4],axis=1); C=lab(st[te]); mv=d(C,T)>20
    print(json.dumps(dict(model=name,n_test=int(te.sum()),r2_block_xy=round(float(r2[2:4].mean()),3),r2_angle=round(float(r2[4:].mean()),3),block_err_read=round(float(d(P,T).mean()),1),block_err_pred25=round(float(d(Q,T).mean()),1),block_err_pred25_moved=round(float(d(Q,T)[mv].mean()),1),no_motion_moved=round(float(d(C,T)[mv].mean()),1),ang_err_pred25=round(float(ang(Q,T).mean()),1),no_motion_ang=round(float(ang(C,T).mean()),1))),flush=True)
for n in sys.argv[1:]: run(n)
