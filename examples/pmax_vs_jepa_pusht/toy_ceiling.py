"""How high can the toy planner score with the true physics? 64 episodes, one seed, six planner settings."""
import sys; sys.dont_write_bytecode=True
import numpy as np, torch, controls as c, math
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
def run(a):
    name,H,S,steps,w,angw=a; torch.set_num_threads(1); np.random.seed(7); torch.manual_seed(7); c.H=H; n=64
    def pol(env,o):
        o=torch.tensor(o)
        def score(k):
            m=k.shape[1]; p,t=o[:,None,:2].expand(-1,m,-1),o[:,None,2:4].expand(-1,m,-1); th=torch.atan2(o[:,5],o[:,4])[:,None].expand(-1,m); J=0.
            for i in range(H):
                p,t,th=c.dyn(p,t,th,k[:,:,i],torch); q=(t**2).sum(-1)**.5+angw*th.abs()/math.pi; J=J+(q if w=='sum' else (q*H if i==H-1 else 0*q))
            return J
        return c.plan(score,n,S=S,K=max(16,S//16))
    r=c.evaluate(pol,n,0.,steps=steps); return name,r
J=[('as published H8 S128 25 steps',8,128,25,'sum',.35),('100 steps',8,128,100,'sum',.35),('H25 S1024 25 steps',25,1024,25,'sum',.35),('H25 S1024 final-cost only',25,1024,25,'final',.35),('H25 S1024 100 steps final',25,1024,100,'final',.35),('angle weight 1.0 in planner, H25 S1024 100 final',25,1024,100,'final',1.)]
if __name__=='__main__':
    with ProcessPoolExecutor(6,mp_context=mp.get_context('spawn')) as ex:
        for n,r in ex.map(run,J): print(f"{n:50s} SR={r['sr']:.0%} pos={r['pos']:.3f} ang={r['ang_deg']:.0f} (start SR {r['start_sr']:.0%})",flush=True)
