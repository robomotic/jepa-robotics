"""Success rates and paired differences from success.csv. The bootstrap covers episodes only; each model was trained once."""
import csv,itertools,numpy as np
N={'random':'Random actions','p_sg_.09_18000_s0':'Stop-gradient','p_ema_.09_18000_s0':'EMA target','p_grad_.09_18000_s0':'Gradient into target','pusht_lewm':'LeWM (published)'}
R=list(csv.DictReader(open('success.csv'))); D={n:np.array([int(r['success']) for r in R if r['model']==k]) for k,n in N.items()}
for n,v in D.items(): assert len(v)==150; print(f'{n:22s} {v.sum():3d}/150 {100*v.mean():5.1f}%')
i=np.random.default_rng(0).integers(0,150,(10000,150))
for a,b in itertools.combinations(list(D)[::-1],2):
    d=D[a]-D[b]; q=np.percentile(100*d[i].mean(1),[2.5,97.5]); print(f'{a} - {b}: {100*d.mean():+.1f} [{q[0]:.1f}, {q[1]:.1f}]')
