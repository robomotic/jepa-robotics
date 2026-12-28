"""Secondary check from the videos: overlap of block with goal block at the last frame, ignoring the pusher. 150 paired episodes."""
from iou import m
from render import *
I={}
for r,n in C[1:4]:
    v=[]
    for s in (42,1,2):
        for e in range(50):
            f=clip(r,e,s)[-1]; a,g=m(f[17:239,17:239]),m(f[17:239,493:715]); v.append((a&g).sum()/max(1,(a|g).sum()))
    I[n]=np.array(v)
for t in (.5,.6,.7,.8): print('IoU >',t,{n:f'{100*(v>t).mean():.0f}%' for n,v in I.items()})
print('mean IoU',{n:round(float(v.mean()),3) for n,v in I.items()})
rng=np.random.default_rng(0);i=rng.integers(0,150,(10000,150));g=I['Gradient into target']
for n in list(I)[1:]: d=(g-I[n])[i].mean(1); print('mean IoU diff vs',n,round(float((g-I[n]).mean()),3),np.percentile(d,[2.5,97.5]).round(3))
v=[]
for s in (42,1,2):
    for e in range(50):
        c=clip(C[1][0],e,s); a,g=m(c[0][17:239,255:477]),m(c[-1][17:239,493:715]); v.append((a&g).sum()/max(1,(a|g).sum()))
v=np.array(v); print('block left at start (first reference frame): IoU>.6',round(100*(v>.6).mean(),1),'mean',v.mean().round(3))
mv=v<.6
for n,q in I.items(): print('episodes that start below .6, n=',mv.sum(),n,'IoU>.6:',round(100*(q[mv]>.6).mean(),1))
