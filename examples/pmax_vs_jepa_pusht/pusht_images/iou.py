"""Do the success labels agree with the last video frame? Overlap (IoU) of the block with the goal block."""
from render import *
def m(p):
    h=cv2.cvtColor(p,cv2.COLOR_BGR2HSV); return (h[...,0]>95)&(h[...,0]<125)&(h[...,1]>25)&(h[...,1]<100)&(h[...,2]<215)&(h[...,2]>120)
print('block pixels, sample',m(clip('pusht_lewm',0)[-1][17:239,493:715]).sum())
for r,n in C[1:]:
    k=np.array(succ(r,video=True)); I=[]
    for e in range(50):
        f=clip(r,e)[-1]; a,g=m(f[17:239,17:239]),m(f[17:239,493:715]); I.append((a&g).sum()/(a|g).sum())
    I=np.array(I); print(f'{n:22s} success n={k.sum()} median {np.median(I[k]):.2f} min {I[k].min():.2f} | failed median {np.median(I[~k]):.2f} max {I[~k].max():.2f}')
