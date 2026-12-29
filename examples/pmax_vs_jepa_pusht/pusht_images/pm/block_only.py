"""Share of episodes whose block overlaps the goal block by more than 0.6 in the last video frame, ignoring the pusher.
Needs the clips written by eval.py, which are too large for this repository. RESULTS is the folder that holds them."""
import sys,os,cv2,numpy as np
from concurrent.futures import ProcessPoolExecutor as P
def m(p):
    h=cv2.cvtColor(p,cv2.COLOR_BGR2HSV); return (h[...,0]>95)&(h[...,0]<125)&(h[...,1]>25)&(h[...,1]<100)&(h[...,2]<215)&(h[...,2]>120)
def f(a):
    c=cv2.VideoCapture(a); o=None; n=0
    while True:
        k,x=c.read()
        if not k: break
        o=x; n+=1
    assert n==50,(a,n); a,g=m(o[17:239,17:239]),m(o[17:239,493:715]); return (a&g).sum()/max(1,(a|g).sum())
R=os.path.expanduser(os.environ.get('RESULTS','~/pusht-lewm-results'))+'/'
if __name__=='__main__':
    with P(8) as ex:
        for r in ['p_grad_.09_18000_s0']+[f'sig_s{i}' for i in (1,2)]+[f'sigb_s{i}' for i in range(3)]+[f'pm_w54.8_s{i}' for i in range(3)]:
            fs=[(R+f'videos/{r}_{s}/' if r[:2]=='p_' else R+f'pm/videos/{r}_final_{s}/')+f'env_{e}.mp4' for s in (42,1,2) for e in range(50)]
            v=np.array(list(ex.map(f,fs))); print(r,'overlap>.6: %.1f%%  mean %.3f'%(100*(v>.6).mean(),v.mean()),flush=True)
