"""Side-by-side rollouts. Episodes shown: the first six of evaluation seed 42 (fixed before looking at outcomes)."""
import cv2,numpy as np,os,re,subprocess,sys  # RESULTS holds logs/ and videos/ written by eval.py
R=os.path.expanduser(os.environ.get('RESULTS','~/pusht-lewm-results'))+'/'; C=[('goal','Goal'),('p_grad_.09_18000_s0','Gradient into target'),('p_sg_.09_18000_s0','Stop-gradient'),('p_ema_.09_18000_s0','EMA target'),('pusht_lewm','LeWM (published)'),('random','Random actions')]
def succ(r,s=42,video=False):
    # clips of the two reference policies come from a rerun logged in evv_*; random actions are unseeded, so the runs differ
    k=f'evv_{r}' if video and not r.startswith('p_') else f'ev_{r}_{s}'
    t=open(f'{R}logs/{k}.log').read(); return [x=='True' for x in re.findall(r'True|False',t[t.rindex('episode_successes'):].split(']')[0])]
def clip(r,e,s=42):
    c=cv2.VideoCapture(f'{R}videos/{r}_{s}/env_{e}.mp4');o=[]
    while True:
        k,f=c.read()
        if not k:break
        o.append(f)
    assert len(o)==50,(r,e,len(o)); return np.stack(o)
def main(eps,out):
    eps=list(eps); P=222;G=10;H=40;L=22;W=len(C)*(P+G)+G;HT=H+len(eps)*(P+L+G)+G; HT+=HT%2
    F=np.full((50,HT,W,3),255,np.uint8); f=cv2.FONT_HERSHEY_SIMPLEX
    for j,(r,n) in enumerate(C):
        x=G+j*(P+G); ok=succ(r,video=True) if r!='goal' else None
        for i,e in enumerate(eps):
            y=H+i*(P+L+G); v=clip(C[1][0] if r=='goal' else r,e); a=v[:,17:17+P,(493 if r=='goal' else 17):][:,:,:P]
            F[:,y:y+P,x:x+P]=a
            t=f'episode {e}' if ok is None else ('success' if ok[e] else 'not solved')
            for k in range(50): cv2.putText(F[k],t,(x+4,y+P+16),f,.45,(90,90,90) if ok is None or not ok[e] else (60,120,0),1,cv2.LINE_AA)
        for k in range(50): cv2.putText(F[k],n,(x+2,26),f,.55,(30,30,30),1,cv2.LINE_AA)
    p=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{HT}','-r','10','-i','-','-vf','tpad=stop_mode=clone:stop_duration=2','-c:v','libx264','-crf','20','-pix_fmt','yuv420p',out+'.mp4'],stdin=subprocess.PIPE); p.communicate(F.tobytes()); assert p.returncode==0
    cv2.imwrite(out+'_last.png',F[-1])
if __name__=='__main__':
    main(range(6),R+'compare/first6_seed42')
