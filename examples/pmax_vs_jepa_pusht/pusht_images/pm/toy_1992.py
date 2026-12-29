"""Section 4.2 of the 1992 report, many independent runs at once.
Usage: weight_of_D online|batch steps lr init_scale runs lambda thru|nothru predictor_lr/lr
The report uses 10,000 presentations, lr 0.5, predictor lr 1.0 (ratio 2), weight 1 (epsilon 0.5), lambda 1.
thru: D also sends gradient through the inputs of the predictors."""
import itertools, sys, torch
torch.set_num_threads(1)
X=[x for x in itertools.product((0.,1.),repeat=4) if sum(x)!=2 and x[0]+x[1]!=x[2]+x[3]]; K={}
for x in X: K.setdefault((x[2]+x[3]>x[0]+x[1],sum(x)>2),[]).append(x)
C=torch.tensor([K[k] for k in K])                 # class, member, 4
lam=float(sys.argv[7]); thru=sys.argv[8]; pl=float(sys.argv[9]); w,mode,n,lr,s0,R=float(sys.argv[1]),sys.argv[2],int(sys.argv[3]),float(sys.argv[4]),float(sys.argv[5]),int(sys.argv[6]); torch.manual_seed(0)
P=lambda *s: (torch.randn(R,*s)*s0).requires_grad_()
A,a,Z,z=P(4,4),P(1,4),P(4,2),P(1,2); U,u,V,v=P(2,1,2),P(2,1,2),P(2,2,1),P(2,1,1)      # classifier; one predictor with 2 hidden units per output
T=lambda x: torch.sigmoid(torch.sigmoid(x@A+a)@Z+z)
def guess(y,q): U,u,V,v=q; o=y.flip(-1).transpose(1,2)[...,None]; return torch.sigmoid(torch.sigmoid(o@U+u)@V+v)[...,0].transpose(1,2)
B=1 if mode=='online' else 16; mb=torch.full((R,2),.5)
for t in range(n):
    k=torch.randint(4,(R,B)); y1,y2=T(C[k,torch.randint(2,(R,B))]),T(C[k,torch.randint(2,(R,B))]); y=torch.cat([y1,y2],1)
    lp=.5*2*(guess(y.detach(),(U,u,V,v))-y.detach()).pow(2).sum(-1).mean(1).sum(); gp=torch.autograd.grad(lp,(U,u,V,v))
    M=.5*2*(y1-y2).pow(2).sum(-1).mean(1); e=(guess(y if thru=='thru' else y.detach(),[q.detach() for q in (U,u,V,v)])-y).pow(2).sum(-1).mean(1)*2
    if mode=='online': mb=.95*mb+.05*y.detach().mean(1); pen=lam*((mb-.5)*y.mean(1)).sum(-1)*2
    else: pen=lam*(.5-y.mean(1)).pow(2).sum(-1)
    L=(M+w*(-.5*e+pen)).sum(); g=torch.autograd.grad(L,(A,a,Z,z))
    with torch.no_grad():
        for p,q in zip((U,u,V,v),gp): p-=pl*lr*q
        for p,q in zip((A,a,Z,z),g): p-=lr*q
with torch.no_grad(): Y=T(C.reshape(1,8,4).expand(R,-1,-1)).reshape(R,4,2,2)
wi=(Y[:,:,0]-Y[:,:,1]).abs().amax((1,2)); q=Y.mean(2); cl=torch.stack([torch.pdist(i).min() for i in q]); ok=(wi<.1)&(cl>.8)&((q-q.round()).abs().amax((1,2))<.1)
print(f'{mode:6s} init={s0} predictor_lr={pl*lr:g} weight={w:g} lambda={lam:g} {thru}: solved {int(ok.sum())}/{R}')
