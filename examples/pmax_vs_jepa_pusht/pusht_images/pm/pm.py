"""Predictability minimization as the discrimination term D of PMAX (Schmidhuber & Prelinger 1992, equations 8 and 9)."""
import torch
from torch import nn

class PM(nn.Module):
    """One small predictor per output unit. Each guesses its unit from all the other units and never sees its own."""
    def __init__(self, d, h=32, lam=1.):
        super().__init__(); self.lam = lam; g = lambda *s, n: nn.Parameter(torch.randn(*s) * n ** -.5)
        self.W, self.b = g(d, d, h, n=d), nn.Parameter(torch.zeros(d, 1, h)); self.V, self.c = g(d, h, 1, n=h), nn.Parameter(torch.zeros(d, 1, 1))
        self.register_buffer('mask', 1 - torch.eye(d)[:, :, None])
    def guess(self, y):                                         # y: (batch, d) in [0, 1]
        x = (y - .5)[None].expand(y.shape[1], -1, -1)
        return torch.sigmoid(torch.bmm(torch.tanh(torch.bmm(x, self.W * self.mask) + self.b), self.V) + self.c)[..., 0].T
    def predictor_loss(self, y): return (self.guess(y.detach()) - y.detach()).pow(2).mean()      # predictors minimize this
    def D(self, y):                                             # the encoder minimizes this: be unpredictable, average near 0.5
        P = dict(self.named_parameters()); [p.requires_grad_(False) for p in P.values()]
        e = (self.guess(y) - y).pow(2).mean(); [p.requires_grad_(True) for p in P.values()]
        return -.5 * e + .5 * self.lam * (.5 - y.mean(0)).pow(2).mean(), e.detach()
