"""Controls for the PMAX-style vs JEPA-style proxy benchmark (notebooks v1-v4).

Environment, networks, losses, optimiser and CEM planner are transcribed from
pmax_vs_jepa_pusht_v4_head2head.ipynb. What is new: do-nothing / random / true-dynamics
baselines, a target-type x regularizer-weight factorial, checkpoints, and fresh seeds.

Fixed before running:
  primary   = clean success rate at 1000 steps, 'grad_strong' (v4 PMAX) vs 'ema_weak'
              (v4 JEPA+VICReg), seeds 100-109, 256 episodes per seed.
              Noisy observations are evaluated at 1000 steps only.
  secondary = everything else.

  python controls.py repro      # v4 protocol, seeds 42-44, 128 episodes
  python controls.py controls   # seeds 100-109, 256 episodes, checkpoints
  python controls.py baselines  # no learned model
Each writes <mode>.csv next to this file. Needs numpy and torch; CPU is fine.
"""
import copy, csv, math, os, sys
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
H, OBS, ACT, LAT, BATCH, LR = 8, 8, 2, 64, 128, 3e-4
CHUNK = 2

# name: (target type, variance weight, covariance weight, isotropy weight, smoothness weight)
# Notebook equivalents: PMAX(ac, cov) = (ac, ac*cov); JEPA+VICReg(reg) = (reg, reg*0.04);
# the notebook's "VISReg"(reg) = (reg, reg*0.04, reg*0.5, reg*0.1).
ARMS = {
    'grad_strong':   ('grad', 2.0, 0.4,   0.0, 0.0),   # v4 PMAX (ac=2.0, cov=0.2)
    'grad_weak':     ('grad', 0.2, 0.008, 0.0, 0.0),
    'sg_strong':     ('sg',   2.0, 0.4,   0.0, 0.0),
    'sg_weak':       ('sg',   0.2, 0.008, 0.0, 0.0),
    'ema_strong':    ('ema',  2.0, 0.4,   0.0, 0.0),
    'ema_weak':      ('ema',  0.2, 0.008, 0.0, 0.0),   # v4 JEPA+VICReg (ema=0.99, reg=0.2)
    'ema_visreg_nb': ('ema',  0.2, 0.008, 0.1, 0.02),  # v4 "JEPA+VISReg"
    'ema_only':      ('ema',  0.0, 0.0,   0.0, 0.0),   # EMA 0.99, no regularizer
    'grad_none':     ('grad', 0.0, 0.0,   0.0, 0.0),   # collapse check
}

class Env:
    def __init__(s, n, noise=0.0): s.n, s.noise = n, noise; s.reset()
    def reset(s):
        n = s.n; s.goal = np.zeros((n, 2), np.float32)
        s.t = np.random.uniform(-.4, .4, (n, 2)).astype(np.float32)
        s.th = np.random.uniform(-math.pi, math.pi, (n,)).astype(np.float32)
        s.p = s.t + np.random.uniform(-.35, .35, (n, 2)).astype(np.float32)
        return s.obs()
    def obs(s):
        o = np.concatenate([s.p, s.t, np.cos(s.th)[:, None], np.sin(s.th)[:, None], s.goal], -1).astype(np.float32)
        return o + np.random.normal(0, s.noise, o.shape).astype(np.float32) if s.noise > 0 else o
    def cost(s): return np.linalg.norm(s.t, axis=-1) + .35 * np.abs(s.th) / math.pi
    def step(s, a):
        s.p, s.t, s.th = dyn(s.p, s.t, s.th, a, np)
        return s.obs(), s.cost()

def dyn(p, t, th, a, xp):
    """Transition of PlanarPushTProxy, for numpy or torch arrays."""
    act = (a.clip(-1, 1)) * .15
    p = (p + act).clip(-1.2, 1.2)
    rel = t - p
    c = ((rel ** 2).sum(-1) ** .5 < .28)
    c = c.astype(np.float32) if xp is np else c.float()
    t = (t + c[..., None] * act * .65).clip(-1, 1)
    cross = rel[..., 0] * act[..., 1] - rel[..., 1] * act[..., 0]
    return p, t, (th + c * cross * 1.8 + math.pi) % (2 * math.pi) - math.pi

def mlp(i, o): return nn.Sequential(nn.Linear(i, 256), nn.SiLU(), nn.Linear(256, o))

class Model(nn.Module):
    def __init__(s, arm, ema=.99):
        super().__init__(); s.kind, s.vw, s.cw, s.iw, s.sw = ARMS[arm]; s.ema = ema
        s.enc = mlp(OBS, LAT); s.tgt = copy.deepcopy(s.enc).requires_grad_(False); s.pr = mlp(LAT + ACT, LAT)
    def pred(s, z, a): return s.pr(torch.cat([z, a], -1))
    def loss(s, o, a):
        z = s.enc(o)
        y = z if s.kind == 'grad' else z.detach() if s.kind == 'sg' else s.tgt(o).detach()
        c, l = z[:, 0], 0.
        for t in range(H): c = s.pred(c, a[:, t]); l = l + F.mse_loss(c, y[:, t + 1])
        l = l / H
        f = z.reshape(-1, LAT); f = f - f.mean(0, keepdim=True)
        if s.vw:
            l = l + s.vw * F.relu(1 - torch.sqrt(f.var(0) + 1e-4)).mean()
            C = f.T @ f / (len(f) - 1); l = l + s.cw * ((C - torch.diag(torch.diag(C))) ** 2).sum() / LAT
        if s.iw:
            l = l + s.iw * ((torch.linalg.svdvals(f) / math.sqrt(len(f) - 1) - 1) ** 2).mean()
            l = l + s.sw * ((z[:, 1:] - z[:, :-1]) ** 2).mean()
        return l
    @torch.no_grad()
    def update(s):
        for o, t in zip(s.enc.parameters(), s.tgt.parameters()): t.mul_(s.ema).add_(o, alpha=1 - s.ema)

@torch.no_grad()
def erank(z):
    v = torch.linalg.svdvals(z - z.mean(0, keepdim=True)); p = (v / (v.sum() + 1e-8)).clamp_min(1e-12)
    return float(torch.exp(-(p * p.log()).sum()))

@torch.no_grad()
def plan(score, n, S=128, K=16):
    """Notebook CEM: 3 iterations, 128 samples, 16 elites, init std 0.6; returns first action."""
    m = torch.zeros(n, H, ACT); sd = torch.ones_like(m) * .6
    for _ in range(3):
        cand = (m[:, None] + sd[:, None] * torch.randn(n, S, H, ACT)).clamp(-1, 1)
        e = torch.topk(score(cand), K, -1, largest=False).indices
        el = torch.gather(cand, 1, e[..., None, None].expand(-1, -1, H, ACT)); m, sd = el.mean(1), el.std(1).clamp_min(1e-3)
    return m[:, 0].numpy()

@torch.no_grad()
def evaluate(policy, n, noise, steps=25):
    env = Env(n, noise); o = env.reset(); c0 = env.cost()
    for _ in range(steps): o, c = env.step(policy(env, o))
    return dict(cost=float(c.mean()), sr=float((c < .25).mean()), pos=float(np.linalg.norm(env.t, axis=-1).mean()),
                ang_deg=float(np.degrees(np.abs(env.th)).mean()), start_cost=float(c0.mean()), start_sr=float((c0 < .25).mean()))

def latent_policy(model):
    def f(env, o):
        n = len(o); g = np.concatenate([env.goal, env.goal, np.ones((n, 1)), np.zeros((n, 1)), env.goal], -1).astype(np.float32)
        gz, z0 = model.enc(torch.tensor(g))[:, None], model.enc(torch.tensor(o))[:, None]
        def score(c):
            out = []
            for i in range(0, n, CHUNK):  # small batches stay in CPU cache; the arithmetic is unchanged
                ci, g = c[i:i + CHUNK], gz[i:i + CHUNK]; z, J = z0[i:i + CHUNK].expand(-1, c.shape[1], -1), 0.
                for t in range(H): z = model.pred(z, ci[:, :, t]); J = J + ((z - g) ** 2).mean(-1)
                out.append(J)
            return torch.cat(out)
        return plan(score, n)
    return f

def true_policy(env, o):
    """Same CEM budget, but true dynamics and true task cost, from the (possibly noisy) observation."""
    o = torch.tensor(o)
    def score(c):
        S = c.shape[1]; p, t = o[:, None, :2].expand(-1, S, -1), o[:, None, 2:4].expand(-1, S, -1)
        th, J = torch.atan2(o[:, 5], o[:, 4])[:, None].expand(-1, S), 0.
        for k in range(H): p, t, th = dyn(p, t, th, c[:, :, k], torch); J = J + (t ** 2).sum(-1) ** .5 + .35 * th.abs() / math.pi
        return J
    return plan(score, len(o))

def job(a):
    arm, seed, ckpts, n = a; torch.set_num_threads(1); torch.manual_seed(seed); np.random.seed(seed)
    env = Env(4096); O, A = [env.reset()], []
    for _ in range(H):
        u = np.random.uniform(-1, 1, (4096, 2)).astype(np.float32); O.append(env.step(u)[0]); A.append(u)
    O, A = torch.tensor(np.stack(O, 1)), torch.tensor(np.stack(A, 1))
    model = Model(arm); opt = torch.optim.AdamW(list(model.enc.parameters()) + list(model.pr.parameters()), lr=LR); rows = []
    for i in range(1, max(ckpts) + 1):
        idx = torch.randint(0, 4096, (BATCH,)); opt.zero_grad(); model.loss(O[idx], A[idx]).backward(); opt.step()
        if model.kind == 'ema': model.update()
        if i in ckpts:
            ts, ns = torch.get_rng_state(), np.random.get_state()
            with torch.no_grad(): r = erank(model.enc(O[:512, 0]))
            if n != 128: np.random.seed(seed + 10 ** 6); torch.manual_seed(seed + 10 ** 6)  # same starts at every checkpoint
            for noise in (0., .15) if i == 1000 else (0.,): rows.append(dict(arm=arm, seed=seed, step=i, noise=noise, rank=r, **evaluate(latent_policy(model), n, noise)))
            torch.set_rng_state(ts); np.random.set_state(ns)
    return rows

def basejob(a):
    name, seed, n = a; torch.set_num_threads(1); np.random.seed(seed + 10 ** 6); torch.manual_seed(seed + 10 ** 6)
    pol = {'do_nothing': lambda e, o: np.zeros((n, 2), np.float32),
           'random': lambda e, o: np.random.uniform(-1, 1, (n, 2)).astype(np.float32), 'true_dynamics_cem': true_policy}[name]
    return [dict(arm=name, seed=seed, step=0, noise=z, rank=float('nan'), **evaluate(pol, n, z)) for z in (0., .15)]

if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'repro': fn, jobs = job, [(a, s, (1000,), 128) for a in ('grad_strong', 'ema_weak', 'ema_visreg_nb') for s in (42, 43, 44)]
    elif mode == 'controls': fn, jobs = job, [(a, s, (500, 1000, 2000), 256) for s in range(100, 110) for a in ARMS]
    else: fn, jobs = basejob, [(b, s, 256) for b in ('do_nothing', 'random', 'true_dynamics_cem') for s in range(100, 110)]
    with ProcessPoolExecutor(min(int(os.environ.get("WORKERS", 8)), os.cpu_count()), mp_context=mp.get_context('spawn')) as ex:
        rows = []
        with open(f'{HERE}/{mode}.csv', 'w', newline='') as f:
            for rs in ex.map(fn, jobs):
                if not rows: w = csv.DictWriter(f, rs[0]); w.writeheader()
                rows += rs; w.writerows(rs); f.flush()
    keys = sorted({(r['step'], r['arm'], r['noise']) for r in rows})
    for k in keys:
        q = [r for r in rows if (r['step'], r['arm'], r['noise']) == k]; m = lambda c: np.mean([r[c] for r in q])
        print(f"{k[0]:5d} {k[1]:18s} n={k[2]:.2f} rank={m('rank'):5.2f} SR={m('sr'):6.2%} sd={np.std([r['sr'] for r in q], ddof=1):.2%} cost={m('cost'):.3f} pos={m('pos'):.3f} ang={m('ang_deg'):.0f} | start cost={m('start_cost'):.3f} SR={m('start_sr'):.2%}")
