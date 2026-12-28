"""Explanatory figures for the wiki page: architecture.png, task.png, results.png.

  python figures.py rollouts   # train JEPA+VICReg (seed 100, 1000 steps), log its evaluation rollouts, check against controls.csv
  python figures.py            # draw all three from the saved data
"""
import csv, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from analyze import HERE, get, ci

INK, MUTE, GRID = '#191919', '#666666', '#e6e6e6'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'   # PMAX-style, (stop-gradient), JEPA-style, as in factorial.png
plt.rcParams.update({'font.size': 11, 'text.color': INK, 'axes.labelcolor': MUTE, 'xtick.color': MUTE, 'ytick.color': MUTE})
ROLL = f'{HERE}/example_rollouts.csv'

def rollouts(arm='ema_weak', seed=100, steps=1000, n=256):
    import torch, controls as c
    torch.manual_seed(seed); np.random.seed(seed)
    env = c.Env(4096); O, A = [env.reset()], []
    for _ in range(c.H):
        u = np.random.uniform(-1, 1, (4096, 2)).astype(np.float32); O.append(env.step(u)[0]); A.append(u)
    O, A = torch.tensor(np.stack(O, 1)), torch.tensor(np.stack(A, 1)); m = c.Model(arm)
    opt = torch.optim.AdamW(list(m.enc.parameters()) + list(m.pr.parameters()), lr=c.LR)
    for _ in range(steps):
        i = torch.randint(0, 4096, (c.BATCH,)); opt.zero_grad(); m.loss(O[i], A[i]).backward(); opt.step(); m.update()
    np.random.seed(seed + 10 ** 6); torch.manual_seed(seed + 10 ** 6)
    log, pol = [], c.latent_policy(m)
    snap = lambda e: log.append(np.concatenate([e.p, e.t, e.th[:, None], e.cost()[:, None]], 1))
    def f(env, o):
        snap(env); f.env = env; return pol(env, o)
    r = c.evaluate(f, n, 0.); snap(f.env); L = np.stack(log)
    print('success rate here', r['sr'], '| controls.csv', get(arm, steps, 0.)[0])
    # Selection rules: lowest episode index that was unsolved at the start and (success) ended solved, or
    # (failure) brought the block within 0.15 of the goal yet still failed, i.e. failed on angle.
    ok, was, near = L[-1, :, 5] < .25, L[0, :, 5] < .25, np.hypot(L[-1, :, 2], L[-1, :, 3]) < .15
    print(f'{n} episodes: solved at start {was.sum()}, of which still solved {(was & ok).sum()}; newly solved {(ok & ~was).sum()}; failed {(~ok).sum()}, of which within 0.15 of goal {(~ok & near).sum()}')
    print('median start angle error, deg: newly solved', np.degrees(np.median(abs(L[0, ok & ~was, 4]))), 'failed', np.degrees(np.median(abs(L[0, ~ok, 4]))))
    with open(ROLL, 'w', newline='') as fh:
        w = csv.writer(fh, lineterminator='\n'); w.writerow('case episode step px py bx by theta cost'.split())
        for name, e in (('success', int(np.argmax(ok & ~was))), ('failure', int(np.argmax(~ok & ~was & near)))):
            for t in range(len(L)): w.writerow([name, e, t, *[f'{v:.5f}' for v in L[t, e]]])

def architecture():
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 6.3))
    def box(ax, x, y, w, h, s, fc='#f4f4f4', ec=MUTE, **k):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0,rounding_size=.15', fc=fc, ec=ec, lw=1.4, **k)); ax.text(x, y, s, ha='center', va='center', fontsize=11.5, linespacing=1.25)
    def arr(ax, a, b, c=INK, ls='-', lw=1.6, rad=0.): ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=14, color=c, lw=lw, ls=ls, shrinkA=0, shrinkB=0, connectionstyle=f'arc3,rad={rad}'))
    L, Rr = 2.6, 7.4
    for ax, title, sub in zip(axes, ('PMAX as published, 1992', 'PMAX-style arm, as tested', 'JEPA-style arm, as tested'),
                              ('asymmetric case of the report', 'modern stand-in, not the original', 'one member of the JEPA family')):
        ax.set_xlim(0, 10.6); ax.set_ylim(-.2, 11.6); ax.axis('off')
        ax.text(5, 11.2, title, ha='center', fontsize=13.5, weight='bold'); ax.text(5, 10.65, sub, ha='center', color=MUTE)
        box(ax, 5, 9.3, 6.6, 1.05, 'Match loss:\nmake the two outputs agree', fc='white', ec=INK)
    G = dict(c=ORANGE, ls=(0, (4, 2)), lw=2)
    def grads(ax, target, ytop, ybot):
        arr(ax, (L - .75, 8.72), (L - .75, ytop), **G)
        if target: arr(ax, (Rr + .75, 8.72), (Rr + .75, ybot), **G)
    # 1992
    a = axes[0]
    box(a, L, 0.5, 3.6, .9, 'pattern 1', fc='white'); box(a, Rr, 0.5, 3.6, .9, 'pattern 2', fc='white')
    box(a, L, 4.6, 3.9, 1.3, 'Network T1\npredicts T2'); box(a, Rr, 4.6, 3.9, 1.3, 'Network T2\nclassifies input')
    for x in (L, Rr): arr(a, (x, .95), (x, 3.95)); arr(a, (x, 5.25), (x, 8.72))
    grads(a, True, 5.3, 5.3)
    box(a, 4.95, 6.95, 3.1, 1.15, 'D: stay\ndiscriminative', fc='#fff3ec', ec=ORANGE); arr(a, (6.0, 6.35), (6.35, 5.3), **G)
    # tested arms
    for a, j in ((axes[1], False), (axes[2], True)):
        c = AQUA if j else BLUE
        box(a, L, .5, 3.6, .9, 'state now', fc='white'); box(a, Rr, .5, 3.6, .9, 'next state', fc='white')
        box(a, L, 2.9, 3.6, 1.2, 'Encoder'); box(a, Rr, 2.9, 3.6, 1.2, 'Target encoder\nslow copy (EMA)' if j else 'Same encoder\nshared weights', fc='#e5f8f4' if j else '#e9f2fc', ec=c)
        box(a, L, 6.75, 3.6, 1.2, 'Predictor'); a.text(.0, 5.05, 'action', color=MUTE, fontsize=11); arr(a, (.55, 5.4), (1.35, 6.13), c=MUTE)
        for x in (L, Rr): arr(a, (x, .95), (x, 2.28))
        arr(a, (L, 3.5), (L, 6.13)); arr(a, (L, 7.35), (L, 8.72)); arr(a, (Rr, 3.5), (Rr, 8.72))
        arr(a, (L - .75, 8.72), (L - .75, 7.38), **G); arr(a, (L - .75, 6.12), (L - .75, 3.54), **G)
        box(a, 5.05, 4.95, 2.8, 1.15, 'Variance +\ncovariance', fc='#fff3ec', ec=ORANGE); arr(a, (4.3, 4.36), (3.75, 3.56), **G)
        if j:
            arr(a, (Rr + .75, 8.72), (Rr + .75, 6.75), **G); a.plot([Rr + .4, Rr + 1.1], [6.55, 6.55], color=INK, lw=3.5)
            a.text(Rr + .25, 6.25, 'gradient\nblocked', ha='left', va='top', weight='bold', fontsize=11.5); arr(a, (4.42, 2.9), (5.58, 2.9), c=AQUA, lw=2.2)
        else:
            arr(a, (Rr + .75, 8.72), (Rr + .75, 3.54), **G); a.text(Rr + .98, 6.25, 'gradient\nflows in', ha='left', va='top', weight='bold', fontsize=11.5)
            a.plot([4.42, 5.58], [2.96, 2.96], color=BLUE, lw=2); a.plot([4.42, 5.58], [2.84, 2.84], color=BLUE, lw=2)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=INK, lw=1.6, label='forward pass'), Line2D([], [], color=ORANGE, lw=2, ls=(0, (4, 2)), label='training gradient'), Line2D([], [], color=AQUA, lw=2.2, label='weights copied slowly'), Line2D([], [], color=BLUE, lw=2, label='identical weights')], loc='lower center', ncol=4, frameon=False, fontsize=11.5)
    fig.tight_layout(rect=(0, .05, 1, 1), w_pad=1.5); fig.savefig(f'{HERE}/architecture.png', dpi=150)

def task():
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 5.1)); rows = list(csv.DictReader(open(ROLL)))
    def head(ax, x, y, th, c, l=.13): ax.annotate('', (x + l * np.cos(th), y + l * np.sin(th)), (x, y), arrowprops=dict(arrowstyle='-|>', color=c, lw=2.2, shrinkA=0, shrinkB=0), zorder=6)
    def goal(ax): ax.scatter([0], [0], marker='*', s=260, color='#008a17', zorder=5, ec='white'); 
    a = axes[0]; bx, by, th = .30, .22, 2.2
    a.add_patch(Circle((bx, by), .28, fc='#e9f2fc', ec=BLUE, lw=1.3, ls='--')); a.scatter([bx], [by], s=130, marker='s', color=BLUE, ec='white', zorder=5); head(a, bx, by, th, BLUE, .17)
    a.scatter([.47], [.36], s=110, color=ORANGE, zorder=6, ec='white'); a.annotate('', (.34, .30), (.46, .355), arrowprops=dict(arrowstyle='-|>', color=ORANGE, lw=2.2), zorder=7)
    goal(a); head(a, 0, 0, 0, '#008a17', .17)
    a.text(.56, .44, 'pusher', color=INK, ha='left', va='bottom'); a.text(bx + .02, by - .07, 'block', ha='center', va='top'); a.text(.0, -.07, 'goal: center here,\narrow pointing right', ha='center', va='top')
    a.text(bx, by + .30, 'contact zone', ha='center', va='bottom', color=MUTE); a.set_title('The task: push the block to the star', loc='left', fontsize=12)
    for ax, case in zip(axes[1:], ('success', 'failure')):
        r = [x for x in rows if x['case'] == case]; g = lambda k: np.array([float(x[k]) for x in r]); x, y, t, c = g('bx'), g('by'), g('theta'), g('cost')
        ax.plot(g('px'), g('py'), color=ORANGE, lw=1.6, ls=(0, (4, 2)), label='pusher path'); ax.scatter(g('px')[:1], g('py')[:1], s=45, color=ORANGE, zorder=5, ec='white')
        ax.plot(x, y, color=BLUE, lw=2.2, label='block path'); goal(ax)
        ax.scatter(x[:1], y[:1], s=110, marker='s', color='white', ec=BLUE, lw=2, zorder=5, label='block, start'); ax.scatter(x[-1:], y[-1:], s=110, marker='s', color=BLUE, ec='white', zorder=6, label='block, after 25 steps')
        head(ax, x[0], y[0], t[0], MUTE); head(ax, x[-1], y[-1], t[-1], BLUE)
        ax.set_title(f"{'Counts as success' if case == 'success' else 'Counts as failure'} (cost {c[-1]:.2f})", loc='left', fontsize=12)
        ax.text(.02, .02, f"distance {np.hypot(x[0], y[0]):.2f} → {np.hypot(x[-1], y[-1]):.2f}\nangle error {abs(np.degrees(t[0])):.0f}° → {abs(np.degrees(t[-1])):.0f}°", transform=ax.transAxes, va='bottom')
    for ax in axes:
        ax.set_xlim(-.65, .8); ax.set_ylim(-.65, .8); ax.set_aspect('equal'); ax.grid(color=GRID, lw=.8); ax.set_axisbelow(True); ax.spines[['top', 'right']].set_visible(False); ax.set_xticks([-.5, 0, .5]); ax.set_yticks([-.5, 0, .5])
    fig.legend(*axes[1].get_legend_handles_labels(), loc='lower center', ncol=4, frameon=False); fig.tight_layout(rect=(0, .06, 1, 1)); fig.savefig(f'{HERE}/task.png', dpi=150)

def results():
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.2, 4.9), gridspec_kw=dict(width_ratios=(1, 1.05)))
    items = [('Same planner,\nperfect physics', 'true_dynamics_cem', 0, MUTE), ('JEPA+VICReg\n(v4 settings)', 'ema_weak', 1000, AQUA), ('PMAX-style\n(v4 settings)', 'grad_strong', 1000, BLUE), ('Do nothing', 'do_nothing', 0, MUTE)]
    for i, (lab, arm, s, c) in enumerate(items[::-1]):
        v = 100 * get(arm, s, 0.); m, h = ci(v); a.scatter(v, np.full(len(v), i) + np.linspace(-.17, .17, len(v)), s=26, color=c, alpha=.45, lw=0)
        a.errorbar(m, i, xerr=h, fmt='o', ms=10, color=c, mec='white', lw=2.2, zorder=5); a.text(m, i + .27, f'{m:.1f}%', ha='center', va='bottom', weight='bold')
    a.set_yticks(range(4), [x[0] for x in items[::-1]], color=INK); a.set_xlim(0, 50); a.set_ylim(-.5, 3.65); a.set_xlabel('Success rate, clean observations (%)'); a.set_title('After 1,000 steps, v4 JEPA beats v4 PMAX', loc='left', fontsize=12)
    rows = [('v4 settings', 'ema_weak', 'grad_strong'), ('both weak', 'ema_weak', 'grad_weak'), ('both strong', 'ema_strong', 'grad_strong')]
    y, ticks = 0, []
    for lab, e, g in rows[::-1]:
        for s in (2000, 1000, 500):
            m, h = ci(100 * (get(e, s, 0.) - get(g, s, 0.))); c = AQUA if m - h > 0 else BLUE if m + h < 0 else MUTE
            b.errorbar(m, y, xerr=h, fmt='o', ms=8, color=c, mec='white', lw=2.2); b.text(m + h + .7, y, f'{m:+.1f}', va='center', fontsize=10.5); ticks.append((y, f'{lab}, {s:,} steps')); y += 1
        y += .6
    b.axvline(0, color=INK, lw=1); b.set_yticks([t for t, _ in ticks], [l for _, l in ticks], color=INK); b.set_xlim(-12, 28); b.set_ylim(-.7, y + .3)
    b.text(-.6, y - .25, '← PMAX-style better', ha='right', color=MUTE); b.text(.6, y - .25, 'JEPA-style better →', ha='left', color=MUTE)
    b.set_xlabel('JEPA-style minus PMAX-style (points)'); b.set_title('The gap depends on regularizer and training time', loc='left', fontsize=12)
    for ax in (a, b): ax.spines[['top', 'right', 'left']].set_visible(False); ax.tick_params(axis='y', length=0); ax.grid(axis='x', color=GRID, lw=.8); ax.set_axisbelow(True)
    fig.tight_layout(w_pad=2.5); fig.savefig(f'{HERE}/results.png', dpi=150)

if __name__ == '__main__':
    if sys.argv[1:] == ['rollouts']: rollouts()
    else: architecture(); task(); results()
