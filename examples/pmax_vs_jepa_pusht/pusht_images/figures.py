"""Figures for the wiki page: architecture.png, task.png and results.png.

results.png and architecture.png need only the CSVs here. task.png needs the evaluation clips (see render.py).
"""
import csv, os, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
INK, MUTE, GRID = '#191919', '#666666', '#e6e6e6'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'   # gradient into target, stop-gradient, EMA
GRAD = '#b3368c'                                        # training-gradient arrows
plt.rcParams.update({'font.size': 11, 'text.color': INK, 'axes.labelcolor': MUTE, 'xtick.color': MUTE, 'ytick.color': MUTE})
G, S, M = 'p_grad_.09_18000_s0', 'p_sg_.09_18000_s0', 'p_ema_.09_18000_s0'

def architecture():
    fig, axes = plt.subplots(2, 2, figsize=(11, 12.4)); L, R = 2.6, 7.4
    def box(a, x, y, w, h, s, fc='#f4f4f4', ec=MUTE):
        a.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0,rounding_size=.15', fc=fc, ec=ec, lw=1.4)); a.text(x, y, s, ha='center', va='center', fontsize=11.5, linespacing=1.25)
    def arr(a, p, q, c=INK, ls='-', lw=1.6): a.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=14, color=c, lw=lw, ls=ls, shrinkA=0, shrinkB=0))
    g = dict(c=GRAD, ls=(0, (4, 2)), lw=2)
    T = [('PMAX as published, 1992', 'for comparison, not tested'), ('Gradient into target', 'same signal as PMAX; how LeWorldModel is published'), ('Stop-gradient', 'same encoder, gradient removed'), ('EMA target', 'slow copy of the encoder, common in JEPAs')]
    for k, (a, (t, sub)) in enumerate(zip(axes.flat, T)):
        a.set_xlim(0, 10.6); a.set_ylim(-.2, 11.6); a.axis('off'); a.text(5, 11.2, t, ha='center', fontsize=13.5, weight='bold'); a.text(5, 10.6, sub, ha='center', color=MUTE)
        box(a, 5, 9.3, 6.6, 1.05, 'Prediction loss:\nmake the two outputs agree', fc='white', ec=INK)
        if k == 0:
            for x, p, n in ((L, 'pattern 1', 'Network T1\npredicts T2'), (R, 'pattern 2', 'Network T2\nclassifies input')):
                box(a, x, .5, 3.6, .9, p, fc='white'); box(a, x, 4.6, 3.9, 1.3, n); arr(a, (x, .95), (x, 3.95)); arr(a, (x, 5.25), (x, 8.72)); d = -.75 if x == L else .75; arr(a, (x + d, 8.72), (x + d, 5.3), **g)
            box(a, 4.95, 6.95, 3.1, 1.15, 'D: stay\ndiscriminative', fc='#f9ecf5', ec=GRAD); arr(a, (6., 6.35), (6.35, 5.3), **g); continue
        c = (BLUE, ORANGE, AQUA)[k - 1]; ema = k == 3
        box(a, L, .5, 3.6, .9, 'images now', fc='white'); box(a, R, .5, 3.6, .9, 'next image', fc='white')
        box(a, L, 2.9, 3.6, 1.2, 'Encoder'); box(a, R, 2.9, 3.6, 1.2, 'Target encoder\nslow copy (EMA)' if ema else 'Same encoder\nshared weights', fc='white', ec=c)
        box(a, L, 6.75, 3.6, 1.2, 'Predictor'); a.text(0, 5.05, 'action', color=MUTE); arr(a, (.55, 5.4), (1.35, 6.13), c=MUTE)
        for x in (L, R): arr(a, (x, .95), (x, 2.28))
        arr(a, (L, 3.5), (L, 6.13)); arr(a, (L, 7.35), (L, 8.72)); arr(a, (R, 3.5), (R, 8.72)); arr(a, (L - .75, 8.72), (L - .75, 7.38), **g); arr(a, (L - .75, 6.12), (L - .75, 3.54), **g)
        box(a, 5.05, 4.95, 2.8, 1., 'SIGReg', fc='#f9ecf5', ec=GRAD); arr(a, (4.3, 4.43), (3.75, 3.56), **g)
        if k == 1: arr(a, (R + .75, 8.72), (R + .75, 3.54), **g); a.text(R + .98, 6.25, 'gradient\nflows in', va='top', weight='bold')
        else: arr(a, (R + .75, 8.72), (R + .75, 6.75), **g); a.plot([R + .4, R + 1.1], [6.55] * 2, color=INK, lw=3.5); a.text(R + .25, 6.25, 'gradient\nblocked', va='top', weight='bold')
        if ema: arr(a, (4.42, 2.9), (5.58, 2.9), c=INK, lw=2.6)
        else: [a.plot([4.42, 5.58], [y, y], color=INK, lw=1.4) for y in (2.96, 2.84)]
    fig.legend(handles=[Line2D([], [], color=INK, lw=1.6, label='forward pass'), Line2D([], [], color=GRAD, lw=2, ls=(0, (4, 2)), label='training gradient')], loc='lower center', ncol=2, frameon=False, fontsize=11.5)
    fig.tight_layout(rect=(0, .03, 1, 1), h_pad=2); fig.savefig(f'{HERE}/architecture.png', dpi=130)

def task(e=0):   # episode 0 of evaluation seed 42, the first one in the video
    from render import clip, succ
    a, b = clip(G, e), clip(S, e); assert succ(G)[e] and not succ(S)[e]; y = slice(19, 237)
    P = [('Start', a[0][y, 257:475], 'first saved frame'), ('Goal image', a[-1][y, 495:713], '25 steps later in the expert recording'), ('Counts as success', a[-1][y, 19:237], 'gradient into target, last frame'), ('Counts as failure', b[-1][y, 19:237], 'stop-gradient, last frame')]
    fig, ax = plt.subplots(1, 4, figsize=(13.2, 4))
    for x, (t, im, s) in zip(ax, P):
        x.imshow(im[..., ::-1], interpolation='lanczos'); x.set_xticks([]); x.set_yticks([]); x.set_title(t, loc='left', fontsize=12.5, weight='bold'); x.set_xlabel(s, loc='left'); [q.set_color('#bbbbbb') for q in x.spines.values()]
    fig.tight_layout(w_pad=1.5); fig.savefig(f'{HERE}/task.png', dpi=130)

def results():
    D = {}
    for r in csv.DictReader(open(f'{HERE}/success.csv')): D.setdefault(r['model'], {}).setdefault(r['eval_seed'], []).append(int(r['success']))
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.2, 4.9)); i = np.random.default_rng(0).integers(0, 150, (10000, 150))
    for k, (m, n, c) in enumerate([('random', 'Random actions', MUTE), (S, 'Stop-gradient', ORANGE), (M, 'EMA target', AQUA), (G, 'Gradient into target', BLUE), ('pusht_lewm', 'LeWM,\npublished weights', MUTE)]):
        v = 100 * np.array([D[m][s] for s in ('42', '1', '2')]); f = v.ravel(); lo, hi = np.percentile(f[i].mean(1), [2.5, 97.5]); u = f.mean()
        a.scatter(v.mean(1), k + np.array([-.13, 0, .13]), s=28, color=c, alpha=.45, lw=0); a.errorbar(u, k, xerr=[[u - lo], [hi - u]], fmt='o', ms=10, color=c, mec='white', lw=2.2, zorder=5); a.text(u, k + .24, f'{u:.0f}%', ha='center', va='bottom', weight='bold'); a.text(-3, k, n, ha='right', va='center')
    a.set_yticks([]); a.set_xlim(0, 100); a.set_ylim(-.5, 4.7); a.set_xlabel('Success rate (%)'); a.set_title('Success on 150 PushT episodes', loc='left', fontsize=12); a.grid(axis='x', color=GRID, lw=.8)
    P = {r['model']: float(r['block_err_pred25_moved']) for r in csv.DictReader(open(f'{HERE}/probe.csv'))}; X = [3, 6, 9, 12, 15, 18]
    for m, n, c in ((S, 'Stop-gradient', ORANGE), (M, 'EMA target', AQUA), (G, 'Gradient into target', BLUE)):
        Y = [P[f'{m}/' + ('final' if x == 18 else f'k{x}')] for x in X]; b.plot(X, Y, color=c, lw=2, marker='o', ms=8, mec='white', label=n)
    b.axhline(66.4, color=MUTE, lw=1.2, ls='--'); b.text(18.4, 67.5, 'assume nothing moves', ha='right', va='bottom', color=MUTE)
    b.axhline(P['pusht/lewm'], color=MUTE, lw=1.2, ls='--'); b.text(18.4, P['pusht/lewm'] - 1.5, 'LeWM, published weights', ha='right', va='top', color=MUTE); b.legend(loc='upper right', frameon=False, labelcolor=INK)
    b.set_xlim(2.3, 18.6); b.set_ylim(0, 100); b.set_xticks(X); b.set_xlabel('Training steps (thousands)'); b.set_ylabel('Block position error (pixels)'); b.set_title('Error when predicting 25 steps ahead', loc='left', fontsize=12); b.grid(axis='y', color=GRID, lw=.8)
    for x in (a, b): x.spines[['top', 'right', 'left']].set_visible(False); x.tick_params(length=0); x.set_axisbelow(True)
    fig.tight_layout(w_pad=3); fig.savefig(f'{HERE}/results.png', dpi=130)

if __name__ == '__main__':
    for n in sys.argv[1:] or ['architecture', 'task', 'results']: globals()[n]()
