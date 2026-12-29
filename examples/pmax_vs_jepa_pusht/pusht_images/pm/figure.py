"""results.png: success per training seed for the models in this folder."""
import csv, os, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from stats import A, H
INK, MUTE, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 11, 'text.color': INK, 'axes.labelcolor': MUTE, 'xtick.color': MUTE})
rnd = 100 * np.mean([int(r['success']) for r in csv.DictReader(open(f'{H}/../success.csv')) if r['model'] == 'random'])
fig, a = plt.subplots(figsize=(9.6, 3.7))
for k, (n, l, c) in enumerate((('PM', 'PMIN,\noutputs 0 to 1', '#b3368c'), ('SIGReg, outputs 0 to 1', 'SIGReg,\noutputs 0 to 1', '#c98500'), ('SIGReg', 'SIGReg,\nunlimited outputs', '#257de0'))):
    v = 100 * A[n].mean(1); u = v.mean()
    a.plot([u, u], [k - .2, k + .2], color=c, lw=3, solid_capstyle='round'); a.scatter(v, [k] * 3, s=80, color=c, ec='white', lw=1.5, zorder=5)
    a.text(u, k + .26, f'{u:.0f}%', ha='center', va='bottom', weight='bold'); a.text(-2, k, l, ha='right', va='center')
a.axvline(rnd, color=MUTE, lw=1.2, ls='--', zorder=0); a.text(rnd + 1, -.48, f'random actions, {rnd:.0f}%', color=MUTE, va='center')
a.set_yticks([]); a.set_xlim(0, 100); a.set_ylim(-.65, 2.65); a.set_xlabel('Success rate (%)'); a.set_title('Success on 150 PushT episodes, three training runs per model', loc='left', fontsize=12)
a.grid(axis='x', color=GRID, lw=.8); a.set_axisbelow(True); a.spines[['top', 'right', 'left']].set_visible(False); a.tick_params(length=0); fig.tight_layout(); fig.savefig(f'{H}/results.png', dpi=130)
