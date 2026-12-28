"""Figure for the wiki page: clean success rate against training steps, target type x regularizer weight."""
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze import HERE, get, ci
INK, MUTE, STEPS = '#191919', '#666666', (500, 1000, 2000)
plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': MUTE, 'xtick.color': MUTE, 'ytick.color': MUTE})
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3), sharey=True)
for ax, w, title in zip(axes, ('weak', 'strong'), ('Weak regularizer (var 0.2, cov 0.008)', 'Strong regularizer (var 2.0, cov 0.4)')):
    for k, (t, lab, c, m) in enumerate((('grad', 'Gradient through target (PMAX-style)', '#257de0', 'o'), ('sg', 'Stop-gradient, no EMA', '#f47230', 's'), ('ema', 'EMA 0.99 target (JEPA-style)', '#00b894', '^'))):
        y = [ci(100 * get(f'{t}_{w}', s, 0.)) for s in STEPS]
        ax.errorbar([i + (k - 1) * .07 for i in range(3)], [a for a, _ in y], [b for _, b in y], color=c, marker=m, ms=7, lw=2, elinewidth=1.2, label=lab, mec='white', mew=.8)
    for b, lab in (('true_dynamics_cem', 'same planner, true dynamics'), ('do_nothing', 'do nothing')):
        v = 100 * get(b, 0, 0.).mean(); ax.axhline(v, color=MUTE, lw=1, ls=(0, (4, 3))); ax.text(2.2, v + (.7 if v > 20 else -5), f'{lab} {v:.1f}%', color=MUTE, ha='right', fontsize=9)
    ax.set_xticks(range(3), STEPS); ax.set_xlabel('Training steps'); ax.set_title(title, loc='left', fontsize=10.5); ax.set_ylim(0, 47); ax.set_xlim(-.25, 2.25)
    ax.spines[['top', 'right']].set_visible(False); ax.grid(axis='y', color='#e6e6e6', lw=.8); ax.set_axisbelow(True)
axes[0].set_ylabel('Success rate, clean observations (%)')
fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False, fontsize=9.5)
fig.tight_layout(rect=(0, .07, 1, 1)); fig.savefig(f'{HERE}/factorial.png', dpi=160)
