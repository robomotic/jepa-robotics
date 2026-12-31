"""Success rates and the paired difference of the two models with 16 outputs. The interval resamples the 150 episodes only: one training run each."""
import csv, os, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); D = {}
for r in csv.DictReader(open(f'{H}/success.csv')): D.setdefault((r['model'], 'tuning' if r['eval_seed'] in ('100', '101') else 'final'), []).append(int(r['success']))
for k, v in D.items(): print(*k, f'{sum(v)}/{len(v)} {100 * np.mean(v):.1f}%')
d = np.array(D['sigb16_s0', 'final']) - np.array(D['pm16_w4.5_s0', 'final']); i = np.random.default_rng(0).integers(0, 150, (10000, 150))
print('SIGReg - PMIN, final: %+.1f [%.1f, %.1f]' % (100 * d.mean(), *np.percentile(100 * d[i].mean(1), [2.5, 97.5])))
