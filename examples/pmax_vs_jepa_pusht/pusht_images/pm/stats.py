"""Scores per training seed, and differences between models, from success.csv here and in the parent folder.
The intervals resample the three training seeds and the 150 episodes. With three seeds they are rough."""
import csv, os, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); W = '54.8'
R = [r for r in csv.DictReader(open(f'{H}/success.csv'))]; Q = {}
for r in R: Q.setdefault((r['model'], r['phase']), []).append(int(r['success']))
Q['sig_s0', 'final'] = [int(r['success']) for r in csv.DictReader(open(f'{H}/../success.csv')) if r['model'] == 'p_grad_.09_18000_s0']
A = {n: np.array([Q[f'{k}_s{s}', 'final'] for s in range(3)]) for n, k in (('SIGReg', 'sig'), ('SIGReg, outputs 0 to 1', 'sigb'), ('PM', f'pm_w{W}'))}
TUNE = {w: 100 * np.mean(Q[f'pm_w{w}_s0', 'tuning']) for w in ('3', '10', '30', '54.8', '100')}
def compare(a, b, n=10000):
    g = np.random.default_rng(0); d = []
    for _ in range(n): e = g.integers(0, 150, 150); d.append(A[a][g.integers(0, 3, 3)][:, e].mean() - A[b][g.integers(0, 3, 3)][:, e].mean())
    return 100 * (A[a].mean() - A[b].mean()), *(100 * np.percentile(d, [2.5, 97.5]))
if __name__ == '__main__':
    print('PM weight, success on the tuning seeds (100 episodes):', TUNE)
    for n, v in A.items(): assert v.shape == (3, 150); print(f'{n:24s} per training seed', (100 * v.mean(1)).round(1), f'mean {100 * v.mean():.1f}')
    for a, b in (('SIGReg', 'PM'), ('SIGReg, outputs 0 to 1', 'PM'), ('SIGReg', 'SIGReg, outputs 0 to 1')): print(f'{a} - {b}: %+.1f [%.1f, %.1f]' % compare(a, b))
