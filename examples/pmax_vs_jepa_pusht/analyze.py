"""Paired per-seed analysis of controls.csv. Intervals: 95% t over 10 seeds (df=9), unadjusted for multiplicity."""
import csv, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); T9 = 2.262
R = [{k: (v if k == 'arm' else float(v)) for k, v in r.items()} for f in ('controls', 'baselines') for r in csv.DictReader(open(f'{HERE}/{f}.csv'))]
def get(arm, step, noise, col='sr'): return np.array([r[col] for r in sorted(R, key=lambda r: r['seed']) if (r['arm'], r['step'], r['noise']) == (arm, step, noise)])
def ci(x): return x.mean(), T9 * x.std(ddof=1) / len(x) ** .5
def noisy(a, s):
    if not len(get(a, s, .15)): return '-'
    m, h = ci(100 * get(a, s, .15)); return f"{m:5.1f} ±{h:.1f} | {get(a, s, .15, 'cost').mean():.3f}"
def pct(x): m, h = ci(100 * x); return f'{m:+6.1f} [{m-h:+.1f}, {m+h:+.1f}]'
if __name__ == '__main__':
    arms = list(dict.fromkeys(r['arm'] for r in R))
    for step in (500, 1000, 2000):
        print(f'\nstep {step}: arm, rank, clean SR, clean cost, noisy SR, noisy cost, clean pos err, clean angle err')
        for a in arms:
            s = step if len(get(a, step, 0.)) else 0
            if s == 0 and step != 1000: continue
            f = lambda c, n=0.: ci(get(a, s, n, c))
            print(f"{a:18s} {f('rank')[0]:5.1f} | {100*f('sr')[0]:5.1f} ±{100*f('sr')[1]:.1f} | {f('cost')[0]:.3f} | {noisy(a, s)} | {f('pos')[0]:.3f} | {f('ang_deg')[0]:.0f}")
        for n in ((0., .15) if step == 1000 else (0.,)):
            d = lambda a, b: pct(get(a, step, n) - get(b, step, n))
            print(f'  noise {n}: paired SR differences, points')
            print('   PRIMARY-type  ema_weak - grad_strong  ', d('ema_weak', 'grad_strong'))
            for w in ('weak', 'strong'): print(f'   target | {w:6s}  ema-grad', d(f'ema_{w}', f'grad_{w}'), ' ema-sg', d(f'ema_{w}', f'sg_{w}'), ' sg-grad', d(f'sg_{w}', f'grad_{w}'))
            for t in ('grad', 'sg', 'ema'): print(f'   weight | {t:4s}  weak-strong', d(f'{t}_weak', f'{t}_strong'))
            for a in arms:
                if len(get(a, step, n)): print(f'   vs do-nothing {a:14s}', pct(get(a, step, n) - get('do_nothing', 0, n)))
    q = [(r['rank'], r['sr']) for r in R if r['noise'] == 0 and r['step'] and r['arm'] != 'grad_none']
    x, y = np.array(q).T; rk = lambda v: np.argsort(np.argsort(v))
    print('\nSpearman(rank, clean SR), all arms/seeds/checkpoints except grad_none:', round(np.corrcoef(rk(x), rk(y))[0, 1], 2), 'n =', len(x))
