"""Success rates on the tuning episodes with 95% Wilson intervals, and the paired comparison of the two weights. Needs only the standard library."""
import csv, os
R = {}
for r in csv.DictReader(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'success.csv'))):
    R.setdefault(r['model'], {})[r['eval_seed'], r['episode']] = int(r['success'])
for m, d in R.items():
    n, k, z = len(d), sum(d.values()), 1.96; p = k / n; c = (p + z*z/(2*n)) / (1 + z*z/n); h = z * (p*(1-p)/n + z*z/(4*n*n))**.5 / (1 + z*z/n)
    print(f'{m}: {k} of {n}, interval {100*(c-h):.0f} to {100*(c+h):.0f}%', {s: sum(v for (q, _), v in d.items() if q == s) for s in ('100', '101')})
a, b = R['ae_w1_s0'], R['ae_w9_s0']
print('both', sum(a[e] & b[e] for e in a), ' only weight 1', sum(a[e] > b[e] for e in a), ' only weight 9', sum(b[e] > a[e] for e in a))
