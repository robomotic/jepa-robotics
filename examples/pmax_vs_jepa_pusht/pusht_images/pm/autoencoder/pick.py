"""Second weight for the auto-encoder, from two short trials. Uses no task score.
Keeps trials that rebuild moving objects at all (error below 0.9 of the error of the median image), then takes the one whose two
losses pull on the model most equally (ratio of gradient norms closest to 1). Prints: weight, seconds per step."""
import json, sys, math, statistics as st
R = {}
for w in ('1', '90'):
    L = [json.loads(l) for l in open(f'{sys.argv[1]}/tr_trial_w{w}.log') if l[0] == '{']; v = [x for x in L if x['step'] >= 300]
    R[w] = dict(balance=st.median(abs(math.log(x['grad_D'] / x['grad_pred'])) for x in v), rebuild=st.mean(x['recon_obj_rel'] for x in v[-3:]), sec=(L[-1]['t'] - L[1]['t']) / (L[-1]['step'] - L[1]['step']))
print(R, file=sys.stderr); ok = [w for w in R if R[w]['rebuild'] < .9] or list(R); print(min(ok, key=lambda w: R[w]['balance']), max(r['sec'] for r in R.values()))
