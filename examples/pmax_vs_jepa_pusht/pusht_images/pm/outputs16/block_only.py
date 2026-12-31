"""Block overlap at the last frame, ignoring the pusher, for the models with 16 outputs, split by whether the block has to move.
Needs the clips written by eval.py, which are too large for this repository. RESULTS is the folder that holds videos/."""
import csv, os, sys, cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor as Pool
cv2.setNumThreads(1); H = os.path.dirname(os.path.abspath(__file__)); R = os.path.expanduser(os.environ['RESULTS']) + '/videos/'
def mask(p):
    h = cv2.cvtColor(p, cv2.COLOR_BGR2HSV); return (h[..., 0] > 95) & (h[..., 0] < 125) & (h[..., 1] > 25) & (h[..., 1] < 100) & (h[..., 2] < 215) & (h[..., 2] > 120)
iou = lambda a, g: (a & g).sum() / max(1, (a | g).sum())
def clip(f):
    c = cv2.VideoCapture(f); a = b = None; n = 0
    while True:
        k, x = c.read()
        if not k: break
        a = x if n == 0 else a; b = x; n += 1
    assert n == 50, (f, n); g = mask(b[17:239, 493:715]); return iou(mask(b[17:239, 17:239]), g), iou(mask(a[17:239, 255:477]), g)
S = {}
for r in csv.DictReader(open(os.environ.get('SUCCESS', f'{H}/success.csv'))):
    if r['eval_seed'] in ('42', '1', '2'): S.setdefault(r['model'], []).append(int(r['success']))
for m, s in S.items():
    with Pool(2) as ex: v = np.array(list(ex.map(clip, [f'{R}{m}_final_{e}/env_{i}.mp4' for e in (42, 1, 2) for i in range(50)])))
    s = np.array(s); mv = v[:, 1] < .6
    print(f'{m}: overlap above 0.6 in {100 * (v[:, 0] > .6).mean():.1f}% (block left at its start: {100 * (~mv).mean():.1f}%); block has to move in {mv.sum()} episodes: success {100 * s[mv].mean():.1f}%, overlap above 0.6 {100 * (v[mv, 0] > .6).mean():.1f}%; other {(~mv).sum()}: success {100 * s[~mv].mean():.1f}%')
