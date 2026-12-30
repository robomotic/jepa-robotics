"""Resize the dataset to 112 pixels (same operation as before, on the GPU) and store each frame compressed. Args: root"""
import sys, h5py, hdf5plugin, numpy as np, torch, time, zstandard, hashlib
from torchvision.transforms.v2.functional import resize
R = sys.argv[1]; f = h5py.File(R + '/swm/datasets/pusht_expert_train.h5'); d = f['pixels']; n = len(d) if len(sys.argv) < 3 else int(sys.argv[2]); t = time.time()
np.savez(R + '/meta.npz', action=f['action'][:], ep=f['episode_idx'][:], ep_len=f['ep_len'][:], ep_offset=f['ep_offset'][:])
c = zstandard.ZstdCompressor(level=3); o = open(R + '/px112.zs', 'wb'); idx = np.zeros(n + 1, np.uint64); p = 0; h = hashlib.sha256(); B = 1000
for i in range(0, n, B):
    x = torch.from_numpy(d[i:i + B]).cuda().permute(0, 3, 1, 2).float()
    y = resize(x, [112, 112], antialias=True).round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
    if i < 100000: h.update(y.tobytes())
    for j in range(len(y)): b = c.compress(y[j].tobytes()); o.write(b); p += len(b); idx[i + j + 1] = p
    if i % 100000 == 0: print(i, round(time.time() - t), p >> 20, 'MB', flush=True)
o.close(); np.save(R + '/px112.idx.npy', idx); print('first 100000 frames sha256', h.hexdigest()); print('DONE', time.time() - t, p >> 20, 'MB')
