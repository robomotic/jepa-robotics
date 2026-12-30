"""112-pixel frames, each compressed losslessly with zstd, with random access. Same bytes as the raw px112.u8 used before."""
import os, numpy as np, zstandard, threading
FB = 112 * 112 * 3
class Store:
    def __init__(self, root):
        self.idx = np.load(root + '/px112.idx.npy'); self.fd = os.open(root + '/px112.zs', os.O_RDONLY); self.tl = threading.local()
    def __len__(self): return len(self.idx) - 1
    def read(self, r, buf):
        d = getattr(self.tl, 'd', None)
        if d is None: d = self.tl.d = zstandard.ZstdDecompressor()
        a, b = int(self.idx[r]), int(self.idx[r + 1]); raw = d.decompress(os.pread(self.fd, b - a, a), max_output_size=FB); assert len(raw) == FB; buf[:] = raw
    def __getitem__(self, r):
        x = np.empty((112, 112, 3), np.uint8); self.read(int(r), memoryview(x).cast('B')); return x
