"""What a small bloom strength does to a voxel edge in the beauty look (docs/research/bloom-and-post.md, section 4).
Criterion, written BEFORE running: at strength k = 0.04 with the power-law pyramid weights of bloom_filters.py (r0 = 3 px),
a step from linear 0.05 to 0.8 shifts no pixel by more than 3 sRGB codes beyond 2 px from the edge and widens the 10-90 %
edge (in display codes) by at most 0.25 px.  The control is k = 0.25, which must fail."""

import numpy as np

import bloom_filters as bf
from hdr_formats import srgb_encode_u8

W = np.array([0.380, 0.324, 0.167, 0.095, 0.019, 0.072])
W = W / W.sum()
bf.N = 256
img = np.full((256, 256), 0.05)
img[:, 128:] = 0.8
B = bf.pyramid(img, "cod", W)
for k in (0.02, 0.03, 0.04, 0.25):
    out = (1 - k) * img + k * B
    row0 = srgb_encode_u8(img[100]).astype(float)
    row = srgb_encode_u8(out[100]).astype(float)
    far = np.abs(row - row0)[[i for i in range(256) if abs(i - 127.5) > 2.5 and 32 < i < 224]]
    lo, hi = row[96], row[160]
    def width(r):
        a, b = r[96], r[160]
        t10, t90 = a + 0.1 * (b - a), a + 0.9 * (b - a)
        xs = np.arange(256, dtype=float)
        seg = slice(64, 192)
        x10 = np.interp(t10, r[seg], xs[seg])
        x90 = np.interp(t90, r[seg], xs[seg])
        return x90 - x10
    print(f"k = {k:4.2f}: max shift beyond 2 px of the edge {far.max():4.0f} codes; 10-90 % width {width(row0):.2f} -> {width(row):.2f} px")
