"""Flux the rasteriser delivers to the bloom, by emitter side (docs/research/bloom-and-post.md, 3.2; review of PR 429).
The normalised bloom chain conserves what it is given, so the bloom layer's energy varies exactly as the input's does.
Criterion, written BEFORE running: exact coverage conserves flux to 1e-9 at every side; 4x MSAA's peak-to-peak variation of the
delivered flux (over a 2 px diagonal pan, 128 steps, flux 40) is at most 10 % for sides of 1 px or more; below 1 px it is not bounded.
(The first run, at sides 1, 2.5, 4 and 8, looked as if it met this; sides 1.3, 3.3 and 5.7 show it does not: integer sides
are a special case of the rotated grid. The sweep below is the corrected one. A second part sweeps non-integer sides 4 to 16 for
the size above which MSAA's variation stays under 10 %, and measures the bilinear splat that replaces the cell below it.)"""

import numpy as np

import bloom_filters as bf

bf.N = 256
print("side px   exact p-p     msaa4 p-p    one-sample p-p   (peak to peak of the total delivered flux / mean, over the pan)")
for side in (0.05, 0.2, 0.5, 1.0, 1.3, 2.5, 3.3, 4.0, 5.7, 7.5, 8.0):
    res = {}
    for how in ("exact", "msaa4", "point"):
        tot = []
        for s in range(128):
            t = 2.0 * s / 128
            im = bf.emitter_image(128.3 + t, 128.423 + 0.6 * t, side, 40.0 / side**2, how)
            tot.append(im.sum())
        tot = np.array(tot)
        res[how] = (tot.max() - tot.min()) / tot.mean() if tot.mean() > 0 else float("inf")
    print(f"{side:6.2f}   {100*res['exact']:9.5f} %  {100*res['msaa4']:9.3f} %  {100*res['point']:9.3f} %")


print("== non-integer sides 4 to 16 px under 4x MSAA: worst delivered-flux p-p")
worst = {}
for side in np.arange(4.0, 16.01, 0.37):
    tot = []
    for s in range(64):
        t = 2.0 * s / 64
        tot.append(bf.emitter_image(128.3 + t, 128.423 + 0.6 * t, side, 40.0 / side**2, "msaa4").sum())
    tot = np.array(tot)
    worst[round(float(side), 2)] = (tot.max() - tot.min()) / tot.mean()
for k, v in worst.items():
    print(f"  side {k:5.2f}: {100*v:6.2f} %")
print("  worst for sides >= 4:", f"{100*max(worst.values()):.2f} %", " >= 6:", f"{100*max(v for k, v in worst.items() if k >= 6):.2f} %", " >= 8:", f"{100*max(v for k, v in worst.items() if k >= 8):.2f} %")

print("== the splat: flicker of the 13-tap bloom (detrended, at 3/6/12/24 px) and delivered-flux p-p")
uni = np.ones(bf.LEVELS) / bf.LEVELS
for side in (0.05, 0.2, 1.3, 3.3):
    for how in ("msaa4", "splat"):
        bf.flicker(lambda im: bf.pyramid(im, "cod", uni), how, side=side, label="13-tap")
