"""F1-F3 of CRITERIA.md: the transient-threshold line and the rolling-sigma floor of Carlton & McCabe's Fig. 5
(upper right panel, raster), measured in pixels against that panel's decade ticks; then what the rule's threshold is
for white noise, by simulation and in closed form.

    python3 -I fig5_threshold.py path/to/2308.10731.pdf          (needs pdfimages from poppler)

The image is one of the four panels the PDF embeds (page 9, 5937 x 2746 pixels at 1015 ppi: the first image holds
all four panels as drawn).
"""
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

with tempfile.TemporaryDirectory() as tmp:
    subprocess.run(["pdfimages", "-f", "9", "-l", "9", "-png", sys.argv[1], f"{tmp}/im"], check=True)
    im = np.asarray(Image.open(f"{tmp}/im-000.png").convert("RGB")).astype(int)
H, W, _ = im.shape
r, g, b = im[..., 0], im[..., 1], im[..., 2]
black = (r < 60) & (g < 60) & (b < 60)
# upper-right panel: columns beyond 55 % of the width, rows above 50 %
x0 = int(0.55 * W)
sub = black[: H // 2, x0:]
cols = sub.sum(axis=0)
rows = sub.sum(axis=1)
left = x0 + int(np.argmax(cols > 0.6 * sub.shape[0] * 0.55))   # the left spine: a long black column
spine_cols = np.where(cols > 0.5 * (rows > 0).sum())[0] + x0
top_rows = np.where(rows > 0.5 * sub.shape[1])[0]
frame_top, frame_bottom = int(top_rows.min()), int(top_rows.max())
spine = int(spine_cols.min())
print(f"left spine at x = {spine}, frame rows {frame_top}..{frame_bottom}")
# decade ticks: short black runs just right of the spine (major ticks are the longest)
tick_rows = []
for y in range(frame_top + 20, frame_bottom - 20):
    run = black[y, spine + 11 : spine + 39].sum()  # a major tick is a black run 25+ px long just inside the spine
    if run >= 20:
        tick_rows.append(y)
# merge adjacent rows
groups, cur = [], [tick_rows[0]]
for y in tick_rows[1:]:
    if y - cur[-1] <= 2:
        cur.append(y)
    else:
        groups.append(np.mean(cur)); cur = [y]
groups.append(np.mean(cur))
print("major tick rows (y px):", np.round(groups, 1))
# the decades labelled 10^0 ... 10^-4: five major ticks; fit log10(value) = a*y + c
major = np.array(groups)
if len(major) >= 5:
    ys = major[:5]
    decades = np.array([0, -1, -2, -3, -4], float)
    a, c = np.polyfit(ys, decades, 1)
    resid = decades - (a * ys + c)
    print(f"y -> log10(sigma) fit: slope {a:.6f} per px, residual max {np.abs(resid).max():.4f} decades (uniform ticks)")
else:
    raise SystemExit("did not find five major ticks")
# the magenta threshold line
mag = (r > 200) & (g < 80) & (b > 70) & (b < 190)
mag[:, : spine] = False
mag[frame_bottom:, :] = False
mag[: frame_top, :] = False
mag[:, x0 + sub.shape[1] - 5 :] = False
rows_m = np.where(mag.sum(axis=1) > 0.4 * (sub.shape[1] - (spine - x0)))[0]
y_line = float(rows_m.mean())
v_line = 10 ** (a * y_line + c)
print(f"threshold line: y = {y_line:.1f} px (rows {rows_m.min()}..{rows_m.max()}), value {v_line:.3e} rad")
print("F1 (within 10 % of 1.0e-4, i.e. 0.04 decade):", "PASS" if abs(np.log10(v_line / 1e-4)) <= 0.0414 else "FAIL")
# the quiet floor of the rolling sigma: light-blue points; take the lowest 5 % of points' rows at x > the first transient
blue = (abs(r - 100) < 40) & (abs(g - 180) < 40) & (abs(b - 210) < 40)
blue[:, : spine] = False; blue[frame_bottom:, :] = False; blue[: frame_top, :] = False
ys_b, xs_b = np.where(blue)
vals = 10 ** (a * ys_b + c)
floor = np.median(vals[vals < 1.0e-4 * 1.2])
print(f"quiet floor of the rolling sigma (median of points below 1.2e-4): {floor:.3e} rad over {int((vals < 1.2e-4).sum())} pixels")
print("F3 (6.0e-5 <= floor <= 7.7e-5):", "PASS" if 6.0e-5 <= floor <= 7.7e-5 else "FAIL")
# F2: the threshold of the rule for white noise, simulated and closed form
N = 101
rng = np.random.default_rng(1)
n = 400_000
for sigma in (1.0,):
    x = rng.normal(0, sigma, n)
    c1 = np.concatenate([[0], np.cumsum(x)]); c2 = np.concatenate([[0], np.cumsum(x * x)])
    s1 = c1[N:] - c1[:-N]; s2 = c2[N:] - c2[:-N]
    sd = np.sqrt((s2 - s1 * s1 / N) / (N - 1))
    thr = sd.mean() + 5 * sd.std()
    closed = 1 + 5 / np.sqrt(2 * (N - 1))
    print(f"rolling sigma of white noise (N = 101): mean {sd.mean():.4f} sigma, std {sd.std():.4f} sigma; threshold {thr:.4f} sigma, closed form {closed:.4f} sigma ({100 * abs(thr / closed - 1):.1f} % apart)")
implied = v_line / thr
print(f"F2: the sigma implied by the line = {1e6 * implied:.1f} µrad; 1e-4/sqrt(2) = 70.7 µrad ({100 * (implied / 70.71e-6 - 1):+.1f} %); 250 µrad would put the line at {250e-6 * thr:.2e} rad ({250e-6 * thr / v_line:.1f}x the measured one)")
print("F2:", "PASS" if abs(implied / 70.71e-6 - 1) <= 0.10 else "FAIL")
