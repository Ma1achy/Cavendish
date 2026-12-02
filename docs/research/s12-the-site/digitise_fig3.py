"""Fig. 3 of Carlton & McCabe 2023 (arXiv:2308.10731), read from the PDF's own vector paths.

The figure is not a raster: every plotted marker is a filled path and every axis tick a line, so the values come
from marker centres and tick positions in PDF points, not from pixels. Method: (1) the x axis is calibrated from
the major ticks (0, 10, 20, 30, 40 s); (2) each panel's y axis from its labelled ticks; (3) a marker's value is
the linear map of its centre. The only error left is the rendering's own: a few hundredths of a point on a
tick, i.e. <= 0.01 of a minor division, plus the marker radius (the marker is centred on the datum). Run:

    python3 -I digitise_fig3.py path/to/2308.10731.pdf

Standard library plus pdfplumber. Prints the table used in docs/research/s12-the-site.md section 3.
"""
import sys
import collections
import pdfplumber

page = pdfplumber.open(sys.argv[1]).pages[5]  # PDF page 6 holds Fig. 3

# x axis: major ticks at 0 and 40 s (labelled), measured from the tick lines
X0, X40 = 94.47, 218.43
def t_of(x): return (x - X0) / (X40 - X0) * 40.0

# y axes: (value at tick a, y of tick a, value at tick b, y of tick b), points from the top of the page
PANEL = {
    "lift":   dict(colour=(0.133331, 0.533325, 0.199997), ticks=((0.75, 55.75), (-1.5, 86.96)), rows=(50, 92), unit="rad"),
    "stairs": dict(colour=(0.266663, 0.46666, 0.666656), ticks=((3.0, 131.87), (-6.0, 160.67)), rows=(126, 166), unit="rad"),
    "foyer":  dict(colour=(0.933319, 0.46666, 0.199997), ticks=((0.2, 230.55), (0.0, 258.29)), rows=(225, 264), unit="rad"),
    "car":    dict(colour=(0.399994, 0.799988, 0.933319), ticks=((0.0, 299.77), (-0.1, 329.49)), rows=(295, 337), unit="rad"),
    # the RAT panel's ticks are not stroked as lines; the labels 150/100/50 sit 3.15 pt above their ticks
    "rats":   dict(colour=(0.799988, 0.733322, 0.266663), ticks=((150e-6, 369.1 + 3.15), (50e-6, 391.6 + 3.15)), rows=(365, 405), unit="rad"),
}

def close(a, b): return all(abs(p - q) < 1e-3 for p, q in zip(a, b))

for name, d in PANEL.items():
    (va, ya), (vb, yb) = d["ticks"]
    pts = []
    for c in page.curves:
        y = (c["top"] + c["bottom"]) / 2
        if c.get("fill") and 90 < c["x0"] < 300 and d["rows"][0] < y < d["rows"][1] \
                and close(c["non_stroking_color"], d["colour"]):
            pts.append(((c["x0"] + c["x1"]) / 2, (c["top"] + c["bottom"]) / 2))
    pts.sort()
    val = lambda y: va + (y - ya) * (vb - va) / (yb - ya)
    series = [(t_of(x), val(y)) for x, y in pts]
    print(f"# {name}: {len(series)} markers, unit {d['unit']}")
    for t, v in series:
        print(f"{name} {t:7.3f} {v: .6e}")
