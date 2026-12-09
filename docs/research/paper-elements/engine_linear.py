"""The engine's linear-density kernel (`Faceted::field_linear`) against the 140-digit reference, and against
the Python port of the same formulas (D2, D3). Run after `cargo build -p cav-core --release --example element_sweep`."""
import json
import math
import os
import subprocess
import sys

import mpmath as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import density_far as D  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EXE = os.path.join(HERE, "../../../target/release/examples/element_sweep")


def main():
    c, s = D.body_scale()
    mp.mp.dps = 140
    Am, Af = D.Arith("mp"), D.Arith("float")
    pts, lines = [], []
    for k in range(1, 17):
        ratio = 10 ** (k / 4)
        for di, d in enumerate(D.directions(12)):
            P = tuple(float(c[j] + ratio * s * d[j]) for j in range(3))
            pts.append((ratio, di, P))
            lines.append("linear " + " ".join(repr(x) for x in [D.C0, *D.B] + [q for v in D.VERTS for q in v] + list(P)))
    out = subprocess.run([EXE], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True).stdout
    res = [[float(x) for x in l.split()] for l in out.strip().split("\n")]
    rows = []
    h = mp.mpf(10) ** -40
    for (ratio, di, P), r in zip(pts, res):
        ref = D.closed_form(Am, D.VERTS, P, "line", 1)
        grad = []
        for j in range(3):
            Pp, Pm = [mp.mpf(x) for x in P], [mp.mpf(x) for x in P]
            Pp[j] += h
            Pm[j] -= h
            grad.append((D.closed_form(Am, D.VERTS, Pp, "line", 1) - D.closed_form(Am, D.VERTS, Pm, "line", 1)) / (2 * h))
        py = D.closed_form(Af, D.VERTS, P, "line", 1)
        eng_u = -r[0]  # the engine's V = −U
        gn = mp.sqrt(sum(x * x for x in grad))
        eg = mp.sqrt(sum((mp.mpf(r[1 + j]) - grad[j]) ** 2 for j in range(3))) / gn
        rows.append({"ratio": ratio, "dir": di, "engine_U_err": float(abs((mp.mpf(eng_u) - ref) / ref)),
                     "engine_g_err": float(eg), "port_U_err": float(abs((mp.mpf(py) - ref) / ref)),
                     "engine_vs_port": float(abs((mp.mpf(eng_u) - mp.mpf(py)) / ref))})
    json.dump(rows, open(os.path.join(HERE, "data/engine_linear.json"), "w"), indent=1)
    for ratio in sorted({r["ratio"] for r in rows}):
        rr = [r for r in rows if r["ratio"] == ratio]
        print("%9.3g | engine U %.1e g %.1e | port U %.1e | engine−port %.1e" % (ratio, max(r["engine_U_err"] for r in rr), max(r["engine_g_err"] for r in rr), max(r["port_U_err"] for r in rr), max(r["engine_vs_port"] for r in rr)))


if __name__ == "__main__":
    main()
