"""Draw the paper's flight-phase figure from Cavendish's runs (TASK-S5-29).

    python scripts/flightphase.py          # figures/flight-phase.pdf (and .png beside it)

Panels, and where each comes from:
(a) data/cavendish/flight-map.json   `cav run` of point-mass passes (flight against frozen);
(b) data/cavendish/flight-spot.json  `cav run` of Spot walking past, three poses (solid); the dotted
    leading read is the research run's (docs/research/paper-flight-phase/walkpast-spot.json), as
    Cavendish has no leading read;
(c) data/cavendish/flight-torus.json `cav run` of the torus read Centroid (c) and Second (d) against
    Exact (solid); dotted leading: the research's (torus-body.json);
(d) the world-fixed torus lines: the research's (torus-world.json): the engine voxelises a body in its
    own frame, so a lattice fixed in the world cannot be a scene (README.md, "flight-phase").
A panel whose Cavendish file is missing is drawn from the research run and titled so.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
PAPER = HERE.parent
FP = PAPER.parents[1] / "research" / "paper-flight-phase"
sys.path.insert(0, str(FP))
import matplotlib.pyplot as plt  # noqa: E402
import style as S  # noqa: E402

CAV = PAPER / "data" / "cavendish"


def load(path: pathlib.Path) -> dict | None:  # type: ignore[type-arg]
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main() -> None:
    S.apply()
    fig, ((a, b), (tp, c)) = plt.subplots(2, 2, figsize=(6.8, 4.8))
    m = load(CAV / "flight-map.json") or json.loads((FP / "map.json").read_text(encoding="utf-8"))
    v, d = np.array(m["speeds_m_s"]), np.array(m["distances_m"])
    for z, ls in (("0", "-"), ("5", "--")):
        err = np.array(m["z"][z]["temporal_max_over_peak"])
        cs = a.contour(v, d, err, levels=[0.01, 0.1], colors=[S.ORANGE, S.VERMILION], linestyles=ls, linewidths=1.1)
        if z == "0":
            a.clabel(cs, fmt={0.01: "1 %", 0.1: "10 %"}, fontsize=6.5)
    for vv, dd, lab in ((1.4, 2.0, "walker"), (2.5, 10.0, "2.5 m/s"), (10.0, 10.0, "car")):
        a.plot([vv], [dd], marker="o", color=S.BLUE, ms=3)
        a.annotate(lab, (vv, dd), textcoords="offset points", xytext=(3, 3), fontsize=6.5, color=S.BLUE)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlabel("speed (m/s)")
    a.set_ylabel("closest approach (m)")
    a.set_title("(a) instant read: 1 %, 10 % error", fontsize=8)

    research = load(FP / "walkpast-spot.json")
    spot = load(CAV / "flight-spot.json")
    if spot is not None:
        t = np.array(spot["t"])
        for k, pose in enumerate(["upright", "turned 90° about z", "on its side (90° about x)"]):
            b.plot(t, spot["poses"][pose]["flight"], color=S.SERIES[k], lw=1.1, label=pose.split(" (")[0])
            if research is not None:
                b.plot(research["t"], research["poses"][pose]["leading"], color=S.SERIES[k], lw=0.8, ls=":")
        b.set_xlabel("time of the π pulse (s)")
        b.set_ylabel("phase (rad)")
        b.set_title("(b) Spot walking past, 2 m (dotted: leading, research)", fontsize=7.5)
        b.legend(fontsize=6, loc="lower left")

    world = load(FP / "torus-world.json")
    if world is not None:
        h = world["h"]
        for j, (speed, r) in enumerate(world["speeds"].items()):
            for k in r["flight"]:
                f = int(k) * float(speed) / h
                c.loglog([f], [max(r["flight"][k])], marker=S.MARKERS[j], color=S.BLUE, ls="none",
                         label=f"flight, {speed} m/s" if k == "1" else None)
                c.loglog([f], [max(r["leading"][k])], marker=S.MARKERS[j], color=S.ORANGE, ls="none", mfc="none",
                         label="leading (any speed)" if (k == "1" and j == 0) else None)
        ff = np.geomspace(0.05, 40, 600)
        lead1 = max(world["speeds"]["1"]["leading"]["1"])
        c.loglog(ff, lead1 * np.sinc(ff * 0.73) ** 2, color=S.INK2, lw=0.6, ls=":", label=r"$\times$sinc$^2(\pi fT)$")
        c.set_xlabel("line frequency kv/h (Hz)")
        c.set_ylabel("line amplitude (rad)")
        c.legend(fontsize=5.5, loc="lower left")
    c.set_title("(d) torus lines, world-fixed voxels, (c): research run", fontsize=8)

    body = load(CAV / "flight-torus.json")
    old = load(FP / "torus-body.json")
    if body is not None:
        x = np.array(body["x"])
        for kind, colour in (("c", S.GREEN), ("d", S.VERMILION)):
            tp.semilogy(x, np.maximum(np.abs(body[kind]["flight"]), 1e-14), color=colour, ls="-", lw=1.0,
                        label=f"({kind}) flight")
            if old is not None:
                tp.semilogy(old["x"], np.maximum(np.abs(old[kind]["leading"]), 1e-14), color=colour, ls=":", lw=1.0,
                            label=f"({kind}) leading, research")
        tp.set_xlabel("torus centre along the track (m), 1 m/s")
        tp.set_ylabel("|phase error| (rad)")
        tp.set_title("(c) torus, body-frame voxels, h = 0.1 m", fontsize=8)
        tp.legend(fontsize=6, ncol=2, loc="lower center")
    fig.tight_layout()
    out = PAPER / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "flight-phase.pdf")
    fig.savefig(out / "flight-phase.png", dpi=200)


if __name__ == "__main__":
    main()
