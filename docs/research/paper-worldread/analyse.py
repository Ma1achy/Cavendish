"""Tables and figures of `paper-worldread.md` and of the paper's section `sections/worldread.tex`,
from the harness's JSON lines (`oracle/tests/worldread.rs`) in `data/`.

Usage: python3 -I analyse.py [--paper <section_dir>]

Writes `data/tables.md` (every number the note quotes, with the criterion each answers) and, with
`--paper`, the section's `tab-*.tex` and `fig-*.pdf`. Criteria are those of `CRITERIA.md`.
Phases in radians; "error" is the RMS over lattice placements of the worst direction's |error|
(the paper's measure, `oracle/tests/benchmark.rs::rms_worst`) unless a line says otherwise.
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
PAPER_FIVE = ["cube_aligned", "cube", "icosahedron", "plate", "sphere"]
SHAPES_MESH = ["study_sphere", "torus", "teapot", "suzanne", "bunny", "spot", "bracket", "dragon", "armadillo", "buddha"]
SHAPES = ["sphere", "torus", "teapot", "suzanne", "bunny", "spot", "bracket", "dragon", "armadillo", "buddha"]
BUDGET = {"sampled": 4.8e-2, "centroid": 5.1e-6, "second": 2.0e-8, "closed": 1.4e-12, "noise": 5e-5}
#: The closed form's own rounding, rad: a read at it is at rounding, not in error (Table "budget").
FLOOR = 2e-12
REACHES = [0.0, 3.0, 6.0, 12.0, 24.0, math.inf]
TAUS = [1e-4, 1e-6, 1e-8, 1e-10]


def read_rows(pattern: str) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(DATA.glob(pattern)):
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                for key, value in list(row.items()):
                    if value == "inf":
                        row[key] = math.inf
                rows.append(row)
    return rows


def where(rows: list[dict], **kw: object) -> list[dict]:
    return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]


def close(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


def rms_worst(rows: list[dict]) -> float:
    """RMS over placements of the worst direction's |error|."""
    by_p: dict[int, float] = defaultdict(float)
    for r in rows:
        by_p[r["p"]] = max(by_p[r["p"]], abs(r["err"]))
    return math.sqrt(sum(v * v for v in by_p.values()) / len(by_p)) if by_p else math.nan


def sci(x: float) -> str:
    if math.isinf(x):
        return "inf"
    if math.isnan(x):
        return "n/a"
    if x == 0:
        return "0"
    m, e = f"{x:.1e}".split("e")
    return f"{m}e{int(e)}"


def tex(x: float) -> str:
    if math.isinf(x):
        return r"\infty"
    if math.isnan(x):
        return "--"
    m, e = f"{x:.1e}".split("e")
    return rf"${m}\times10^{{{int(e)}}}$"


def pitch_label(h: float) -> str:
    return f"1/{round(1 / h)}"


def near_rows(rows: list[dict], body: str, h: float, family: str, clearance: float | None = None) -> list[dict]:
    out = [r for r in rows if r.get("p") is not None and r["body"] == body and close(r["h"], h) and r["family"] == family]
    if clearance is not None:
        out = [r for r in out if close(r["clearance"], clearance)]
    return out


def err(rows: list[dict], variant: str, **kw: object) -> float:
    return rms_worst(where(rows, variant=variant, **kw))


# ---------------------------------------------------------------- the paper's five bodies

def paper_tables(rows: list[dict], out: list[str]) -> dict:
    """W1, W2, W3, W4 on the paper's five bodies."""
    found: dict = {}
    present = [b for b in PAPER_FIVE if any(r["body"] == b for r in rows)]
    out.append("## The paper's five bodies\n")
    # W1, W2 at the budget geometry.
    out.append("### Budget geometry: tower 1.5 m from the centre, h = 1/64 m (RMS over four placements, rad)\n")
    out.append("| body | Centroid | Second | Pieces 3 cells, no octupole | Pieces 3 cells, octupole | every cell exact | gain from the octupole |")
    out.append("|---|---|---|---|---|---|---|")
    w1, w2 = [], []
    for body in present:
        rr = near_rows(rows, body, 1 / 64, "budget")
        cen, sec = err(rr, "centroid"), err(rr, "second")
        p0, p1 = err(rr, "pieces", reach=3.0, oct=0), err(rr, "pieces", reach=3.0, oct=1)
        every = err(rr, "pieces", reach=math.inf, oct=1)
        gain = p0 / p1 if p1 > 0 else math.inf
        out.append(f"| {body} | {sci(cen)} | {sci(sec)} | {sci(p0)} | {sci(p1)} | {sci(every)} | {gain:.2f} |")
        w1.append((body, p1 <= BUDGET["second"], cen > BUDGET["second"]))
    found["w1"] = w1
    # W2 at 1.5 m and 10 m, h = 1/64.
    out.append("\n### W2: the octupole beyond a reach of 3 cells, h = 1/64 m (error without / with, rad)\n")
    out.append("| body | 1.5 m | gain | 10 m | gain |")
    out.append("|---|---|---|---|---|")
    count = {"1.5": 0, "10": 0}
    worst_raise = 0.0
    for body in present:
        cells = []
        for key, family, d in (("1.5", "budget", None), ("10", "far", 10.0)):
            rr = near_rows(rows, body, 1 / 64, family)
            if d is not None:
                rr = [r for r in rr if close(r["d"], d)]
            a, b = err(rr, "pieces", reach=3.0, oct=0), err(rr, "pieces", reach=3.0, oct=1)
            gain = a / b if b > 0 else math.inf
            if b < a:
                count[key] += 1
            worst_raise = max(worst_raise, b / a if a > 0 else 0.0)
            cells.append((a, b, gain))
        out.append(f"| {body} | {sci(cells[0][0])} / {sci(cells[0][1])} | {cells[0][2]:.1f} | {sci(cells[1][0])} / {sci(cells[1][1])} | {cells[1][2]:.1f} |")
    out.append(f"\nBodies where the octupole lowers the error: {count['1.5']} of {len(present)} at 1.5 m, {count['10']} of {len(present)} at 10 m; the largest ratio with / without: {worst_raise:.2f}.\n")
    found["w2"] = (count, worst_raise, len(present))
    return found


def reach_table(rows: list[dict], bodies: list[str], out: list[str]) -> dict:
    """W3: the least reach (cells) at which the error is at most 1e-8 rad."""
    out.append("\n### W3: the least reach, in cells, whose error is at most 1e-8 rad (without / with the octupole beyond it)\n")
    out.append("`inf` is every cell exact, `none` that even that is above 1e-8. Clearance: how far the arms pass from the surface.\n")
    out.append("| body | h | 1.5 m | 0.03 m | 0.1 m | 0.3 m | 1 m |")
    out.append("|---|---|---|---|---|---|---|")
    found: dict = {}
    for body in bodies:
        for h in sorted({r["h"] for r in rows if r.get("p") is not None and r["body"] == body}, reverse=True):
            cells = []
            for family, c in (("budget", None), ("near", 0.03), ("near", 0.1), ("near", 0.3), ("near", 1.0)):
                rr = near_rows(rows, body, h, family, c)
                if not rr:
                    cells.append("-")
                    continue
                pair = []
                for oct_ in (0, 1):
                    least = next((r for r in REACHES if err(rr, "pieces", reach=r, oct=oct_) <= 1e-8), None)
                    pair.append("none" if least is None else f"{least:g}")
                found[(body, h, family, c)] = pair
                cells.append(" / ".join(pair))
            out.append(f"| {body} | {pitch_label(h)} | " + " | ".join(cells) + " |")
    return found


def near_family(rows: list[dict], bodies: list[str], out: list[str], h_of: dict[str, float]) -> None:
    out.append("\n### The near family: error against how far the arms pass from the surface (RMS worst, rad)\n")
    out.append("| body | h | clearance (m) | Second | Pieces 0 cells + octupole | 3 cells, no octupole | 3 cells + octupole | 12 cells + octupole | every cell |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for body in bodies:
        h = h_of.get(body)
        if h is None:
            continue
        for c in (0.03, 0.1, 0.3, 1.0):
            rr = near_rows(rows, body, h, "near", c)
            if not rr:
                continue
            vals = [
                err(rr, "second"),
                err(rr, "pieces", reach=0.0, oct=1),
                err(rr, "pieces", reach=3.0, oct=0),
                err(rr, "pieces", reach=3.0, oct=1),
                err(rr, "pieces", reach=12.0, oct=1),
                err(rr, "pieces", reach=math.inf, oct=1),
            ]
            out.append(f"| {body} | {pitch_label(h)} | {c} | " + " | ".join(sci(v) for v in vals) + " |")


def ledger_table(rows: list[dict], out: list[str]) -> dict:
    """W4: error against the ledger, over every Pieces and root read with a bound."""
    pairs = []
    for r in rows:
        if r.get("p") is None or "bound" not in r or r["variant"] not in ("pieces", "root"):
            continue
        if math.isinf(r["bound"]) or r.get("reach") == math.inf:
            continue
        pairs.append((abs(r["err"]), r["bound"], r["variant"], r.get("oct")))
    every = [r for r in rows if r.get("p") is not None and r["variant"] == "pieces" and r.get("reach") == math.inf and r["oct"] == 1]
    violations = [(e, b, v) for e, b, v, _ in pairs if e > b + FLOOR]
    big = [b / e for e, b, _, _ in pairs if e > 1e-10]
    out.append("\n### W4: the ledger against the error, every Pieces and root read with a finite bound\n")
    out.append(f"- reads with a finite, non-zero bound: {len(pairs)}; error above bound + {FLOOR:g} rad: **{len(violations)}**")
    if every:
        out.append(
            f"- every cell exact (bound identically 0; {len(every)} reads): the worst error is the closed form's rounding, "
            f"{max(abs(r['err']) for r in every):.1e} rad, {max(abs(r['err'] / r['signal']) for r in every if r['signal']):.1e} of the signal"
        )
    if big:
        big.sort()

        def q(f: float) -> float:
            return big[min(len(big) - 1, int(f * len(big)))]

        out.append(
            f"- where the error is above 1e-10 rad ({len(big)} reads): bound / error min {q(0):.1f}, median {q(0.5):.1f}, "
            f"90th percentile {q(0.9):.0f}, max {big[-1]:.0f}; {sum(1 for x in big if x <= 1000)} of {len(big)} within 1000"
        )
    written = sorted(b / e for e, b, _, _ in pairs if e > 1e-12)
    if written:
        out.append(
            f"- as CRITERIA.md W4 wrote it (error above 1e-12 rad, {len(written)} reads): bound / error median {written[len(written) // 2]:.0f}; "
            f"within 1000 for {sum(1 for x in written if x <= 1000)} ({100 * sum(1 for x in written if x <= 1000) / len(written):.0f} %)"
        )
    for oct_ in (0, 1):
        sub = sorted(b / e for e, b, v, o in pairs if v == "pieces" and o == oct_ and e > 1e-10)
        if sub:
            out.append(f"- Pieces, octupole {'on' if oct_ else 'off'}: bound / error median {sub[len(sub) // 2]:.1f}, max {sub[-1]:.0f} ({len(sub)} reads)")
    return {"violations": len(violations), "n": len(pairs), "worst": violations[:5]}


def layered_table(rows: list[dict], bodies: list[str], out: list[str]) -> dict:
    """W6: the layered read's error against its tolerance, and what it chose."""
    out.append("\n### W6: the layered read L(tau): worst error over bodies, pitches, placements and towers, against tau\n")
    out.append("| tau (rad) | reads | worst error | above tau + 2e-12 | root | Pieces (reach 0/3/6/12/24/every) |")
    out.append("|---|---|---|---|---|---|")
    found = {}
    for tau in TAUS:
        rr = [r for r in rows if r.get("p") is not None and r["body"] in bodies and r["variant"] == "layered" and r["tau"] == tau]
        if not rr:
            continue
        worst = max(abs(r["err"]) for r in rr)
        above = sum(1 for r in rr if abs(r["err"]) > tau + FLOOR)
        root = sum(1 for r in rr if r["kind"] == 0)
        by_reach = [sum(1 for r in rr if r["kind"] == 1 and r["reach"] == x) for x in REACHES]
        out.append(f"| {tau:g} | {len(rr)} | {sci(worst)} | {above} | {root} | {'/'.join(map(str, by_reach))} |")
        found[tau] = (len(rr), worst, above)
    return found


def cost_table(costs: list[dict], bodies: list[str], out: list[str]) -> None:
    out.append("\n### Cost: one tower's read (both interferometers, Gauss order 6 on panels of 0.4 s), one thread, microseconds, least of three\n")
    out.append("| body | h | tower | whole mesh | ExactBody | Second | Pieces 3 + oct | Pieces 3, no oct | every cell | root | L(1e-6) | L(1e-8) |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for body in bodies:
        hs = sorted({r["h"] for r in costs if r["body"] == body}, reverse=True)
        for h in hs[-1:]:
            for family, c in (("budget", None), ("near", 0.3), ("far", None)):
                sub = [r for r in costs if r["body"] == body and close(r["h"], h) and r["family"] == family]
                if c is not None:
                    sub = [r for r in sub if close(r["clearance"], c)]
                if family == "far":
                    sub = [r for r in sub if close(r["d"], 10.0)]
                if not sub:
                    continue

                def us(variant: str, **kw: object) -> str:
                    hit = where(sub, variant=variant, **kw)
                    return f"{hit[0]['us']:.0f}" if hit else "-"

                label = {"budget": "1.5 m", "near": "0.3 m clear", "far": "10 m"}[family]
                out.append(
                    f"| {body} | {pitch_label(h)} | {label} | {us('whole')} | {us('exactbody')} | {us('second')} | "
                    f"{us('pieces', reach=3.0, oct=1)} | {us('pieces', reach=3.0, oct=0)} | {us('pieces', reach=math.inf, oct=1)} | "
                    f"{us('root')} | {us('layered', tau=1e-6)} | {us('layered', tau=1e-8)} |"
                )


def root_tables(root: list[dict], out: list[str]) -> dict:
    """W5: from the root read's fine grid of clearances."""
    found: dict = {}
    bodies = sorted({r["body"] for r in root}, key=lambda b: (b not in PAPER_FIVE, b))
    out.append("\n### W5: the root read: the least clearance (m) beyond which the error stays at most tau, by order\n")
    out.append("Clearance is the arms' distance from the body's surface; grid 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 50, 70, 100 m, three directions, the worst of them. `>100` means not reached.\n")
    out.append("| body | max third / second moment | tau 1e-4: 0 / 2 / 3 | tau 1e-6: 0 / 2 / 3 | tau 1e-8: 0 / 2 / 3 |")
    out.append("|---|---|---|---|---|")
    bound_bad, late_ok, checked = 0, 0, 0
    for body in bodies:
        rr = [r for r in root if r["body"] == body and "order" in r]
        meta = next(r for r in root if r["body"] == body and r.get("variant") == "body")
        clearances = sorted({r["clearance"] for r in rr})
        cells = []
        for tau in (1e-4, 1e-6, 1e-8):
            triple = []
            for order in (0, 2, 3):
                worst = {c: max(abs(r["err"]) for r in rr if r["order"] == order and r["clearance"] == c) for c in clearances}
                least = next((c for i, c in enumerate(clearances) if all(worst[k] <= tau for k in clearances[i:])), None)
                triple.append(">100" if least is None else f"{least:g}")
                found[(body, tau, order)] = least
            cells.append(" / ".join(triple))
        out.append(f"| {body} | {meta['third']:.1e} / {meta['second']:.1e} | " + " | ".join(cells) + " |")
        for r in rr:
            if r["d"] > 2 * meta["reach"]:
                checked += 1
                if abs(r["err"]) > r["bound"] + FLOOR:
                    bound_bad += 1
            if r["order"] == 0 and abs(r["err"]) > FLOOR and r["late2"] < abs(r["err"]):
                late_ok += 1
    out.append(f"\nBound against error beyond twice the reach: {checked} reads, {bound_bad} with the error above bound + {FLOOR:g} rad. Control (the bound started two orders late, monopole read): below the error in {late_ok} reads.")
    found["bound_bad"], found["checked"], found["late_ok"] = bound_bad, checked, late_ok
    return found


def scene_table(out: list[str]) -> None:
    run = json.loads((DATA / "cav-run.json").read_text())
    harness = {json.loads(l)["scene"]: json.loads(l)["phase"] for l in (DATA / "harness-scenes.jsonl").read_text().splitlines() if l.strip()}
    out.append("\n### W7: `cav run` against the harness (errors against the same scene read Exact, rad; three towers 1.5 m away)\n")
    out.append("| body | representation | cav run: error per tower | harness: error per tower | ratio |")
    out.append("|---|---|---|---|---|")
    by = {(e["body"], e["representation"]): e for e in run}
    for body in ("icosahedron", "spot", "bracket"):
        want_c = by[(body, "Exact")]["phase"]
        want_h = harness[by[(body, "Exact")]["scene"]]
        for rep in ("Second", "Pieces"):
            c = [a - b for a, b in zip(by[(body, rep)]["phase"], want_c)]
            h = [a - b for a, b in zip(harness[by[(body, rep)]["scene"]], want_h)]
            ratio = [x / y if y else math.nan for x, y in zip(c, h)]
            out.append(f"| {body} | {rep} | {', '.join(sci(abs(x)) for x in c)} | {', '.join(sci(abs(x)) for x in h)} | {', '.join(f'{x:.2f}' for x in ratio)} |")



# ---------------------------------------------------------------- the paper's section: figures and tables

def paper_outputs(target: Path, acc: list[dict], shapes: list[dict], root: list[dict], costs: list[dict]) -> None:
    """Write `figures/worldread-*.pdf` and `tables/worldread-*.tex` into `target` (the paper's `sections/` folder)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (target / "figures").mkdir(parents=True, exist_ok=True)
    (target / "tables").mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False})
    # fig-near: the near family at h = 1/64 m, error against clearance, one panel per representation.
    bodies = [b for b in PAPER_FIVE if any(r["body"] == b for r in acc)]
    panels = [("Second", dict(variant="second")), ("Pieces, 3 cells + octupole", dict(variant="pieces", reach=3.0, oct=1)),
              ("Pieces, 12 cells + octupole", dict(variant="pieces", reach=12.0, oct=1))]
    fig, axes = plt.subplots(1, len(panels), figsize=(7.0, 2.3), sharey=True)
    for ax, (title, kw) in zip(axes, panels):
        for b in bodies:
            xs, ys = [], []
            for c in (0.03, 0.1, 0.3, 1.0):
                rr = near_rows(acc, b, 1 / 64, "near", c)
                if rr:
                    xs.append(c)
                    ys.append(err(rr, **kw))
            ax.loglog(xs, ys, marker="o", ms=3, label=b.replace("_", " "))
        ax.axhline(BUDGET["second"], color="k", ls=":", lw=0.8)
        ax.set_title(title)
        ax.set_xlabel("clearance from the surface (m)")
    axes[0].set_ylabel("phase error (rad)")
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(target / "figures" / "worldread-near.pdf")
    plt.close(fig)
    # fig-root: the root read's error against clearance for an asymmetric shape and the plate, three orders, with bounds.
    picks = [b for b in ("plate", "bunny") if any(r["body"] == b for r in root)]
    fig, axes = plt.subplots(1, len(picks), figsize=(7.0, 2.4), sharey=True)
    axes = [axes] if len(picks) == 1 else list(axes)
    for ax, b in zip(axes, picks):
        rr = [r for r in root if r["body"] == b and "order" in r]
        clearances = sorted({r["clearance"] for r in rr})
        for order, colour in ((0, "C0"), (2, "C1"), (3, "C2")):
            e = [max(abs(r["err"]) for r in rr if r["order"] == order and r["clearance"] == c) for c in clearances]
            bd = [max(r["bound"] for r in rr if r["order"] == order and r["clearance"] == c) for c in clearances]
            ax.loglog(clearances, [max(x, 1e-14) for x in e], colour, marker="o", ms=3, label=f"order {order}: error")
            ax.loglog(clearances, bd, colour, ls="--", lw=0.8, label=f"order {order}: bound")
        ax.set_title(b)
        ax.set_xlabel("clearance from the surface (m)")
    axes[0].set_ylabel("phase error (rad)")
    axes[0].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(target / "figures" / "worldread-root.pdf")
    plt.close(fig)
    # tab-root: the least clearance (m) at which the root read stays within tau, by order.
    lines = [r"\begin{tabular}{lrrrrrr}\toprule", r"body & \multicolumn{3}{c}{$\tau=10^{-6}$ rad} & \multicolumn{3}{c}{$\tau=10^{-8}$ rad}\\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}", r" & mono. & quad. & oct. & mono. & quad. & oct.\\\midrule"]
    for b in sorted({r["body"] for r in root}, key=lambda b: (b not in PAPER_FIVE, b)):
        rr = [r for r in root if r["body"] == b and "order" in r]
        clearances = sorted({r["clearance"] for r in rr})
        cells = []
        for tau in (1e-6, 1e-8):
            for order in (0, 2, 3):
                worst = {c: max(abs(r["err"]) for r in rr if r["order"] == order and r["clearance"] == c) for c in clearances}
                least = next((c for i, c in enumerate(clearances) if all(worst[k] <= tau for k in clearances[i:])), None)
                cells.append(r"$>\!100$" if least is None else f"{least:g}")
        lines.append(b.replace("_", r"\_") + " & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (target / "tables" / "worldread-root.tex").write_text("\n".join(lines) + "\n")

    # tab-budget: the budget geometry, h = 1/64 m, tower 1.5 m, RMS over four placements.
    lines = [r"\begin{tabular}{lrrrrr}\toprule", r"body & centroid & \texttt{Second} & pieces, 3 cells & pieces + octupole & every cell\\\midrule"]
    for b in bodies:
        rr = near_rows(acc, b, 1 / 64, "budget")
        vals = [err(rr, "centroid"), err(rr, "second"), err(rr, "pieces", reach=3.0, oct=0), err(rr, "pieces", reach=3.0, oct=1), err(rr, "pieces", reach=math.inf, oct=1)]
        lines.append(b.replace("_", r"\_") + " & " + " & ".join(tex(v) for v in vals) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (target / "tables" / "worldread-budget.tex").write_text("\n".join(lines) + "\n")
    # tab-layered: L(tau) over the five bodies and the shapes.
    lines = [r"\begin{tabular}{rrrrrr}\toprule", r"$\tau$ (rad) & reads & worst error (rad) & above $\tau$ & by root moments & by pieces (reach 0 / 12--24 / every cell)\\\midrule"]
    for tau in TAUS:
        rr = [r for r in acc + shapes if r["variant"] == "layered" and r["tau"] == tau]
        if not rr:
            continue
        above = sum(1 for r in rr if abs(r["err"]) > tau + FLOOR)
        root_n = sum(1 for r in rr if r["kind"] == 0)
        by = lambda lo, hi: sum(1 for r in rr if r["kind"] == 1 and lo <= r["reach"] <= hi)
        lines.append(f"{tex(tau)} & {len(rr)} & {tex(max(abs(r['err']) for r in rr))} & {above} & {root_n} & {by(0, 0)} / {by(12, 24)} / {by(math.inf, math.inf)}" + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (target / "tables" / "worldread-layered.tex").write_text("\n".join(lines) + "\n")
    # tab-cost: one tower, milliseconds, 10 m from the origin and 0.3 m clear, one thread.
    lines = [r"\begin{tabular}{lrrrrrrr}\toprule", r"body & triangles & whole mesh & \texttt{Second} & pieces + oct. & root & $L(10^{-6})$ & $L(10^{-8})$\\\midrule"]
    for b in [x for x in PAPER_FIVE + SHAPES_MESH if any(r["body"] == x for r in costs)]:
        hs = sorted({r["h"] for r in costs if r["body"] == b})
        sub = [r for r in costs if r["body"] == b and close(r["h"], hs[0]) and r["family"] == "far" and close(r["d"], 10.0)]
        if not sub:
            continue

        def ms(variant: str, **kw: object) -> str:
            hit = where(sub, variant=variant, **kw)
            return f"{hit[0]['us'] / 1e3:.3g}" if hit else "--"

        lines.append(f"{b.replace('_', chr(92) + '_')} & {sub[0]['triangles']} & {ms('whole')} & {ms('second')} & {ms('pieces', reach=3.0, oct=1)} & {ms('root')} & {ms('layered', tau=1e-6)} & {ms('layered', tau=1e-8)}" + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (target / "tables" / "worldread-cost.tex").write_text("\n".join(lines) + "\n")


def finest(rows: list[dict], body: str) -> float | None:
    hs = [r["h"] for r in rows if r["body"] == body and r.get("p") is not None]
    return min(hs) if hs else None


def shapes_tables(rows: list[dict], costs: list[dict], out: list[str], declined: list[dict]) -> dict:
    """W4, W6 and the cost on the ten shapes (pitches extent/32 and extent/64, two placements)."""
    found: dict = {}
    bodies = [b for b in SHAPES_MESH if any(r["body"] == b for r in rows)]
    if not bodies:
        return found
    out.append("\n## The ten shapes\n")
    out.append("Pitches: 32 and 64 cells across the largest extent; two lattice placements, two directions; towers beside the body "
               "(clearance 0.03, 0.1, 0.3, 1 m from its surface along the direction) and 5, 10, 30 m from the origin.\n")
    h_of = {b: finest(rows, b) for b in bodies}
    out.append("### Where the engine builds the exact pieces\n")
    out.append("`declined` counts the lattices (of two pitches times two placements) whose pieces would pass `MAX_PIECE_TRIANGLES` = 4,000,000, so only Second, Centroid and the root read exist there.\n")
    out.append("| body | triangles | cut cells at the finest pitch | declined |")
    out.append("|---|---|---|---|")
    for b in bodies:
        tri = next((r["triangles"] for r in costs if r["body"] == b), "-")
        cuts = max((r["cuts"] for r in rows if r["body"] == b), default=0)
        n = sum(1 for r in declined if r["body"] == b)
        out.append(f"| {b} | {tri} | {cuts} | {n} of 4 |")
    out.append("")
    near_family(rows, bodies, out, {b: h for b, h in h_of.items() if h is not None})
    found["ledger"] = ledger_table(rows, out)
    found["layered"] = layered_table(rows, bodies, out)
    # Far family: error by distance at the finest pitch.
    out.append("\n### Far family: error against the distance from the origin, finest pitch (RMS worst, rad)\n")
    out.append("| body | d (m) | Second | 3 cells, no octupole | 3 cells + octupole | root octupole |")
    out.append("|---|---|---|---|---|---|")
    for b in bodies:
        h = h_of[b]
        for d in (5.0, 10.0, 30.0):
            rr = [r for r in near_rows(rows, b, h, "far") if close(r["d"], d)]
            if not rr:
                continue
            vals = [err(rr, "second"), err(rr, "pieces", reach=3.0, oct=0), err(rr, "pieces", reach=3.0, oct=1), err(rr, "root", order=3)]
            out.append(f"| {b} | {d:g} | " + " | ".join(sci(v) for v in vals) + " |")
    cost_table(costs, bodies, out)
    return found


def main() -> None:
    paper = [r for r in read_rows("paper-*.jsonl") if r["body"] in PAPER_FIVE]
    shapes = [r for r in read_rows("shapes-*.jsonl") if r["body"] in SHAPES_MESH]
    root = read_rows("*-root-*.jsonl")
    acc = [r for r in paper if r.get("p") is not None]
    # The cost rerun (stem `cost`) carries the octupole's tag; the accuracy files' old rows do not.
    costs = [r for r in read_rows("cost-*.jsonl") if "us" in r] or [r for r in paper if "us" in r]
    out = ["# Tables of paper-worldread.md (written by analyse.py from data/*.jsonl)\n"]
    paper_tables(paper, out)
    present = [b for b in PAPER_FIVE if any(r["body"] == b for r in acc)]
    reach_table(acc, present, out)
    near_family(acc, present, out, {b: 1 / 64 for b in PAPER_FIVE})
    ledger_table(acc, out)
    layered_table(acc, present, out)
    cost_table(costs, present, out)
    shapes_tables([r for r in shapes if r.get("p") is not None and "family" in r], [r for r in shapes if "us" in r], out, [r for r in shapes if r.get("variant") == "nopieces"])
    if root:
        root_tables(root, out)
    if (DATA / "cav-run.json").exists() and (DATA / "harness-scenes.jsonl").exists():
        scene_table(out)
    if "--paper" in sys.argv:
        paper_outputs(Path(sys.argv[sys.argv.index("--paper") + 1]), acc, [r for r in shapes if r.get("p") is not None and "family" in r], root, costs + [r for r in shapes if "us" in r])
    (DATA / "tables.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
