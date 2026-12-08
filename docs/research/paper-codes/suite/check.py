"""Checks a code's results against the suite's 40-digit values.  Standard library only.

    python check.py results.json                  # table of worst errors; exit 1 if a tolerance fails
    python check.py results.json --tol-far 1e-12 --tol-near 1e-9 --tol-surface 1e-9
    python check.py --self-test                   # the checker's own control arm (exit 0 if it behaves)

`results.json` is

    {"code": "name and version",
     "bodies": {"cube_aligned": {"far-R1-0": {"U": 0.19, "g": [gx, gy, gz]}, ...}, ...}}

with the point ids of `suite.json`, in the suite's convention (density 1, no G, U = integral dV/r,
g = grad U pointing at the mass, x east, y north, z up, metres). A body or a point a code cannot do
(non-convex, not a box, singular) is simply left out and is reported as "not run", never as passed.
`U` may be null or absent; then only g is checked. A code that has only the vertical component gives
`{"gz": value}` instead of `"g"`, and is compared with the reference's z component alone.

The error of a point is |g - g_ref| / |g_ref| (the vector norm), computed with `decimal` at 60
digits from the values exactly as given (floats are converted exactly), so the subtraction itself
carries no rounding. A NaN, an infinity or a missing component is an error of infinity. Per
group the worst point is reported: "far" (the 24 points, distances 1 ... 1000 m), "edge" (1e-2 ...
1e-10 m from an edge), "face" (1e-9 m above a face), "surface" (on and beside the boxes' surface).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import pathlib
import sys
from decimal import Decimal, getcontext

getcontext().prec = 60
HERE = pathlib.Path(__file__).resolve().parent
KINDS = ("far", "edge", "face", "surface")


def dec(x: object) -> Decimal | None:
    """A float or a decimal string as an exact Decimal; None for NaN/inf/missing."""
    if x is None:
        return None
    if isinstance(x, str):
        return Decimal(x)
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return Decimal(x)  # exact for floats and ints


def rel_g(got: list[object], ref: list[str]) -> float:
    """|g - g_ref| / |g_ref|, as a float; infinity if any component is not finite."""
    if len(got) != 3:
        return math.inf
    gs = [dec(x) for x in got]
    if any(x is None for x in gs):
        return math.inf
    r = [Decimal(x) for x in ref]
    num = sum(((a - b) ** 2 for a, b in zip(gs, r) if a is not None), Decimal(0)).sqrt()  # type: ignore[arg-type]
    den = sum((b * b for b in r), Decimal(0)).sqrt()
    return float(num / den)


def rel_u(got: object, ref: str) -> float | None:
    u = dec(got)
    if u is None:
        return None if got is None else math.inf
    r = Decimal(ref)
    return float(abs(u / r - 1))


def check(suite: dict, results: dict) -> dict:
    """Errors per body and kind: {body: {kind: {"worst_g", "worst_U", "points", "worst_id", "by_id"}}}."""
    out: dict = {}
    for name, body in suite["bodies"].items():
        got = results.get("bodies", {}).get(name)
        if got is None:
            continue
        per: dict = {}
        for p in body["points"]:
            r = got.get(p["id"])
            if r is None:
                continue
            if "gz" in r and "g" not in r:  # a code that has only the vertical component
                gz, ref = dec(r["gz"]), Decimal(p["g"][2])
                eg = math.inf if gz is None else float(abs(gz - ref) / abs(ref))
            else:
                eg = rel_g(r.get("g", []), p["g"])
            eu = rel_u(r.get("U"), p["U"]) if "U" in r else None
            d = per.setdefault(p["kind"], {"worst_g": 0.0, "worst_U": None, "points": 0, "worst_id": "", "by_id": {}})
            d["points"] += 1
            d["by_id"][p["id"]] = {"g": eg, "U": eu, "scale": p["scale"]}
            if eg >= d["worst_g"]:
                d["worst_g"], d["worst_id"] = eg, p["id"]
            if eu is not None and (d["worst_U"] is None or eu > d["worst_U"]):
                d["worst_U"] = eu
        out[name] = per
    return out


def report(suite: dict, errs: dict, tol: dict[str, float]) -> bool:
    ok = True
    print(f"{'body':14s} " + " ".join(f"{k:>22s}" for k in KINDS))
    for name in suite["bodies"]:
        if name not in errs:
            print(f"{name:14s} not run")
            continue
        cells = []
        for k in KINDS:
            d = errs[name].get(k)
            if d is None:
                cells.append(f"{'not run':>22s}")
                continue
            passed = d["worst_g"] <= tol[k]
            ok = ok and passed
            cells.append(f"{d['worst_g']:>12.1e} {'ok' if passed else 'FAIL':>4s} ({d['points']:2d})  ")
        print(f"{name:14s} " + " ".join(f"{c:>22s}" for c in cells))
    print("worst relative error of g per group, number of points in brackets; tolerances "
          + ", ".join(f"{k} {tol[k]:.0e}" for k in KINDS))
    return ok


def self_test(suite: dict) -> bool:
    """The control arm. The suite's own values, rounded to float64, pass; a point with one digit
    changed at 1e-6, one with a NaN and one with a component missing fail."""
    tol = {"far": 1e-12, "edge": 1e-9, "face": 1e-9, "surface": 1e-9}
    base = {"code": "the reference itself, rounded to float64",
            "bodies": {n: {p["id"]: {"U": float(p["U"]), "g": [float(x) for x in p["g"]]} for p in b["points"]}
                       for n, b in suite["bodies"].items()}}
    good = all(d["worst_g"] <= tol[k] for per in check(suite, base).values() for k, d in per.items())
    arms = {}
    for label in ("one digit at 1e-6", "NaN", "component missing"):
        bad = copy.deepcopy(base)
        pid = "far-R100-0"
        v = bad["bodies"]["cube_aligned"][pid]
        if label == "one digit at 1e-6":
            v["g"][0] *= 1.0 + 1e-6
        elif label == "NaN":
            v["g"][1] = float("nan")
        else:
            v["g"] = v["g"][:2]
        e = check(suite, bad)["cube_aligned"]["far"]
        arms[label] = e["worst_g"] > tol["far"]
    print(f"reference accepted: {good}; " + "; ".join(f"{k} rejected: {v}" for k, v in arms.items()))
    return good and all(arms.values())


def main() -> int:
    ap = argparse.ArgumentParser(description = __doc__.split("\n")[0])
    ap.add_argument("results", nargs = "?", type = pathlib.Path)
    ap.add_argument("--suite", type = pathlib.Path, default = HERE / "suite.json")
    ap.add_argument("--tol-far", type = float, default = 1e-12)
    ap.add_argument("--tol-near", type = float, default = 1e-9, help = "edge and face points")
    ap.add_argument("--tol-surface", type = float, default = 1e-9)
    ap.add_argument("--json", type = pathlib.Path, help = "also write the per-point errors here")
    ap.add_argument("--self-test", action = "store_true")
    a = ap.parse_args()
    suite = json.loads(a.suite.read_text(encoding = "utf-8"))
    if a.self_test:
        return 0 if self_test(suite) else 1
    if a.results is None:
        ap.error("give results.json, or --self-test")
    results = json.loads(a.results.read_text(encoding = "utf-8"))
    errs = check(suite, results)
    print(f"code: {results.get('code', '?')}")
    ok = report(suite, errs, {"far": a.tol_far, "edge": a.tol_near, "face": a.tol_near, "surface": a.tol_surface})
    if a.json:
        a.json.write_text(json.dumps(errs, indent = 1), encoding = "utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
