"""Runs every code on the suite's bodies and points and writes `results/<code>.json` (the suite's
results format) and `errors.json` (every error, from `suite/check.py`).

    GRAPLY=<GraPly binary> FATIANDO_PY=<python3.11 with fatiando> FATIANDO_SRC=<fatiando checkout> \\
    KERNEL_BENCH=<kernel_bench binary> python run_codes.py            # a minute or two

See `README.md` for how each code was installed. A code that cannot do a body (GraPly: convex only;
Harmonica, Fatiando: aligned boxes only) is not run on it, and says why in `errors.json`.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "suite"))
import check as chk  # noqa: E402
import lib  # noqa: E402

SUITE = json.loads((HERE / "suite" / "suite.json").read_text(encoding = "utf-8"))
RESULTS = HERE / "results"
MASCON_N = (4, 8, 16, 32)

# (name, label for the table, who/what, licence, bodies it can do)
WS = {"ws_ratio_triple": ("ratio", "triple"), "ws_artanh_triple": ("artanh", "triple"),
      "ws_ratio_h2a": ("ratio", "h2a"), "ws_artanh_h2a": ("artanh", "h2a")}


def run_one(code: str, name: str, tris: np.ndarray, pts: np.ndarray, box: bool) -> tuple[np.ndarray | None, np.ndarray]:
    """(U or None, g) of `code` on the body at the points."""
    if code == "cavendish":
        return lib.cavendish(tris, pts)
    if code in WS:
        e, nm = WS[code]
        return lib.ws(tris, pts, e, nm)
    if code == "esa":
        return lib.esa(tris, pts)
    if code == "graply":
        return None, lib.graply(tris, pts)
    if code == "harmonica_prism":
        lo, hi = lib.BOXES[name]
        return lib.harmonica_boxes(np.array([[lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]]]), pts)
    if code == "geoana_prism":
        lo, hi = lib.BOXES[name]
        return lib.geoana_prism(lo, hi, pts)
    if code in ("fatiando_polyprism", "fatiando_prism"):
        lo, hi = lib.BOXES[name]
        return None, lib.fatiando_boxes(lo, hi, pts, code.split("_")[1])  # polyprism: g_z only
    if code == "point_mass":
        return None, lib.point_mass(tris, pts)
    if code.startswith("mascon_"):
        return None, lib.mascon(tris, pts, int(code.split("_")[1]), code.endswith("_norm"))[0]
    raise KeyError(code)


def applicable(code: str, name: str) -> bool:
    if code == "graply":
        return name in lib.CONVEX
    if code in ("harmonica_prism", "fatiando_polyprism", "fatiando_prism", "geoana_prism"):
        return name in lib.BOXES
    return True


CODES = (["cavendish"] + list(WS) + ["esa", "graply", "harmonica_prism", "geoana_prism", "fatiando_polyprism",
                                     "fatiando_prism", "point_mass"] + [f"mascon_{n}" for n in MASCON_N]
         + [f"mascon_{n}_norm" for n in MASCON_N])


def main() -> None:
    RESULTS.mkdir(exist_ok = True)
    all_errs: dict[str, object] = {}
    for code in CODES:
        res: dict[str, object] = {"code": code, "bodies": {}}
        notes: dict[str, str] = {}
        t0 = time.time()
        for name, body in SUITE["bodies"].items():
            if not applicable(code, name):
                notes[name] = "not applicable"
                continue
            tris = lib.triangles(name)
            pts = np.array([p["p"] for p in body["points"]])
            try:
                with np.errstate(all = "ignore"):
                    u, g = run_one(code, name, tris, pts, body["axis_aligned_box"])
            except Exception as ex:  # a code that fails on a body is a result, not a crash
                notes[name] = f"failed: {type(ex).__name__}: {str(ex)[:120]}"
                continue
            if code == "fatiando_polyprism":  # vertical component only, where defined
                res["bodies"][name] = {p["id"]: {"gz": float(g[k])} for k, p in enumerate(body["points"])
                                       if np.isfinite(g[k])}
                continue
            res["bodies"][name] = {  # type: ignore[index]
                p["id"]: ({"U": None if not np.isfinite(u[k]) else float(u[k]), "g": [float(x) for x in g[k]]}
                          if u is not None else {"g": [float(x) for x in g[k]]})
                for k, p in enumerate(body["points"])}
        (RESULTS / f"{code}.json").write_text(json.dumps(res, allow_nan = True), encoding = "utf-8")
        errs = chk.check(SUITE, res)
        all_errs[code] = {"errors": errs, "notes": notes, "seconds": round(time.time() - t0, 1)}
        far = {n: e.get("far", {}).get("worst_g") for n, e in errs.items()}
        print(f"{code:20s} {time.time() - t0:5.1f} s  worst far g: "
              + " ".join(f"{n}={v:.0e}" for n, v in far.items() if v is not None), flush = True)
    (HERE / "errors.json").write_text(json.dumps(all_errs, indent = 1, allow_nan = True), encoding = "utf-8")


if __name__ == "__main__":
    main()
