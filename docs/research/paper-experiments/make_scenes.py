"""Write the Rosi et al. source masses as Cavendish scenes: `scenes/rosi-<C|F>-<kind>.ron`.

    python3 -I make_scenes.py          # cylinders and N-gonal prisms, N in (8, 16, 32, 64, 128, 256)

One tower at the lower cloud's position at the first pulse; the instrument is Rb-87 with the engine's one
fixed wavelength (698 nm) made to give the experiment's k_eff = 2 * 2π / 780.241 nm: two kicks of 698 nm
light, and an atom mass m' = m_Rb * 780.241 / 698 so that the kick velocity n ħ k / m' is the experiment's.
The engine's phase is (m'/ħ) ∫ ΔV dt, linear in the mass for fixed arms, so the experiment's phase is the
scene's times m_Rb / m'. (`paper-flight-phase/flight.py` takes the wavelength as a parameter and needs no
trick; the two are compared in `crosscheck.py`.) Every body weighs the cylinder's mass, 21.5 kg; a prism has
the area of the circle (its circumradius is smaller by the factor √(2π / (N sin(2π/N)))).
"""

from __future__ import annotations

import math
from pathlib import Path

import rosi_model as M

HERE = Path(__file__).resolve().parent
ENGINE_WAVELENGTH = 698e-9


def mass_for_engine() -> float:
    """kg: the atom mass the scene carries (see the module docstring)."""
    return M.RB87_MASS * M.WAVELENGTH / ENGINE_WAVELENGTH


def prism(n: int, r: M.Rosi) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    """(vertices m in the body frame, triangles anticlockwise from outside) of an N-gonal prism of the
    cylinder's height and area (a `Triangles` body: a `Polyhedron` hull takes at most 100 vertices)."""
    rad = r.radius * math.sqrt(2.0 * math.pi / (n * math.sin(2.0 * math.pi / n)))
    out = []
    for z in (-0.5 * r.height, 0.5 * r.height):
        for k in range(n):
            a = 2.0 * math.pi * k / n
            out.append((rad * math.cos(a), rad * math.sin(a), z))
    tri = []
    for i in range(n):
        j = (i + 1) % n
        tri += [(i, j, n + j), (i, n + j, n + i)]
    for k in range(1, n - 1):
        tri += [(n, n + k, n + k + 1), (0, k + 1, k)]
    return out, tri


def scene(config: str, kind: str, r: M.Rosi = M.ROSI, mass_scale: float = 1.0, pi_before: float | None = None,
          radial: float = 0.0) -> str:
    """The RON text of one configuration. `kind` is "cyl" or "poly<N>"; `mass_scale` multiplies every body's mass."""
    ins = M.instrument(r, pi_before)
    z0 = M.base_height(r, pi_before)
    if kind == "cyl":
        shape = (f"kind: Cylinder(radius: {r.radius!r}, length: {r.height!r}, axis: Z), pitch: 0.01, "
                 f"supersample: 4, material: None, parts: [], representation: Exact")
    else:
        pv, pt = prism(int(kind[4:]), r)
        verts = ",".join(f"({x:.13g},{y:.13g},{z:.13g})" for x, y, z in pv)  # 1e-13 m; compact: a scene file is at most 1 MiB
        tris = ",".join(f"({a},{b},{c})" for a, b, c in pt)
        shape = (f"kind: Triangles(vertices: [{verts}], triangles: [{tris}]), pitch: 0.01, supersample: 4, material: None, parts: [], "
                 f"representation: Exact")
    bodies = []
    for i, (x, y, z) in enumerate(M.cylinders(config, r, radial).tolist()):
        bodies.append(f"""        (
            label: "w{i:02d}",
            mass: {r.cylinder_mass * mass_scale!r},
            radius: 0.0,
            shape: Some(({shape})),
            motion: Static(position: ({x!r}, {y!r}, {z!r})),
            appears: None,
            vanishes: None,
        ),""")
    return f"""// Rosi et al. 2014 (arXiv:1412.7954), configuration {config}: 24 tungsten cylinders ({kind}). Written by
// docs/research/paper-experiments/make_scenes.py; regenerate rather than edit. Frame: metres, z up, the tube's
// axis at x = y = 0, the lower cloud's apogee at z = 0; the tower is the lower cloud at the first pulse.
(
    version: 1,
    name: "rosi-{config}-{kind}",
    description: "Rosi et al. 2014 source masses, configuration {config}, read with the experiment's own interferometer.",
    duration: 1.0,
    array: (
        instrument: (
            tower_height: 1.0,
            ifo_separation: {r.separation!r},
            half_sequence: {r.half!r},
            launch_velocity: {ins.launch!r},
            cycle: 2.0,
            atom_mass: {mass_for_engine()!r},
            gravity: {ins.gravity!r},
            kicks: 2,
            launch_floor: false,
            sign: LowerMinusUpper,
        ),
        towers: [
            (
                label: "lower cloud",
                position: (0.0, 0.0, {z0!r}),
                timing: (offset: 0.0),
                instrument: None,
            ),
        ],
        schedule: (jitter: None, alternate: None, gaps: None, window: None, loss: 0.0, seed: 0),
    ),
    room: None,
    floor: None,
    bodies: [
{chr(10).join(bodies)}
    ],
)
"""


def main() -> None:
    (HERE / "scenes").mkdir(exist_ok = True)
    kinds = ["cyl"] + [f"poly{n}" for n in (8, 16, 32, 64, 128, 256)]
    for kind in kinds:
        for cfg in ("C", "F"):
            (HERE / "scenes" / f"rosi-{cfg}-{kind}.ron").write_text(scene(cfg, kind), encoding = "utf-8")
    # controls for E1/E2: a 1e-3 heavier N=64 prism; the π pulse 1 ms earlier; every cylinder 1 mm further out
    for cfg in ("C", "F"):
        (HERE / "scenes" / f"rosi-{cfg}-poly64-heavy.ron").write_text(scene(cfg, "poly64", mass_scale = 1.001), encoding = "utf-8")
        (HERE / "scenes" / f"rosi-{cfg}-cyl-pi7.ron").write_text(scene(cfg, "cyl", pi_before = 0.007), encoding = "utf-8")
        (HERE / "scenes" / f"rosi-{cfg}-cyl-out1mm.ron").write_text(scene(cfg, "cyl", radial = 0.001), encoding = "utf-8")


if __name__ == "__main__":
    main()
