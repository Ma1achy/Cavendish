"""CPU audit of volumetric glow (single-scatter haze around a lamp) read from a sampled light volume, for
docs/research/bloom-and-post.md.  numpy only; seconds; deterministic (seeded).

Question: the light volume of TASK-S21-10 holds irradiance at cell centres (a clipmap, cell size c). A haze pass marches
the view ray and integrates sigma_s * E(x) / (4 pi) along it (non-absorbing, isotropic medium, single scattering). How
far from a lamp is this accurate, in cells?

Reference: a point lamp of power 1 with a softened core eps (the emitter is a cube of side a, so its field saturates at a
distance of about a/2): E(d) = 1 / (4 pi (d^2 + eps^2)).  Along a ray whose closest approach to the lamp is h, the
integral over t in [t0, t1] is  (atan(t1 / s) - atan(t0 / s)) / (4 pi s)  with s = sqrt(h^2 + eps^2).

Criterion, written BEFORE running: the marched integral through a trilinear volume at cell size c (step c / 2) is
within 10 % of the reference for closest approach h >= 2 c, for any sub-cell position of the lamp; it is reported for
h < 2 c.  The control arm: the lamp's own field sampled at cell centres with the lamp INSIDE a cell (h < c / 2) must fail
(the volume cannot show a core smaller than its cell), which is why a near-field analytic term is considered.
"""

import numpy as np

rng = np.random.default_rng(11)


def trilinear(vol, p):
    """vol[z, y, x] at cell centres at integer + 0.5; p in cell units, shape (n, 3) as x, y, z."""
    q = p - 0.5
    i0 = np.floor(q).astype(int)
    f = q - i0
    out = 0.0
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                out = out + w * vol[i0[:, 2] + dz, i0[:, 1] + dy, i0[:, 0] + dx]
    return out


def run(c, eps, h_over_c, trials=40, half=24):
    n = 2 * half
    ax = np.arange(n) + 0.5
    zz, yy, xx = np.meshgrid(ax, ax, ax, indexing="ij")
    errs = []
    for _ in range(trials):
        lamp = np.array([n / 2, n / 2, n / 2]) + rng.uniform(-0.5, 0.5, 3)  # sub-cell position, in cell units
        # the field at the cell centres, in world units (cell size c): distances in cell units * c
        d2 = ((xx - lamp[0]) ** 2 + (yy - lamp[1]) ** 2 + (zz - lamp[2]) ** 2) * c * c
        vol = 1.0 / (4 * np.pi * (d2 + eps * eps))
        # a random ray direction and a closest approach h (in cells)
        u = rng.normal(size=3)
        u /= np.linalg.norm(u)
        v = np.cross(u, rng.normal(size=3))
        v /= np.linalg.norm(v)
        h = h_over_c
        t_len = 18.0
        ts = np.arange(-t_len, t_len, 0.5)  # step c / 2
        pts = lamp[None, :] + (h * v)[None, :] + ts[:, None] * u[None, :]
        e = trilinear(vol, pts)
        got = e.sum() * 0.5 * c  # world length
        s = np.sqrt((h * c) ** 2 + eps**2)
        ref = (np.arctan((t_len * c) / s) - np.arctan((-t_len * c) / s)) / (4 * np.pi * s)
        errs.append(got / ref - 1.0)
    errs = np.array(errs)
    return np.abs(errs).max(), errs.mean()


def main():
    print("== volumetric glow read from a trilinear light volume of cell size c; the lamp's core eps = 0.5 m (a one-metre voxel emitter)")
    print("   c [m]   h/c    worst |error| over 40 random lamp offsets and rays     mean error")
    for c in (0.5, 1.0, 2.0):
        for hc in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 8.0):
            worst, mean = run(c, 0.5, hc)
            flag = "" if (hc >= 2.0 and worst <= 0.10) or hc < 2.0 else "   <-- criterion fails"
            print(f"   {c:4.1f}  {hc:5.2f}   {100*worst:8.2f} %                                        {100*mean:+8.2f} %{flag}")


if __name__ == "__main__":
    main()
