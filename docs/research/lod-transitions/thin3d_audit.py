"""Throwaway CPU audit for docs/research/lod-transitions.md section 11: 3D thin and overhanging structure.

Criteria written BEFORE measuring:
  T1  A coarse rule keeps a 3D structure if its symmetric-difference thickness E (metres: twice the
      largest inscribed radius of the voxels where the coarse shape and the fine matter disagree, matter
      lost, matter added or air filled alike) is at most 0.5 cell at every level up to the one where the
      feature is thinner than a cell.
  T2  The bridge's gap: at least 95 % of the air under the deck stays air at every level whose cell is
      at most a third of the gap.
  T3  Control arms: a height field and a majority vote must fail T1 and T2 (E far above 0.5 cell).
Rules: heightfield (column filled below its any-cover top), majority (mean >= 0.5, nearest), anycover (OR),
fraction (trilinear of the mean >= 0.5: the surface-nets iso surface, no QEF).
numpy + scipy only; about 2 minutes.
"""
import numpy as np
from scipy import ndimage

P = 0.1                                   # fine pitch, metres
F_PX = 540 / np.tan(np.radians(17.5)) * 1.41   # f with the 16:9 corner factor (lod_audit.py part G)


def grid(x, y, z):
    return np.zeros((round(x / P), round(y / P), round(z / P)), bool)


def box(g, lo, hi):
    s = tuple(slice(round(a / P), round(b / P)) for a, b in zip(lo, hi))
    g[s] = True


def scene_bridge():
    g = grid(26, 10, 9)
    box(g, (0, 0, 0), (26, 10, 1))                    # ground, 1 m
    box(g, (3, 1, 1), (4, 9, 4))                      # piers 1 m thick, deck clearance 3 m
    box(g, (22, 1, 1), (23, 9, 4))
    box(g, (3, 1, 4), (23, 9, 5))                     # deck 1 m thick, 20 x 8 m
    for x in np.arange(3.0, 23.0, 1.0):               # railing: posts 0.1 m, 1 m high
        for y in (1.0, 8.9):
            box(g, (x, y, 5), (x + 0.1, y + 0.1, 6))
    for y in (1.0, 8.9):
        box(g, (3, y, 5.9), (23, y + 0.1, 6))         # top rail 0.1 m
    return g, {"gap": ((4, 22), (1, 9), (1, 4))}


def scene_tree():
    g = grid(10, 10, 13)
    box(g, (0, 0, 0), (10, 10, 0.5))
    X, Y, Z = np.meshgrid(*(np.arange(n) * P + P / 2 for n in g.shape), indexing="ij")
    g |= ((X - 5) ** 2 + (Y - 5) ** 2 < 0.4 ** 2) & (Z < 7)                     # trunk r 0.4 m
    rng = np.random.default_rng(1)
    for _ in range(10):                                                          # branches r 0.1 m
        a = rng.uniform(0, 6.28)
        for t in np.linspace(0, 3, 150):
            c = np.array([5 + t * np.cos(a), 5 + t * np.sin(a), 6 + t * 0.6])
            g |= ((X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2) < 0.1 ** 2
    noise = ndimage.gaussian_filter(rng.normal(size=g.shape), 3)                # canopy: 0.6 m clumps
    canopy = (((X - 5) / 3.2) ** 2 + ((Y - 5) / 3.2) ** 2 + ((Z - 9.5) / 2.6) ** 2 < 1) & (noise > np.quantile(noise, 0.45))
    return g | canopy, {}


def scene_arch():
    g = grid(12, 6, 6)
    box(g, (0, 0, 0), (12, 6, 0.3))
    X, Y, Z = np.meshgrid(*(np.arange(n) * P + P / 2 for n in g.shape), indexing="ij")
    r = np.hypot(X - 6, Z - 0.3)
    g |= (r > 2.5) & (r < 3.3) & (Z > 0.3) & (Y > 2) & (Y < 4)                  # ring 0.8 m thick, 2 m deep
    return g, {"gap": ((3.6, 8.4), (2, 4), (0.3, 1.5))}


def scene_overhang():
    g = grid(14, 6, 10)
    box(g, (0, 0, 0), (14, 6, 0.5))
    box(g, (0, 0, 0.5), (4, 6, 9))                                              # cliff
    box(g, (4, 0, 5), (7, 6, 6.5))                                              # overhang 3 m out, 1.5 m thick; cave beneath
    return g, {"gap": ((4, 7), (0, 6), (0.5, 5))}


def scene_thin():
    g = grid(20, 8, 8)
    box(g, (0, 0, 0), (20, 8, 0.5))
    box(g, (2, 2, 0.5), (12, 2.3, 3.5))                                         # wall 0.3 m
    box(g, (14, 4, 0.5), (14.1, 4.1, 6.5))                                      # pole 0.1 m
    box(g, (14, 4, 6.4), (19, 4.1, 6.5))                                        # wire/bar 0.1 m
    return g, {}


def coarsen(g, s, rule):
    sh = tuple((n // s) * s for n in g.shape)
    g = g[:sh[0], :sh[1], :sh[2]]
    blocks = g.reshape(sh[0] // s, s, sh[1] // s, s, sh[2] // s, s)
    mean = blocks.mean(axis=(1, 3, 5))
    up = lambda a: np.repeat(np.repeat(np.repeat(a, s, 0), s, 1), s, 2)
    if rule == "anycover":
        return g, up(mean > 0)
    if rule == "majority":
        return g, up(mean >= 0.5)
    if rule == "heightfield":
        occ = mean > 0
        top = np.where(occ.any(2), occ.shape[2] - 1 - np.argmax(occ[:, :, ::-1], axis=2), -1)
        zi = np.arange(occ.shape[2])[None, None, :]
        return g, up(zi <= top[:, :, None])
    return g, ndimage.zoom(mean, s, order=1, mode="nearest", grid_mode=True) >= 0.5   # fraction


def thickness(mask):
    if not mask.any():
        return 0.0
    return (2 * ndimage.distance_transform_edt(mask).max() - 1) * P


def run():
    rules = ("heightfield", "majority", "anycover", "fraction")
    for name, scene in (("bridge", scene_bridge), ("tree", scene_tree), ("arch", scene_arch),
                        ("overhang", scene_overhang), ("thin wall+pole+wire", scene_thin)):
        g, info = scene()
        print("== %s (%d x %d x %d cells, %d solid)" % (name, *g.shape, g.sum()))
        for rule in rules:
            row = []
            for s in (2, 4, 8, 16):
                f, c = coarsen(g, s, rule)
                E = thickness(f ^ c)
                mass = c.sum() / max(f.sum(), 1)
                row.append("cell %.1f m: E %.2f m (%.2f cell, usable beyond %.0f m, drawn/true %.2f)"
                           % (s * P, E, E / (s * P), E * F_PX, mass))
            print("  %-12s " % rule + " | ".join(row))
        if "gap" in info:
            (x0, x1), (y0, y1), (z0, z1) = info["gap"]
            sl = tuple(slice(round(a / P), round(b / P)) for a, b in ((x0, x1), (y0, y1), (z0, z1)))
            for rule in rules:
                kept = []
                for s in (2, 4, 8, 16):
                    f, c = coarsen(g, s, rule)
                    air = ~f[sl]
                    kept.append("%.0f %%" % (100 * (air & ~c[sl]).sum() / max(air.sum(), 1) * 0 + 100 * (air & ~c[sl]).sum() / max(air.sum(), 1)))
                print("  gap air kept %-12s cells 0.2/0.4/0.8/1.6 m: %s" % (rule, ", ".join(kept)))


if __name__ == "__main__":
    run()
