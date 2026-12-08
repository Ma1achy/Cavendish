"""CPU audit for docs/research/audio.md, part D: diffraction.  numpy only; seconds.

Reference: the Fresnel-Kirchhoff scalar integral over the open part of an infinitely thin, rigid screen
(p(P) = (j k / 4 pi) integral_A [exp(-jk(r1 + r2)) / (r1 r2)] (cos_1 + cos_2)/2 dA, free field p0 = exp(-jkr)/r),
accurate when the apertures are many wavelengths wide, and the exact-in-the-limit Fresnel knife-edge function.

Criteria, written BEFORE running:
 [Correction made while running: the Fresnel parameter is v = sqrt(4 delta/lambda) = sqrt(2 N), N = 2 delta/lambda; the
 first version used sqrt(N) and the Kirchhoff reference exposed it as a 3 dB error in deep shadow.]
 D1 Fresnel integral by contour rotation (no scipy) agrees with the series at v = 0 (F = 1/2, 6.02 dB) and with
    the well-known asymptote A(v) ~ 20 lg(pi v sqrt(2)... ) i.e. for v >> 1 the attenuation 20 lg(pi v ... ) (checked
    against direct quadrature of the real and imaginary parts to 1e-6).
 D2 A half-plane (knife edge) screen: the Fresnel-Kirchhoff integral over the open half plane equals the knife-edge
    function A(v) to 0.2 dB at f = 500 Hz for v in [-1, 3] (it is the same theory; this tests our integration).
 D3 Maekawa's empirical A = 10 lg(3 + 20 N), N = 2 delta / lambda: its error against A(v) = -20 lg|F(v)| over
    N in [0.01, 100] is reported; it is a design-chart formula, so the bound is stated from the numbers: max |error|.
 D4 A wall with a slot (width w, long in z) between source and receiver: the Kirchhoff reference level (dB re free field)
    at receivers along a line behind the wall, in the geometric shadow, compared with (a) the geometric answer (0 or
    -inf), (b) the single nearest-edge knife-edge model with N from the path via the edge, (c) the two-edge model: sum of the
    two edge fields as complex amplitudes (each edge: the half-plane diffraction field with the other edge's side removed).
    Criterion for the cheap tier (b): within 3 dB of the reference once the receiver is more than one Fresnel zone
    inside the shadow and w > 3 lambda; a narrower slot (w < lambda) is reported as the model's limit.
 D5 The cost: path search around the slot costs one extra shortest-path query per edge; reported only as counts.
"""
import math
import numpy as np

C0 = 343.2


def fresnel_F(v):
    """F(v) = (1 + j)/2 * integral_v^inf exp(-j pi t^2 / 2) dt, by rotating the contour t = v + u e^{-j pi/4}."""
    v = np.atleast_1d(np.asarray(v, float))
    u = np.linspace(0, 8, 8001)
    du = u[1] - u[0]
    out = np.empty(len(v), complex)
    e = np.exp(-1j * math.pi / 4)
    for i, vi in enumerate(v):
        t = vi + u * e
        integrand = np.exp(-1j * math.pi * t * t / 2) * e
        out[i] = (1 + 1j) / 2 * (np.sum(integrand) - 0.5 * (integrand[0] + integrand[-1])) * du
    return out


def fresnel_direct(v):
    """Direct quadrature for D1: truncated at 200 with the leading asymptotic tail added."""
    t = np.linspace(v, 400.0, 4_000_001)
    f = np.exp(-1j * math.pi * t * t / 2)
    I = np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(t))
    tail = np.exp(-1j * math.pi * 400.0 ** 2 / 2) / (-1j * math.pi * 400.0) * (-1)    # int_T^inf e^{-j pi t^2/2} ~ e^{-j pi T^2/2}/(j pi T)
    tail = np.exp(-1j * math.pi * 400.0 ** 2 / 2) / (1j * math.pi * 400.0)
    return (1 + 1j) / 2 * (I + tail)


def knife_A(v):
    return -20 * np.log10(np.abs(fresnel_F(v)))


def maekawa(N):
    return 10 * np.log10(3 + 20 * np.asarray(N, float))


def main():
    print("D1  F(0) =", np.round(fresnel_F(0.0)[0], 6), "(expect 0.5+0j); A(0) =", round(float(knife_A(0.0)[0]), 3), "dB")
    for v in (-1.0, 0.5, 2.0):
        a, b = fresnel_F(v)[0], fresnel_direct(v)
        print(f"    v = {v:+.1f}: contour {a:.7f}  direct {b:.7f}  |diff| {abs(a - b):.1e}")
    print("D3  Maekawa 10 lg(3 + 20 N) against the exact knife edge A(v), v = sqrt(2 N) (shadow side, v > 0):")
    worst = 0.0
    for N in (0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0):
        A = float(knife_A(math.sqrt(2 * N))[0]); M = float(maekawa(N)); worst = max(worst, abs(A - M))
        print(f"    N {N:7.2f}: exact {A:6.2f} dB  Maekawa {M:6.2f} dB  diff {M - A:+5.2f}")
    print(f"D3 max |Maekawa - exact| = {worst:.2f} dB over this range")
    # D4 geometry: wall in the plane x = 0, source at (-d1, 0, 0), receiver at (d2, y, 0) (z irrelevant: slot long in z -> 2-D)
    f = 500.0; k = 2 * math.pi * f / C0; lam = C0 / f
    global d1, d2
    d1, d2 = 3.0, 4.0
    def kirchhoff_slot(w, y_recv, y0=0.0, zmax=40.0, nz=801, ny=801, taper_y_far=False):
        # aperture: y in [y0 - w/2, y0 + w/2], z in [-zmax, zmax]; source on the axis (y = 0, z = 0)
        ys = np.linspace(y0 - w / 2, y0 + w / 2, ny); zs = np.linspace(-zmax, zmax, nz)
        Y, Z = np.meshgrid(ys, zs, indexing="ij")
        r1 = np.sqrt(d1 ** 2 + Y ** 2 + Z ** 2)
        r2 = np.sqrt(d2 ** 2 + (y_recv - Y) ** 2 + Z ** 2)
        c1, c2 = d1 / r1, d2 / r2
        # a smooth taper over the outer 30 % of the z range (and of the far y end for a half plane) removes the edge waves
        # that truncating the integral would add; the open part of the screen is unaffected near the axis (z = 0)
        wz = np.clip((zmax - np.abs(Z)) / (0.3 * zmax), 0, 1); wz = 0.5 - 0.5 * np.cos(math.pi * wz)
        wy = np.ones_like(Y)
        if taper_y_far:
            t = np.clip((ys[-1] - Y) / (0.3 * w), 0, 1); wy = 0.5 - 0.5 * np.cos(math.pi * t)
        integrand = np.exp(-1j * k * (r1 + r2)) / (r1 * r2) * (c1 + c2) / 2 * wz * wy
        # integrate with trapezoid; z decay is slow (1/r^2) but oscillation averages; truncation reported by comparing zmax 40 vs 20
        I = np.trapezoid(np.trapezoid(integrand, zs, axis=1), ys)
        p = 1j * k / (2 * math.pi) * I          # Rayleigh-Sommerfeld/Kirchhoff with obliquity (cos1 + cos2)/2: an open screen gives p0
        rd = math.sqrt((d1 + d2) ** 2 + y_recv ** 2)
        p0 = np.exp(-1j * k * rd) / rd
        return 20 * math.log10(abs(p) / abs(p0)), p, p0
    # normalisation check: a fully open screen must give 0 dB (Huygens: p = p0)
    L, p, p0 = kirchhoff_slot(400.0, 0.0, ny=4001, nz=1601, zmax=200.0)
    print(f"D2  open-screen normalisation (slot 400 m wide): {L:+.2f} dB re free field (expect ~0: the calibration)")
    norm_db = 0.0
    print('D2 criterion (written first): Kirchhoff = knife edge within 0.2 dB.  The knife-edge function is paraxial, so it is tested twice: at the 3 m / 4 m geometry (wide angles) and at 30 m / 40 m (paraxial).')
    # D2 half plane: slot from y = 0 (edge) to y = +L (open side), receiver at y_r: compare to knife edge
    print("D2  half-plane (open for y > 0), receiver at y_r (negative y_r = in the geometric shadow), 500 Hz:")
    for yr in (3.0, 1.0, 0.0, -0.5, -1.0, -2.0, -3.0):
        L, _, _ = kirchhoff_slot(300.0, yr, y0=150.0, ny=6001, nz=801, zmax=60.0, taper_y_far=True)
        # path difference over the edge at y = 0: source (-d1, 0, 0), receiver (d2, yr, 0)
        delta = math.sqrt(d1 ** 2 + 0) + math.sqrt(d2 ** 2 + yr ** 2) - math.sqrt((d1 + d2) ** 2 + yr ** 2) if False else \
            (math.hypot(d1, 0.0) + math.hypot(d2, yr)) - math.hypot(d1 + d2, yr)
        # signed v: positive in the shadow.  Edge at y=0, straight line from source (y=0) to receiver crosses the screen plane at y = yr d1/(d1+d2)
        y_line = yr * d1 / (d1 + d2)
        v = math.sqrt(4 * abs(delta) / lam) * (1 if y_line < 0 else -1)
        A = float(knife_A(v)[0])
        print(f"    y_r {yr:+5.1f}: Kirchhoff {L - norm_db:+7.2f} dB   knife edge (v {v:+.2f}) {-A:+7.2f} dB   diff {L - norm_db + A:+5.2f}")
    d1s, d2s = d1, d2
    d1, d2 = 30.0, 40.0
    print("D2p half-plane at d1 = 30 m, d2 = 40 m (paraxial), 500 Hz:")
    for yr in (6.0, 2.0, 0.0, -2.0, -6.0, -12.0):
        L, _, _ = kirchhoff_slot(600.0, yr, y0=300.0, ny=12001, nz=1201, zmax=120.0, taper_y_far=True)
        delta = (math.hypot(d1, 0.0) + math.hypot(d2, yr)) - math.hypot(d1 + d2, yr)
        v = math.sqrt(4 * abs(delta) / lam) * (1 if yr * d1 / (d1 + d2) < 0 else -1)
        A = float(knife_A(v)[0])
        print(f"    y_r {yr:+6.1f}: Kirchhoff {L:+7.2f} dB   knife edge (v {v:+.2f}) {-A:+7.2f} dB   diff {L + A:+5.2f}")
    d1, d2 = d1s, d2s
    # D4 slot
    print("D4  slot of width w centred at y = 0, receivers behind the wall at y_r (500 Hz, lambda = %.2f m, source on the axis):" % lam)
    for w in (0.5, 2.0, 5.0):
        print(f"    w = {w} m ({w / lam:.1f} lambda)")
        for yr in (0.0, 1.0, 2.0, 4.0, 6.0, 9.0):
            L, p, p0 = kirchhoff_slot(w, yr, ny=3001, nz=801, zmax=60.0)
            ref = L - norm_db
            geo_in = abs(yr) <= w / 2 * (d1 + d2) / d1       # geometric light region at the receiver plane
            # nearest edge knife-edge: edge at y_e = +- w/2 on the side nearer the receiver's shadow
            ye = w / 2 if yr > 0 else -w / 2
            delta = math.hypot(d1, ye) + math.hypot(d2, yr - ye) - math.hypot(d1 + d2, yr)
            N = 2 * delta / lam
            if geo_in:
                b = 0.0
                tag = "lit"
            else:
                b = -float(knife_A(math.sqrt(4 * delta / lam))[0])
                tag = "shadow"
            print(f"      y_r {yr:4.1f}: ref {ref:+7.2f} dB   {tag:6s}  nearest-edge model {b:+7.2f} dB (N {N:5.2f})  diff {b - ref:+6.2f}")
    print("D5 cost: the nearest-edge model needs the shortest path round the slot's edge: one extra path query per source-listener pair per edge visited.")


main()
