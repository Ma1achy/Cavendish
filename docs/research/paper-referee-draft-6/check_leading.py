"""Referee's own recomputation of where the leading read k_eff T^2 dg_z agrees with the flight integral (paper section 2).

Written from the physics only (eq. 1 of the paper, instantaneous kicks, uniform g, 87Sr n = 1000, T = 0.73 s,
u0 = 3.86 m/s, two interferometers 5 m apart), without the paper's scripts. Static point mass.

Criteria, written before running:
  L1  with g_z = -dV/dz the two reads are equal for a uniform gradient (calibrates the sign) to 1e-12.
  L2  for a point mass level with the lower launch point, the distances beyond which |flight/leading - 1| stays
      below 10 % and 1 % are within 10 % of the paper's 29 m and 94 m.
  L3  for a point mass 1.5 m from the lower launch, the flight read is positive and 1.6-3.3 times smaller than
      the leading read (paper, 2 m sphere 3.3 / meshes 1.6-2.3) -- here for a point mass at the centre of the body.
  L4  the 1/d fall of the difference far away: |flight/leading - 1| * d is constant to 10 % between 100 and 400 m.
"""
import numpy as np
hbar = 1.054571817e-34; amu = 1.66053906660e-27
m = 86.908877 * amu; lam = 698e-9; n = 1000; T = 0.73; g = 9.80665; u0 = 3.86
k = 2 * np.pi / lam; vk = n * hbar * k / m; keff_T2 = n * k * T**2; DR = 5.0
N = 20001
t = np.linspace(0, 2 * T, N)
tau = np.clip(t - T, 0, None)
zT_u = (u0 + vk) * T - 0.5 * g * T**2; vT_u = u0 - g * T
zT_l = u0 * T - 0.5 * g * T**2;        vT_l = u0 - g * T + vk
zu = np.where(t <= T, (u0 + vk) * t - 0.5 * g * t**2, zT_u + vT_u * tau - 0.5 * g * tau**2)
zl = np.where(t <= T, u0 * t - 0.5 * g * t**2, zT_l + vT_l * tau - 0.5 * g * tau**2)
w = np.ones(N); w[0] = w[-1] = 0.5; w *= t[1] - t[0]            # trapezoid weights
mh = m / hbar

def flight(V, z0=0.0):
    """Delta Phi = d phi_1 - d phi_2, d phi_k = (m/hbar) int [V(z_u+z_k) - V(z_l+z_k)] dt, interferometer 1 the lower."""
    f = lambda zk: mh * np.sum(w * (V(zu + zk) - V(zl + zk)))
    return f(0.0) - f(DR)

# L1: uniform gradient V = -Gamma z^2/2, g_z = Gamma z
Gam = 3e-6
print("L1 uniform gradient: flight / (k T^2 dg) - 1 = %.1e" % (flight(lambda z: -0.5 * Gam * z**2) / (keff_T2 * Gam * DR) - 1))

def point(d, zs, dx=0.0):
    """Potential V = -GM/r (M = 1 kg per G, i.e. GM = 1 m^3/s^2) along the vertical line through the launch point, source at (d, 0, zs)."""
    V = lambda z: -1.0 / np.sqrt(d**2 + (z - zs)**2)
    gz = lambda z: -(z - zs) / (d**2 + (z - zs)**2) ** 1.5    # g_z = -dV/dz ... = -(z - zs)/r^3 * (+1)? sign fixed below
    return V, gz
def ratio(d, zs):
    V, _ = point(d, zs)
    gz = lambda z: -(1.0) * (z - zs) / (d**2 + (z - zs)**2) ** 1.5 * (-1.0)
    # g_z = -dV/dz with V = -1/r: dV/dz = (z - zs)/r^3, so g_z = -(z - zs)/r^3
    gz = lambda z: -(z - zs) / (d**2 + (z - zs)**2) ** 1.5
    lead = keff_T2 * (gz(DR) - gz(0.0)) * mh * 0 + keff_T2 * (gz(DR) - gz(0.0))
    return flight(V) / lead, flight(V), lead

for label, zs in (("level with the lower launch (z_s = 0)", 0.0), ("between the launch points (z_s = 2.5)", 2.5), ("mid-tower (z_s = 5)", 5.0)):
    ds = np.geomspace(2, 3000, 4000)
    r = np.array([ratio(d, zs)[0] for d in ds])
    dev = np.abs(r - 1)
    def beyond(tol):
        bad = np.where(dev > tol)[0]
        return ds[bad.max() + 1] if len(bad) and bad.max() + 1 < len(ds) else float("nan")
    print("L2 %-42s 10%% beyond %.0f m, 1%% beyond %.0f m" % (label, beyond(0.10), beyond(0.01)))
    if zs == 0.0:
        d100, d400 = 100.0, 400.0
        print("   L4 |r-1|*d at 100 m: %.2f ; at 400 m: %.2f" % (abs(ratio(d100, 0)[0] - 1) * d100, abs(ratio(d400, 0)[0] - 1) * d400))
# L3: near field, point mass 1.5 m from the lower launch point, level with it and 17 degrees above it (the paper's ray: launch 17 deg below the body)
for d, zs, lab in ((1.5, 0.0, "level, 1.5 m"), (1.5 * np.cos(np.radians(17)), 1.5 * np.sin(np.radians(17)), "body 17 deg above launch, 1.5 m"), (2.0, 0.0, "level, 2 m")):
    r, f_, l_ = ratio(d, zs)
    print("L3 %-34s flight %+.4e  leading %+.4e  flight/leading = %+.3f" % (lab, f_, l_, r))

# L5: the paper's tower ray -- the lower launch point 17 degrees below the body, distance s from launch to the body.
print()
ang = np.radians(17.0)
ss = np.geomspace(2, 5000, 6000)
rr = np.array([ratio(s * np.cos(ang), s * np.sin(ang))[0] for s in ss])
dev = np.abs(rr - 1)
def beyond_ray(tol):
    bad = np.where(dev > tol)[0]
    return ss[bad.max() + 1]
print("L5 ray at 17 deg: 10%% beyond %.0f m (paper: 44-68 m), 1%% beyond %.0f m (paper: ~640 m)" % (beyond_ray(0.10), beyond_ray(0.01)))
for s in (100.0, 400.0):
    r = ratio(s * np.cos(ang), s * np.sin(ang))[0]
    print("   at %.0f m: |flight/leading - 1| = %.2f %%  (paper: 5.5 %% at 100 m, 1.5 %% at 400 m)" % (s, 100 * abs(r - 1)))
