"""Referee's recomputation of the read-model numbers of section 2 and the omitted effects of section 5.3
that follow from closed formulae (no engine). Criteria written first: each recomputed number agrees with
the paper's printed one to the printed digits (or the difference is stated).
"""
import numpy as np
hbar = 1.054571817e-34; amu = 1.66053906660e-27
m87 = 86.908877 * amu           # 87Sr mass (AME2020 atomic mass 86.908877 u)
lam = 698e-9; n = 1000; T = 0.73; g = 9.80665
k = 2 * np.pi / lam
print("k_eff T^2 = n k T^2 = %.4e rad/(m/s^2)   (paper 4.80e9)" % (n * k * T**2))
vk = n * hbar * k / m87
print("v_kick = n hbar k / m = %.3f m/s   (paper 6.58)" % vk)
print("separation v_kick T = %.3f m   (paper 4.8)" % (vk * T))
u0 = 3.86
# arms: lower arm after launch u0; upper kicked +vk at t=0; pi pulse at T reverses relative velocity
# heights of the upper arm: z = u0 t + vk t - g t^2/2 for t<T; after the pi pulse...
t1 = np.linspace(0, T, 2001)
zu = (u0 + vk) * t1 - 0.5 * g * t1**2
print("upper arm height at T: %.3f m (apex of the upper arm is later than T? vz at T = %.2f)" % (zu[-1], u0 + vk - g * T))
# apex of the whole interferometer: highest point reached by the upper arm
# after pi pulse at T the upper arm gets -vk (becomes the lower trajectory) so its path is lower
zl = u0 * t1 - 0.5 * g * t1**2
print("launch-to-apex (upper arm to T): %.3f m; paper: arms rise up to 5.01 m" % zu[-1])
# lower arm after T: gets +vk -> rises again: height at 2T
t2 = np.linspace(T, 2*T, 1001)
zl2 = zl[-1] + (u0 - g*T + vk) * (t2 - T) - 0.5 * g * (t2 - T)**2
print("highest point of lower arm after the pi pulse: %.3f m" % zl2.max())
print("closing at 2T: upper %.4f lower %.4f" % ((zu[-1] + (u0 + vk - g*T - vk) * T - 0.5*g*T**2), zl2[-1]))
# transfer function
f = np.array([0.076, 0.24, 0.61, 1/T, 10.0])
sinc2 = lambda x: (np.sinc(x))**2    # np.sinc(x) = sin(pi x)/(pi x)
print("sinc^2(pi f T) at 0.076,0.24,0.61,1/T,10 Hz:", sinc2(f * T))
print("   1-sinc^2 at 0.076: %.4f ; at 0.24: %.4f" % (1 - sinc2(0.076*T), 1 - sinc2(0.24*T)))
# where does sinc^2 drop to 0.5, and the first sidelobe
fs = np.linspace(1e-3, 12, 400001); s = sinc2(fs * T)
i = np.argmax(s < 0.5); print("half response at f = %.3f Hz (paper 0.61)" % fs[i])
mask = (fs > 1/T*1.0) & (fs < 2/T); j = np.argmax(np.where(mask, s, 0)); print("first sidelobe %.4f at %.3f Hz (paper 0.047 at 1.96)" % (s[j], fs[j]))
last = np.where(s > 1e-2)[0].max(); print("sinc^2 last above 1e-2 at %.2f Hz (paper: below 1e-2 only above 3.7); envelope 1/(pi f T)^2 below 1e-2 above %.2f Hz (paper 4.4)" % (fs[last], 1/(np.pi*T*np.sqrt(1e-2))))
print("sinc^2 at 10 Hz: %.2e (paper 1.2e-3)" % sinc2(10*T))
print("Nyquist at 2 s cycle: %.2f Hz" % (1/(2*2.0)))
# Earth effects
Om = 7.2921159e-5; lat = np.radians(51.8)
Rn = 6.371e6
print("Earth gradient 2g/R = %.3e s^-2 ; arms opening ~ (2g/R) * z * T^2 /2 scale: %.2e m" % (2*g/Rn, 2*g/Rn * 5.0 * T**2 / 2 * 1))
# Coriolis deflection: horizontal velocity along east-west  a = -2 Om x v; vertical velocity vz gives east-west accel 2 Om cos(lat) vz
vz = 6.58 + 3.86
dz = 2 * Om * np.cos(lat) * vk * T**2 / 2
print("order-of-magnitude Coriolis deflection 2 Om cos(lat) v_kick T^2/2 = %.3f mm  (paper: up to 0.39 mm, 0.32 mm gap)" % (dz*1e3))
dz2 = 2 * Om * np.cos(lat) * (u0+vk) * T**2 / 2
print("   with the upper arm's full vertical speed (u0 + v_kick): %.3f mm" % (dz2*1e3))
print("SNR: sigma per shot from 1e-4 /sqrt(Hz) at 2 s: one-sided S/sqrt(2 dt) = %.2e ; two-sided S/sqrt(dt) = %.2e" % (1e-4/np.sqrt(4), 1e-4/np.sqrt(2)))

# --- Coriolis deflection of the two arms, east-west component: x'' = 2 Om cos(lat) z'  =>  x(t) = 2 Om cos(lat) * int (z - z0) dt
t = np.linspace(0, 2*T, 200001); dt = t[1] - t[0]
zu = np.where(t <= T, (u0 + vk) * t - 0.5 * g * t**2, 0.0)
zT_u = (u0 + vk) * T - 0.5 * g * T**2; vT_u = u0 + vk - g * T - vk       # upper arm loses the kick at the pi pulse
zT_l = u0 * T - 0.5 * g * T**2;        vT_l = u0 - g * T + vk            # lower arm gains it
tau = np.clip(t - T, 0, None)
zu = np.where(t <= T, (u0 + vk) * t - 0.5 * g * t**2, zT_u + vT_u * tau - 0.5 * g * tau**2)
zl = np.where(t <= T, u0 * t - 0.5 * g * t**2, zT_l + vT_l * tau - 0.5 * g * tau**2)
c = 2 * Om * np.cos(lat)
xu = c * np.cumsum(zu - zu[0]) * dt; xl = c * np.cumsum(zl - zl[0]) * dt
print("Coriolis (east-west) deflection at 2T: upper %.3f mm, lower %.3f mm, gap %.3f mm (paper: up to 0.39 mm, gap 0.32 mm)" % (xu[-1]*1e3, xl[-1]*1e3, (xu[-1]-xl[-1])*1e3))
print("   max |deflection| over the flight: %.3f mm" % (max(abs(xu).max(), abs(xl).max())*1e3))
