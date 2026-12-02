"""P1-P2 of CRITERIA.md: Peterson (1993), USGS Open-File Report 93-322, Tables 3 and 4, transcribed from the scan.

    python3 -I peterson.py

NLNM/NHNM acceleration PSD (dB ref 1 (m/s^2)^2/Hz) = A + B log10(P), P the period in s, segment by segment (Table 3 and
Table 4, pp. 33-34 of the report); displacement PSD = acceleration PSD + 20 log10(P^2/4 pi^2) dB ref 1 m^2/Hz (the
tables' own footer). The check of the transcription is that adjacent segments meet.
"""
import numpy as np

NLNM = [(0.10, -162.36, 5.64), (0.17, -166.7, 0.00), (0.40, -170.00, -8.30), (0.80, -166.40, 28.90), (1.24, -168.60, 52.48),
        (2.40, -159.98, 29.81), (4.30, -141.10, 0.00), (5.00, -71.36, -99.77), (6.00, -97.26, -66.49), (10.00, -132.18, -31.57),
        (12.00, -205.27, 36.16), (15.60, -37.65, -104.33), (21.90, -114.37, -47.10), (31.60, -160.58, -16.28), (45.00, -187.50, 0.00),
        (70.00, -216.47, 15.70), (101.00, -185.00, 0.00), (154.00, -168.34, -7.61), (328.00, -217.43, 11.90), (600.00, -258.28, 26.60),
        (10000.00, -346.88, 48.75)]
NHNM = [(0.10, -108.73, -17.23), (0.22, -150.34, -80.50), (0.32, -122.31, -23.87), (0.80, -116.85, 32.51), (3.80, -108.48, 18.08),
        (4.60, -74.66, -32.95), (6.30, 0.66, -127.18), (7.90, -93.37, -22.42), (15.40, 73.54, -162.98), (20.00, -151.52, 10.01),
        (354.80, -206.66, 31.63)]


def acc_db(table, p):
    p = np.asarray(p, float)
    out = np.empty_like(p)
    starts = np.array([row[0] for row in table])
    idx = np.clip(np.searchsorted(starts, p, side="right") - 1, 0, len(table) - 1)
    for k, pk in enumerate(p.flat):
        _, a, b = table[idx.flat[k]]
        out.flat[k] = a + b * np.log10(pk)
    return out


def disp_asd(table, f):
    p = 1.0 / np.asarray(f, float)
    d = acc_db(table, p) + 20.0 * np.log10(p**2 / (4.0 * np.pi**2))
    return np.sqrt(10.0 ** (d / 10.0))  # m/sqrt(Hz), taking the tabulated PSD as one-sided (not stated on the pages read)


def joins(table):
    """Largest jump (dB) between a segment's end and the next segment's start, at the join period."""
    worst = 0.0
    for (p0, a0, b0), (p1, a1, b1) in zip(table[:-1], table[1:]):
        worst = max(worst, abs((a0 + b0 * np.log10(p1)) - (a1 + b1 * np.log10(p1))))
    return worst


print(f"P1 continuity (largest jump at a join): NLNM {joins(NLNM):.3f} dB, NHNM {joins(NHNM):.3f} dB (criterion <= 0.5 dB):",
      "PASS" if max(joins(NLNM), joins(NHNM)) <= 0.5 else "FAIL")
bad = [list(row) for row in NLNM]
bad[8][2] = bad[8][2] * 1.01  # the control: one slope altered by 1 %
print(f"  control, one NLNM slope x 1.01: {joins([tuple(r) for r in bad]):.3f} dB ->", "breaks continuity as it should" if joins([tuple(r) for r in bad]) > 0.5 else "CONTROL DID NOT FAIL")
for name, tab in (("NLNM", NLNM), ("NHNM", NHNM)):
    print(f"{name} displacement ASD at 0.2 Hz (5 s): {disp_asd(tab, 0.2):.3e} m/sqrt(Hz); acceleration {acc_db(tab, 5.0):.2f} dB")
print("P1 hand value, NLNM at 5 s: A + B log10 P = -71.36 - 99.77*0.69897 = -141.10 dB; displacement -141.10 - 3.97 = -145.07 dB -> ASD",
      f"{10 ** (-145.07 / 20):.3e}")
print("NLNM, NHNM displacement ASD (m/sqrt(Hz)) by frequency:")
for f in (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0):
    print(f"  {f:5.2f} Hz: NLNM {disp_asd(NLNM, f):.2e}   NHNM {disp_asd(NHNM, f):.2e}   placeholder {1e-7 * np.exp(-0.5 * (np.log2(f / 0.2) / 0.5) ** 2):.2e}")
print(f"P2: placeholder peak 1e-7 m/sqrt(Hz) at 0.2 Hz is {1e-7 / disp_asd(NLNM, 0.2):.2f} x the NLNM and {1e-7 / disp_asd(NHNM, 0.2):.4f} x the NHNM there")
