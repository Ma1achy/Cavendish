"""Sigma for the likelihood: the sum-of-OU-plus-white covariance at irregular times is dense but its
inverse action is O(N m^2) by a Kalman innovations form. Checks both against each other and times them."""
from __future__ import annotations

import math
import random
import time


def dense_sigma(times, terms, white):
    n = len(times)
    s = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            dt = abs(times[i] - times[j])
            s[i][j] = sum(s2 * math.exp(-dt / tau) for tau, s2 in terms)
        s[i][i] += white
    return s


def cholesky(a):
    n = len(a)
    l = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            v = a[i][j] - sum(l[i][k] * l[j][k] for k in range(j))
            l[i][j] = math.sqrt(v) if i == j else v / l[j][j]
    return l


def quad_dense(times, y, terms, white):
    l = cholesky(dense_sigma(times, terms, white))
    n = len(y)
    z = [0.0] * n
    for i in range(n):
        z[i] = (y[i] - sum(l[i][k] * z[k] for k in range(i))) / l[i][i]
    return sum(v * v for v in z), 2 * sum(math.log(l[i][i]) for i in range(n))


def kalman(times, y, terms, white):
    """Innovations form: states x_i (independent stationary OU), y_k = sum_i x_i(t_k) + w_k."""
    m = len(terms)
    mean = [0.0] * m
    cov = [s2 for _, s2 in terms]  # independent states: diagonal prior covariance
    # full covariance of the states is diagonal and stays diagonal under the prediction; the update
    # couples them through the scalar observation, so keep a dense m x m matrix.
    p = [[cov[i] if i == j else 0.0 for j in range(m)] for i in range(m)]
    quad = logdet = 0.0
    for k, (t, yk) in enumerate(zip(times, y)):
        if k > 0:
            dt = t - times[k - 1]
            a = [math.exp(-dt / tau) for tau, _ in terms]
            mean = [a[i] * mean[i] for i in range(m)]
            p = [[a[i] * a[j] * p[i][j] + ((terms[i][1] * (1 - a[i] * a[i])) if i == j else 0.0) for j in range(m)] for i in range(m)]
        s = sum(p[i][j] for i in range(m) for j in range(m)) + white  # innovation variance
        innov = yk - sum(mean)
        quad += innov * innov / s
        logdet += math.log(s)
        gain = [sum(p[i][j] for j in range(m)) / s for i in range(m)]  # P H^T / S, H = (1, ..., 1)
        mean = [mean[i] + gain[i] * innov for i in range(m)]
        row = [sum(p[i][j] for j in range(m)) for i in range(m)]
        p = [[p[i][j] - gain[i] * row[j] for j in range(m)] for i in range(m)]
    return quad, logdet


def main() -> None:
    rng = random.Random(4)
    terms = [(2.0, 0.5), (30.0, 0.8), (400.0, 1.0), (6000.0, 1.4)]
    white = 0.3
    print("Sigma = sum_i sigma_i^2 exp(-|dt|/tau_i) + white I at irregular times (jittered 1.46 s cycle); dense Cholesky vs Kalman innovations")
    for n in (30, 120, 300):
        times = [1.46 * k + rng.uniform(-0.1, 0.1) for k in range(n)]
        y = [rng.gauss(0, 1.5) for _ in range(n)]
        t0 = time.perf_counter()
        qd, ld = quad_dense(times, y, terms, white)
        t1 = time.perf_counter()
        qk, lk = kalman(times, y, terms, white)
        t2 = time.perf_counter()
        print(f"  N = {n:4d}: y' Sigma^-1 y dense {qd:.10f} Kalman {qk:.10f} (rel. diff {abs(qd - qk) / qd:.1e}); log det dense {ld:.10f} Kalman {lk:.10f} (diff {abs(ld - lk):.1e}); time dense {t1 - t0:.3f} s, Kalman {t2 - t1:.3f} s (pure Python)")
    print("  Cholesky is O(N^3), the Kalman form O(N m^2): at N = 10^4 shots and m = 16 terms that is 3e11 vs 3e6 multiply-adds (arithmetic, not a measurement)")


if __name__ == "__main__":
    main()
