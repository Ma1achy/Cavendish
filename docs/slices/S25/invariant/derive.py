"""TASK-S25-05: the cube series' Q_l in the cube's invariants, derived exactly.

Q_l's monomials come from the same derivation as `cav-core`'s `q_terms` (the cube's moments and
Legendre's coefficients) in exact rationals; homogenised by sigma_1 = X + Y + Z (X = n_x^2, ...;
1 on the unit sphere) and reduced to the elementary symmetric polynomials, they give the
coefficients of sigma_2^i sigma_3^j printed below: `kernel.rs`' `INVARIANT`. Run with Python 3:
`python derive.py` (prints the table, checks it numerically, writes table.json beside it).
"""

from __future__ import annotations

import itertools
import math
import random
from collections import defaultdict
from fractions import Fraction as F
from math import factorial

def mean_power(e):
    return F(0) if e % 2 else F(1, e+1)

def q_terms(l):
    terms = defaultdict(F)
    for j in range(l//2+1):
        c = (1 if j%2==0 else -1) * F(
            factorial(2*l-2*j), 2**l * factorial(j)*factorial(l-j)*factorial(l-2*j)
        )
        m = l-2*j
        for a in range(m+1):
            for b in range(m-a+1):
                cc = m-a-b
                multi = F(factorial(m), factorial(a)*factorial(b)*factorial(cc))
                avg = F(0)
                for p in range(j+1):
                    for q in range(j-p+1):
                        t = j-p-q
                        w = F(factorial(j), factorial(p)*factorial(q)*factorial(t))
                        avg += w*mean_power(a+2*p)*mean_power(b+2*q)*mean_power(cc+2*t)
                coef = c*multi*avg
                if coef != 0:
                    terms[(a,b,cc)] += coef
    return {k:v for k,v in terms.items() if v != 0}

def polymul(p, q):
    r = defaultdict(F)
    for k1,v1 in p.items():
        for k2,v2 in q.items():
            r[tuple(x+y for x,y in zip(k1,k2))] += v1*v2
    return {k:v for k,v in r.items() if v != 0}

def homogeneous_in_squares(l):
    # Q_l as a homogeneous polynomial of degree l/2 in X=nx^2, Y, Z (on the sphere).
    d = l//2
    out = defaultdict(F)
    e1 = {(1,0,0):F(1),(0,1,0):F(1),(0,0,1):F(1)}
    for (a,b,c),v in q_terms(l).items():
        assert a%2==0 and b%2==0 and c%2==0
        mono = {(a//2,b//2,c//2): v}
        k = d - (a+b+c)//2
        for _ in range(k):
            mono = polymul(mono, e1)
        for kk,vv in mono.items():
            out[kk] += vv
    return {k:v for k,v in out.items() if v != 0}

def to_elementary(poly):
    # Symmetric homogeneous poly in X,Y,Z -> dict (p,i,j) for e1^p e2^i e3^j.
    poly = dict(poly)
    res = defaultdict(F)
    def e_power(p,i,j):
        e1 = {(1,0,0):F(1),(0,1,0):F(1),(0,0,1):F(1)}
        e2 = {(1,1,0):F(1),(0,1,1):F(1),(1,0,1):F(1)}
        e3 = {(1,1,1):F(1)}
        r = {(0,0,0):F(1)}
        for _ in range(p): r = polymul(r,e1)
        for _ in range(i): r = polymul(r,e2)
        for _ in range(j): r = polymul(r,e3)
        return r
    while poly:
        lead = max(poly)  # lexicographic leading monomial (a>=b>=c for symmetric)
        a,b,c = lead
        assert a>=b>=c, lead
        coef = poly[lead]
        p,i,j = a-b, b-c, c
        res[(p,i,j)] += coef
        sub = e_power(p,i,j)
        for k,v in sub.items():
            poly[k] = poly.get(k,F(0)) - coef*v
            if poly[k] == 0: del poly[k]
    return dict(res)

table = {}
for l in range(4,17,2):
    el = to_elementary(homogeneous_in_squares(l))
    sig = defaultdict(F)
    for (p,i,j),v in el.items():
        sig[(i,j)] += v
    sig = {k:v for k,v in sig.items() if v != 0}
    table[l] = sig
    print(l, len(sig), sorted(sig.items()))

# check numerically against q_terms
random.seed(1)
worst = 0
for _ in range(2000):
    v = [random.gauss(0,1) for _ in range(3)]
    r = math.sqrt(sum(x*x for x in v)); n = [x/r for x in v]
    X,Y,Z = [x*x for x in n]
    s2 = X*Y+Y*Z+Z*X; s3 = X*Y*Z
    for l in range(4,17,2):
        a = sum(float(c)*n[0]**p[0]*n[1]**p[1]*n[2]**p[2] for p,c in q_terms(l).items())
        b = sum(float(c)*s2**i*s3**j for (i,j),c in table[l].items())
        worst = max(worst, abs(a-b))
print('worst abs diff', worst)
import json
json.dump(
    {str(l):[[i,j,str(c)] for (i,j),c in sorted(t.items())] for l,t in table.items()},
    open('table.json','w'),
)
