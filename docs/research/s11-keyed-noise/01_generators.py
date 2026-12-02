"""C-G: known answers, avalanche, structured keys, controls. Prints the table the note quotes."""
from __future__ import annotations

import math
import random
import sys
from array import array
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import GOLDEN, M64, keyed, mix  # noqa: E402

M32 = 0xFFFFFFFF


# ----- Philox4x32-10 and Threefry2x64-20 (Salmon et al. 2011, §4.2-4.3; Random123 v1.14 round functions)
def philox4x32_10(ctr: tuple[int, int, int, int], key: tuple[int, int]) -> tuple[int, int, int, int]:
    c0, c1, c2, c3 = ctr
    k0, k1 = key
    for r in range(10):
        p0 = 0xD2511F53 * c0
        p1 = 0xCD9E8D57 * c2
        c0, c1, c2, c3 = ((p1 >> 32) ^ c1 ^ k0) & M32, p1 & M32, ((p0 >> 32) ^ c3 ^ k1) & M32, p0 & M32
        k0 = (k0 + 0x9E3779B9) & M32
        k1 = (k1 + 0xBB67AE85) & M32
    return c0, c1, c2, c3


_ROT = (16, 42, 12, 31, 16, 32, 24, 21)


def threefry2x64_20(ctr: tuple[int, int], key: tuple[int, int]) -> tuple[int, int]:
    ks = (key[0], key[1], 0x1BD11BDAA9FC1A22 ^ key[0] ^ key[1])
    x0 = (ctr[0] + ks[0]) & M64
    x1 = (ctr[1] + ks[1]) & M64
    for r in range(20):
        x0 = (x0 + x1) & M64
        rot = _ROT[r % 8]
        x1 = ((x1 << rot) | (x1 >> (64 - rot))) & M64
        x1 ^= x0
        if (r + 1) % 4 == 0:
            s = (r + 1) // 4
            x0 = (x0 + ks[s % 3]) & M64
            x1 = (x1 + ks[(s + 1) % 3] + s) & M64
    return x0, x1


KAT_PHILOX = [
    ((0, 0, 0, 0), (0, 0), (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
    ((M32, M32, M32, M32), (M32, M32), (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD)),
    ((0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344), (0xA4093822, 0x299F31D0), (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1)),
]
KAT_THREEFRY = [
    ((0, 0), (0, 0), (0xC2B6E3A8C2C69865, 0x6F81ED42F350084D)),
    ((M64, M64), (M64, M64), (0xE02CB7C4D95D277A, 0xD06633D0893B8B68)),
    ((0x243F6A8885A308D3, 0x13198A2E03707344), (0xA4093822299F31D0, 0x082EFA98EC4E6C89), (0x263C7D30BB0F0AF1, 0x56BE8361D3311526)),
]


def kat() -> bool:
    ok = True
    for c, k, e in KAT_PHILOX:
        ok &= philox4x32_10(c, k) == e
    for c, k, e in KAT_THREEFRY:
        ok &= threefry2x64_20(c, k) == e
    return ok


# ----- Adapters: (seed, stream, tower, shot) -> 64-bit word, one per candidate and control.
def g_keyed(s, st, t, k):
    return keyed(s, st, t, k)


def g_philox(s, st, t, k):  # key = seed; counter = (shot lo, shot hi, tower, stream): tower, stream 32-bit
    a = philox4x32_10((k & M32, k >> 32, t & M32, st & M32), (s & M32, s >> 32))
    return (a[1] << 32) | a[0]


def g_threefry(s, st, t, k):  # key = (seed, stream); counter = (tower, shot)
    return threefry2x64_20((t, k), (s, st))[0]


def g_one_round(s, st, t, k):  # control: one mix of the xor of the fields (no field separation)
    return mix((s ^ st ^ t ^ k) & M64)


def g_linear(s, st, t, k):  # control: a linear combiner, then one mix of the sum
    return mix((s + st * 0x9E3779B97F4A7C15 + t * 0xC2B2AE3D27D4EB4F + k * 0x165667B19E3779F9) & M64)


def g_linear_nomix(s, st, t, k):  # control: no mixing at all
    return (s + st * 0x9E3779B97F4A7C15 + t * 0xC2B2AE3D27D4EB4F + k * 0x165667B19E3779F9) & M64


GENS = {
    "keyed (4 x SplitMix mix)": (g_keyed, (64, 64, 64, 64)),
    "Philox4x32-10": (g_philox, (64, 32, 32, 64)),
    "Threefry2x64-20": (g_threefry, (64, 64, 64, 64)),
    "control: xor-fields, 1 mix": (g_one_round, (64, 64, 64, 64)),
    "control: linear + 1 mix": (g_linear, (64, 64, 64, 64)),
    "control: linear, no mix": (g_linear_nomix, (64, 64, 64, 64)),
}


# ----- G2 avalanche
_BYTE_BITS = [[(b >> i) & 1 for i in range(8)] for b in range(256)]


def avalanche(gen, widths, trials: int, seed: int = 2026):
    rng = random.Random(seed)
    worst = 0.0
    cells = bad = 0
    sd = math.sqrt(0.25 / trials)
    for field, wbits in enumerate(widths):
        for bit in range(wbits):
            tab = [[0] * 256 for _ in range(8)]
            for _ in range(trials):
                key = [rng.getrandbits(w) for w in widths]
                a = gen(*key)
                key[field] ^= 1 << bit
                d = a ^ gen(*key)
                for pos, byte in enumerate(d.to_bytes(8, "little")):
                    tab[pos][byte] += 1
            for pos in range(8):
                for i in range(8):
                    c = sum(tab[pos][b] for b in range(256) if _BYTE_BITS[b][i])
                    z = abs(c / trials - 0.5) / sd
                    cells += 1
                    worst = max(worst, z)
                    bad += z > 5.0
    return cells, bad, worst


# ----- G3 structured lattices
def lattices(gen, n: int):
    r = int(math.isqrt(n))
    yield "shot 0..N-1", [gen(1, 1, 0, i) for i in range(n)]
    yield "tower x shot", [gen(2, 1, i // r, i % r) for i in range(n)]
    yield "stream x shot", [gen(3, i // r, 7, i % r) for i in range(n)]
    yield "seed x shot", [gen(i // r, 1, 7, i % r) for i in range(n)]
    yield "diagonal (s+i, shot-i)", [gen(i, 1, 7, (1 << 40) - i) for i in range(n)]


def stats(words: list[int], seed_label: str = ""):
    n = len(words)
    u = [(w >> 11) / 9007199254740992.0 for w in words]
    mean = sum(u) / n
    var = sum((x - mean) ** 2 for x in u) / n
    lag1 = sum((u[i] - 0.5) * (u[i + 1] - 0.5) for i in range(n - 1)) / (n - 1) / (1 / 12)
    raw = array("Q", words).tobytes()
    worst_bit = 0.0
    for pos in range(8):
        col = raw[pos::8]
        for i in range(8):
            table = bytes((b >> i) & 1 for b in range(256))
            c = sum(col.translate(table))
            worst_bit = max(worst_bit, abs(c / n - 0.5) / math.sqrt(0.25 / n))
    cnt = Counter(raw)
    exp = len(raw) / 256
    chi = sum((cnt.get(b, 0) - exp) ** 2 / exp for b in range(256))
    # chi-square 255 dof: normal approximation z = (chi - 255) / sqrt(510)
    return lag1 * math.sqrt(n), worst_bit, (chi - 255) / math.sqrt(510), mean, var * 12


def exchange_corr(gen, n: int) -> float:
    """Correlation between gen(a, 1, 0, b) and gen(b, 1, 0, a) over a lattice (key-field exchange)."""
    r = int(math.isqrt(n))
    x = [(gen(a, 1, 0, b) >> 11) / 9007199254740992.0 for a in range(r) for b in range(r)]
    y = [(gen(b, 1, 0, a) >> 11) / 9007199254740992.0 for a in range(r) for b in range(r)]
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy) * math.sqrt(len(x))


# ----- Stream splitting: adjacent-seed xorshift64 and SplitMix64 streams
def xorshift64(state: int) -> int:
    state ^= (state << 13) & M64
    state ^= state >> 7
    state ^= (state << 17) & M64
    return state


def adjacent_streams_corr(n: int, streams: int = 64) -> float:
    """Max |z| of the correlation between stream 0 and stream s (seeds 1, 2, ..., s+1), xorshift64."""
    cols = []
    for s in range(streams):
        st = s + 1
        col = []
        for _ in range(n):
            st = xorshift64(st)
            col.append((st >> 11) / 9007199254740992.0)
        cols.append(col)
    worst = 0.0
    for s in range(1, streams):
        # discard a short burn-in? no: that is the point, adjacent seeds are used as they come
        worst = max(worst, abs(corr(cols[0][:64], cols[s][:64])) * math.sqrt(64))
    return worst


def corr(a, b):
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    sab = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    return sab / math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))


def splitmix_seq(seed: int, n: int):
    x, out = seed & M64, []
    for _ in range(n):
        x = (x + GOLDEN) & M64
        out.append(mix(x))
    return out


def jump_ahead_identity() -> bool:
    """SplitMix64 is itself counter-based: stream(seed)[k] = mix(seed + (k+1) GOLDEN)."""
    seq = splitmix_seq(12345, 1000)
    return all(seq[k] == mix((12345 + (k + 1) * GOLDEN) & M64) for k in range(1000))


# ----- PCG-style LCG with arbitrary advance (Brown 1994): cost of a jump in steps
A64, C64 = 6364136223846793005, 1442695040888963407


def lcg_advance(state: int, delta: int) -> tuple[int, int]:
    acc_mul, acc_add, cur_mul, cur_add, steps = 1, 0, A64, C64, 0
    while delta:
        if delta & 1:
            acc_mul = (acc_mul * cur_mul) & M64
            acc_add = (acc_add * cur_mul + cur_add) & M64
        cur_add = ((cur_mul + 1) * cur_add) & M64
        cur_mul = (cur_mul * cur_mul) & M64
        delta >>= 1
        steps += 1
    return (acc_mul * state + acc_add) & M64, steps


def main() -> None:
    print("G1 known-answer vectors (Random123 tests/kat_vectors, 3 each):", "PASS" if kat() else "FAIL")
    print("SplitMix64 jump-ahead identity (stream = counter through mix):", jump_ahead_identity())
    s, steps = lcg_advance(1, 10**9)
    ref = 1
    for _ in range(1000):
        ref = (A64 * ref + C64) & M64
    print("LCG advance(1000) == 1000 steps:", lcg_advance(1, 1000)[0] == ref, "| steps for delta=1e9:", steps, "(multiplies ~ 2 per step)")
    print()
    print("G2 avalanche: cells (positions x 64 bits), cells beyond 5 SE, worst |z|; 4096 trials/position")
    for name, (gen, widths) in GENS.items():
        c, b, w = avalanche(gen, widths, 4096)
        print(f"  {name:28s} cells {c:6d}  beyond-5SE {b:5d}  worst {w:6.2f}  {'PASS' if b == 0 else 'FAIL'}")
    print()
    print("G3 structured lattices: lag-1 z, worst bit-frequency z, byte chi-square z, key-exchange corr z")
    for name, (gen, widths) in GENS.items():
        n = 2**20 if name.startswith(("keyed", "control")) else 2**16
        print(f"  {name} (N = {n})")
        for lab, w in lattices(gen, n):
            lag, bit, chi, mean, var = stats(w)
            fail = abs(lag) > 4 or bit > 4.5 or abs(chi) > 4.0
            print(f"    {lab:26s} lag1 {lag:+6.2f}  bit {bit:5.2f}  chi {chi:+6.2f}  mean {mean:.4f} var*12 {var:.4f}  {'FAIL' if fail else 'pass'}")
        ex = exchange_corr(gen, 2**16 if n > 2**16 else n)
        print(f"    {'key-field exchange (a,b)<->(b,a)':26s} corr z {ex:+6.2f}  {'FAIL' if abs(ex) > 4 else 'pass'}")
    print()
    print()
    # A7: a collision witness for the linear combiner, and a scan of `keyed`
    C2 = 0xC2B2AE3D27D4EB4F
    a = g_linear(12345, 1, 6, 99)
    b = g_linear((12345 - C2) & M64, 1, 7, 99)
    print(f"A7 control 'linear + 1 mix': key (seed, tower) and (seed - C2, tower + 1) give the same word: {a == b}")
    seen: dict[int, tuple[int, int, int]] = {}
    dup = 0
    for i in range(2**20):
        w = keyed(77, 3 + (i >> 14), (i >> 7) & 127, i & 127)
        if w in seen:
            dup += 1
        seen[w] = (i, 0, 0)
    print(f"A7 keyed: 2^20 keys with distinct (stream, tower, shot): repeated words {dup} (birthday expectation {2**40 / 2 / 2**64:.1e})")
    # A8: GF(2) linearity of adjacent-seed xorshift64 streams
    def stream(seed, n=64):
        st, out = seed, []
        for _ in range(n):
            st = xorshift64(st)
            out.append(st)
        return out
    s1, s2, s3 = stream(1), stream(2), stream(3)
    print(f"A8 xorshift64 seeds 1, 2, 3: out3 == out1 ^ out2 at {sum(c == a ^ b for a, b, c in zip(s1, s2, s3))} of 64 positions")
    z = adjacent_streams_corr(64)
    print(f"stream splitting by adjacent seeds, xorshift64, first 64 numbers of 64 streams: worst |corr z| vs stream 0 = {z:.2f}")
    xs = [xorshift64(s) for s in (1, 2, 3, 4)]
    print("  first outputs of seeds 1..4:", [hex(v) for v in xs], "(small seeds: low-entropy states, the Matsumoto et al. 2007 defect)")


if __name__ == "__main__":
    main()
