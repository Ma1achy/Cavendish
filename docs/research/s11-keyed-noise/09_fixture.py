"""Digests a Rust implementation must reproduce (TASK-S11-08's fixture). SHA-256 over little-endian bytes."""
from __future__ import annotations

import hashlib
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import OUTerm, WienerTerm, gauss_from_word, keyed, to_bits  # noqa: E402


def digest(words: list[int]) -> str:
    return hashlib.sha256(b"".join(struct.pack("<Q", w) for w in words)).hexdigest()


def main() -> None:
    n = 100_000
    words = [keyed(2026, 16, k % 5, k) for k in range(n)]
    print(f"keyed(2026, 16, k % 5, k), k < {n}: sha256 {digest(words)}; first {words[0]:#018x} {words[1]:#018x}")
    zs = [to_bits(gauss_from_word(w)) for w in words]
    print(f"gauss_from_word of those: sha256 {digest(zs)}; first bits {zs[0]:#018x} ({gauss_from_word(words[0])!r})")
    t = OUTerm(1.0, 3.0, 2026, 1, 7)
    cache: dict = {}
    vals = [to_bits(t.value(1.0e5 + 1.46 * k + 0.1 * ((keyed(9, 1, 0, k) >> 11) / 9007199254740992.0 - 0.5), cache)) for k in range(20_000)]
    print(f"OUTerm(sigma2 1, tau 3, seed 2026, term 1, who 7) at 1e5 + 1.46 k + jitter, k < 20000: sha256 {digest(vals)}; R = {t.R}, J = {t.J}")
    t = OUTerm(2.5, 1e5, 2026, 2, 7)
    vals = [to_bits(t.value(9.15e8 + 1.46 * k)) for k in range(2_000)]
    print(f"OUTerm(2.5, 1e5, 2026, 2, 7) at 9.15e8 + 1.46 k, k < 2000: sha256 {digest(vals)}; R = {t.R}, J = {t.J}")
    w = WienerTerm(1e-3, 2026, 3, 7)
    vals = [to_bits(w.value(9.15e8 + 1.46 * k)) for k in range(2_000)]
    print(f"WienerTerm(q 1e-3, seed 2026, term 3, who 7, D0 2^40, h 2^-10) at 9.15e8 + 1.46 k, k < 2000: sha256 {digest(vals)}")


if __name__ == "__main__":
    main()
