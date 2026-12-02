"""Compare lab.rs (Rust, rustc -O) with the Python reference, bit for bit; print the verdict."""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import OUTerm, exp_portable, from_bits, gauss_from_word, keyed, ln_portable, to_bits  # noqa: E402


def main() -> None:
    here = Path(__file__).parent
    with tempfile.TemporaryDirectory() as d:
        exe = Path(d) / "lab"
        subprocess.run(["rustc", "-O", "-o", str(exe), str(here / "lab.rs")], check=True, capture_output=True)
        out = subprocess.run([str(exe), "check"], check=True, capture_output=True, text=True).stdout.splitlines()
    rows: dict[str, list[list[str]]] = {}
    extra = []
    for line in out:
        p = line.split()
        if len(p) >= 3:
            rows.setdefault(p[0], []).append(p[1:])
        else:
            extra.append(line)
    bad: dict[str, int] = {}

    def check(name: str, expect) -> None:
        got = rows[name]
        bad[name] = sum(1 for i, g in enumerate(got) if expect(i, g) != g[-1])
        print(f"  {name:8s}: {len(got):5d} values, {bad[name]} differ")

    check("keyed", lambda i, g: f"{keyed(i * 7 + 1, i % 5 + 1, i * 3, i * i + 5):016x}")
    check("gauss", lambda i, g: f"{to_bits(gauss_from_word(keyed(11, 16, 0, i))):016x}")
    check("ln", lambda i, g: f"{to_bits(ln_portable(((keyed(12, 1, 0, i) >> 11) + 0.5) / 9007199254740992.0)):016x}")
    check("exp", lambda i, g: f"{to_bits(exp_portable(-40.0 * ((keyed(13, 1, 0, i) >> 11) / 9007199254740992.0))):016x}")
    t1, t2 = OUTerm(1.0, 3.0, 5, 2, 1), OUTerm(2.5, 1e5, 5, 3, 1)
    jit = lambda k: ((keyed(99, 1, 0, k) >> 11) / 9007199254740992.0 - 0.5) * 0.2  # noqa: E731
    check("ou3", lambda i, g: f"{to_bits(t1.value(from_bits(int(g[1], 16)))):016x}")
    check("ou1e5", lambda i, g: f"{to_bits(t2.value(from_bits(int(g[1], 16)))):016x}")
    # also check that the *times* the Rust program used equal the Python ones
    tbad = sum(1 for k, g in enumerate(rows["ou3"]) if from_bits(int(g[1], 16)) != 12.0 + 1.46 * k + jit(k))
    print(f"  ou times: {tbad} differ from Python's 12 + 1.46 k + jitter")
    print("  Rust:", extra)
    print("VERDICT:", "bit-identical" if sum(bad.values()) == 0 and tbad == 0 else "DIFFERENCES")


if __name__ == "__main__":
    main()
