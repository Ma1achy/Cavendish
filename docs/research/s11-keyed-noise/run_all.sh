#!/bin/sh
# Regenerates every number in docs/research/s11-keyed-noise.md (about 15 minutes on 4 cores).
# Python 3.13, standard library only. The Rust program is optional for the bench (rustc -O).
set -e
cd "$(dirname "$0")"
mkdir -p results
python3 -I 01_generators.py > results/01_generators.txt
python3 -I 02_gaussian.py > results/02_gaussian.txt
python3 -I 03_bridge.py > results/03_bridge.txt
python3 -I 04_spectra.py > results/04_spectra.txt
python3 -I 05_competitors.py > results/05_competitors.txt
python3 -I 06_sigma.py > results/06_sigma.txt
python3 -I 07_cross_check.py > results/07_cross_check.txt
python3 -I 09_fixture.py > results/09_fixture.txt
rustc -O lab.rs -o /tmp/s11_lab && /tmp/s11_lab bench > results/08_bench.txt
( nproc; uname -m; grep -m1 "model name" /proc/cpuinfo ) > results/08_bench_host.txt
