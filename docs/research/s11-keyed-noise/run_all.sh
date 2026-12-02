#!/bin/sh
# Regenerates every number in docs/research/s11-keyed-noise.md (about 40 minutes on 4 cores; the timings depend on the machine).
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
python3 -I 10_ad_null.py > results/10_ad_null.txt
rustc -O lab.rs -o /tmp/s11_lab
/tmp/s11_lab bench > results/08_bench.txt
/tmp/s11_lab psd > results/10_psd_fullscale.txt            # about 7 minutes on 4 cores
/tmp/s11_lab psd 0.0012 > results/10b_psd_fullscale_hmax.txt
/tmp/s11_lab leaf > results/11_leaf.txt
/tmp/s11_lab verify_sweep > results/12_verify_sweep.txt
/tmp/s11_lab seglen > results/13_seglen.txt
/tmp/s11_lab cost > results/14_cost.txt
( nproc; uname -m; grep -m1 "model name" /proc/cpuinfo ) > results/08_bench_host.txt
