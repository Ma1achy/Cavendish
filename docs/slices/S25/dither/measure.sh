#!/bin/sh
# TASK-S25-27: each seams' fade centre measured by the flicker detector and SE1 (docs/slices/S25.md
# 7.21). The candidates are not in the code: apply candidates.patch first (`git apply`, on the
# commit it was made from, a61bf93 plus this task's level count), then run from the repository's
# root. The detector named here is the measurement as it was then (`--ignored`).
set -u
out=docs/slices/S25/dither/measure.log
: > "$out"
for c in ${CENTRES:-camera snapped eased:4 eased:8 eased:16 ramped:0.25 ramped:0.5 ramped:1}; do
  echo "== $c" >> "$out"
  CAV_SEAM_CENTRE=$c cargo test -j 4 -p cav --test gpu_flicker -- --ignored --exact gpu_the_seams_dither_does_not_crawl --nocapture 2>&1 \
    | grep -E "flicker|test result|panicked|crawls" >> "$out"
  CAV_SEAM_CENTRE=$c cargo test -j 4 -p cav-render --test gpu_world -- --exact gpu_ring_seams_are_hidden --nocapture 2>&1 \
    | grep -E "SE1|test result|panicked" >> "$out"
done
