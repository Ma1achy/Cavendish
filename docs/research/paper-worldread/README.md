# paper-worldread: data and scripts

For `docs/research/paper-worldread.md` (the note) and `docs/papers/polyhedral-gravity/sections/worldread.tex`.

| file | what |
|---|---|
| `CRITERIA.md` | pass criteria W1 to W7, committed before any measurement, with dated amendments |
| `export_meshes.py` | downloads and repairs the ten shapes (the shapes study's `shapes_lib`), writes `<out>/<name>/triangles.npy`; the meshes are never committed |
| `scenes.py`, `cav_runs.py` | the nine RON scenes and `cav run` on each (`data/cav-run.json`), for W7 |
| `analyse.py` | reads `data/*.jsonl`, writes `data/tables.md`; with `--paper <sections dir>` also the section's `figures/worldread-*.pdf` and `tables/worldread-*.tex` |
| `summarise.py` | an early trial summariser, superseded by `analyse.py` |
| `data/paper-<body>.jsonl` | the five bodies: accuracy (every variant, tower, placement) and the first cost run |
| `data/cost-<body>.jsonl` | the cost rerun on the five bodies (carries the octupole tag) |
| `data/shapes-<name>.jsonl` | the ten shapes: accuracy and cost; `variant: nopieces` marks a lattice whose pieces the engine declined |
| `data/paper-root-<name>.jsonl` | the root read on 15 bodies, 17 clearances, orders 0, 2, 3, with bound |
| `data/harness-scenes.jsonl`, `data/cav-run.json` | W7 |
| `REPORT.md` | the short report |

The harness is `oracle/tests/worldread.rs` (CPU only). Environment: `CAV_WORLDREAD_BODIES`, `_MESHES`, `_OUT`,
`_MODES` (`accuracy,cost`), `_THREADS` (one for a body whose pieces are large: memory), `_SCENES`.
Run, from the repository root, e.g.:

    CAV_WORLDREAD_MESHES=<dir> CAV_WORLDREAD_BODIES=bunny CAV_WORLDREAD_OUT=shapes \
      cargo test --manifest-path oracle/Cargo.toml --test worldread the_layered_read_for_the_paper -- --ignored --nocapture
    python3 -I docs/research/paper-worldread/analyse.py --paper docs/papers/polyhedral-gravity/sections

Run time on four cores: the five bodies' accuracy about 5 h, the cost rerun 1 h, the shapes 3 h, the root read 1 h.
