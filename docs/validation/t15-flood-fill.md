# Validation Record: `T15` CPU Flood-Fill RGB Volume (`TASK-S21-14`)

Recorded baseline for `EL-Q2` (`T15`, `docs/research/emissive-light.md` §0.5, §3.2, §8; `docs/research/emissive-light/emissive_audit.out.txt`), checked by `cav_sim::world::light::flood_tests::t15_audit_octahedral_reach_rms_log_leak_and_error_stats_within_5_percent`:

| Quantity | Condition / Scene | Recorded Baseline | Tolerance |
|---|---|---|---|
| `octahedral_reach_ratio` | Audit B unobstructed single emitter (`max_level = 20, drop_per_step = 1`) | `1.828276` (`emissive_audit.out.txt` `1.828`) | `±5 %` |
| Best-scaled RMS log error vs `1/r²` | Audit B `r ∈ [1, 12]`, `max_level = 20, drop_per_step = 1` | `0.369` | `±5 %` |
| `octahedral_reach_ratio` (`standard` check) | `FloodFillVolume::standard` (`max_level = 15, drop_per_step = 1`) | `2.020726` (`14 / (4√3)`) | `< 1e-6` |
| `lit_below_e_min_share` | `32³` 1-cell-hole partition room vs `LightScene` (`E_MIN = 2⁻¹⁰ · π`, `flood_lit = 3805`, `mutually_lit = 3001`) | `0.211301` | `±5 %` |
| `mean_log2_error` | Mean `|log₂(E_flood / E_ref)|` over `3001` mutually lit cells | `1.981047` | `±5 %` |
| 1-cell-hole wall leak | `max_level = 20` emitter at `(20,20,20)`, wall `x = 22` with hole `(22,20,20)` | level `14` at `(26,20,20)`, level `8` at `(26,26,20)` | Exact |
| `max()` combining overlap error | Distinct coloured emitters `[20, 14, 0]` and `[14, 20, 0]` overlapping (`(0.20, 0.50]` error vs linear sum) | fails linear addition check | — |
| Incremental two-queue bit-identity (`EL-Q1`) | 120 random edits (add/remove/recolour emitters, add/remove occluders) | `0` differing cells vs fresh rebuild (`add_only_control` leaves ghost light) | Bit-exact |
