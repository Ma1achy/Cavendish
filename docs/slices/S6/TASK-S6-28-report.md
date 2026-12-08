# TASK-S6-28: vehicles done properly: the vehicle-effects ledger test (E1)

Built on a cloud session (Linux, CPU only, no GPU). Branch `task/TASK-S6-28`. Code: `crates/cav-sim/src/vehicle/effects.rs` (the engine's read of a layout) and
`effects/tests.rs` (E1 and its controls). Research: `docs/research/vehicles.md` §5 and §7 (row E1). Pass criteria are at the top of `effects/tests.rs`, and they are E1's own
from the note, written before the test was first run.

## What is there

- **E1 `vehicle_effects_hold`** (`cav-sim`, quick tier, about 2 s in a debug build). It reads four families of the note's §5 table again with the real forward model
  (`cav_core::forward::Reader`, AION-10, the tower 9.5 m above the road, the vehicle's centre of mass at lateral distance D) on the **spec table's layouts** (`classes::spec`), each part sampled as the
  note samples it (a box by the two-point Gauss rule, 8 points; a wheel by three equal-area rings of twelve angles and two points across, 72 points):
  1. **layout against a point mass** (row 1; 10 classes and the bus with 60 passengers; worse of broadside and end-on);
  2. **centre shifted** (row 3; the hatchback and the laden rigid lorry, 5 and 20 cm, worst axis);
  3. **roll** (row 6; the note's six held tilts and the bus's, by the note's angle and pivot height, worse of both signs; the pitch row is among them);
  4. **passenger** (row 8; one more 75 kg person on the rear seat, and an adult of 68 against 75 kg).
- 24 rows × 9 ranges = 216 cells (209 of them at 1 µrad or more in the note); every cell is held to its **class** (MATTERS from 250 µrad, AUDIT from 1 µrad, LOOK below) and every cell the note has at 1 µrad or more to its **band**
  (10 % at D = 1 to 10 m, 25 % at 20 to 100 m). The note's table is **parsed from `docs/research/vehicles/engine_sizes.out.txt`** (`include_str!`), so no number is transcribed.
- **Which layout it reads (the question S6-23 and S6-26 left to this task):** the **checker's** (`classes::spec`), not the library's: the note's numbers were read on the Rust port of
  `classes.py`, and the library's cars are 6 to 25 % light in inertia. **Which SUV roll:** the note's 3° (7.5 °/g at 0.4 g), not the attitude table's 5 °/g (2° at 0.4 g); the roll rows use the note's angles and
  pivot heights, so they test the engine's read of the effect, not the suspension table.

## Results (first run: no cell outside its criterion; no band moved)

The worst departure from the note by row, over the cells the note has at 1 µrad or more (printed by `vehicle_effects_hold -- --nocapture`):

| Row | worst departure | |
|---|---|---|
| shape, SUV / van / bus / bus 60 / rigid / artic / motorbike / bicycle | +0.4 % to −0.2 % | layouts agree with the note's |
| shape, hatchback / saloon / electric hatchback | −5.0 % / −4.6 % / −5.5 % | the three fitted cars read about 5 % lower: **hypothesis, not measured:** the Rust fit has a fourth knob (the sill share) the note's Python fit does not |
| centre shifted 5 and 20 cm, hatchback and rigid lorry | +0.4 % to −0.2 % | a rigid shift of a point: the engine against the engine |
| roll: hatchback, SUV, rigid, artic, bus 60, motorbike | −1.1 % to −0.2 % | |
| pitch 1°, hatchback | −7.0 % | inside 10 %; the effect at D ≤ 3 m sits at 170 to 240 µrad, just under the MATTERS line, and the class holds at every D |
| passenger 75 kg and 7 kg (production seat 3, de Leva's segments) | −18.6 % and −18.5 % at D = 20 m | inside the 25 % band, **and explained** (next) |

**The passenger at D = 20 m.** The note's passenger is a 0.4 × 0.4 × 0.6 m box at (−0.42 L − 0.85, +0.35, 0.8) m; the production rear seat (`LoadingModel` seat 3, de Leva's segments) has its centre of mass at
(−1.81, 0.00, 0.60) m. At D = 20 m the effect is next to the base field's sign change, where it depends strongly on where the person sits. `the_notes_own_passenger_on_this_layout_reads_as_the_note`
puts the note's box on this layout: every cell within the bands, 0.4 % at D = 20 m (so the engine and the layout agree with the note) and the production seat departs by more than 10 % there (so the test can tell the seats apart).
The note recentres each layout on its own centre of mass (its `cloud` helper), which a car with a passenger does not do; `the_passengers_frame_does_not_decide_the_row` shows the two frames read the same effect to 0.1 %.

**The attitude module in the engine.** `the_attitude_modules_roll_reads_as_the_notes`: the hatchback at 0.4 g rolls by `Suspension::of_class`'s 3.75 °/g, 1.5°, turned by `Attitude::tilt_matrix` (about the note's 0.10 m pivot): within the bands
(doubling the roll misses). The module's own **assumed roll axis, 0.12 m, reads 4 to 5 % under the note's 0.10 m at every range** (`the_modules_pivot_height_is_within_the_notes_own_25_percent`; the note's own statement was that the pivot's size is good to about ±25 %).
A sign trap found on the way: one sign of roll reads 15 % under the note at D = 1 m, because the note's rows are the worse of both signs; the test takes both.

## Controls (each fails when its property is broken; all CPU, deterministic doubles, so they fail the same on any machine, with no GPU in this task)

| Property | Control | Result |
|---|---|---|
| shape beyond a point | the whole mass as one point reads zero on every shape row | 100 % miss at every audited cell (ten times the band); the real rows miss none |
| centre shift | a shift read as four times, and as none | every audited cell misses; the 5 cm and 20 cm rows differ by 4 ± 5 % (linear) |
| tilt | no angle; the other axis; the pivot 10 cm off | no angle: every audited cell misses; the other axis: every row misses somewhere; ±10 cm: the hatchback's roll misses at D = 5 m (the note's +18 % and −23 %) |
| passenger | nobody on the seat; twice the mass | every audited cell misses |
| the comparison | 9 % passes and 11 % misses at 5 m; 24 % passes and 26 % misses at 20 m; a class flip inside the band; a note under 1 µrad held to its class alone | each as written |
| sampling | the points carry each layout's mass (1e-12), centre (1e-9 m) and inertia (1e-9) to rounding; one point per part does not (inertia > 1e-3 off) | pass |
| the parser | five rows by hand, one with a label wider than its column | pass |

**Mutants** (tried by hand on the production layouts, not committed): wheels made sprung (`Part::wheel`) turns E1 red; a car's engine moved 0.5 m forward turns it red.
**A blind spot, recorded:** the rigid lorry's 550 kg engine raised 2 m (3 % of 17,952 kg) is **not** caught: a 3 % part moving does not move any row by 10 %. The layouts' exact inertia (V1 and the G tests) is what guards that, not E1.

## What E1 does not cover

- The oscillation rows (rows 6 and 7 as 1.2 Hz motions) and the bounce rows need a moving source; the held rows are the ones an engine read can pin without S29's live motion. The wheel-spin, fuel,
  tanker and trunk rows are 5 to 80 µrad effects whose layouts are not the classes' (a point on a circle, a box moved 5 cm); the path rows (row 9) are a point mass and not a layout. They are named in `plan/IDEAS.md`'s S6 list.
- The octupole and the near field below 1 m (the note's own "not done").

## Calls worth a second look

1. **The three fitted cars read 5 % low on the shape row.** Inside the band, with a hypothesis for the cause. If the owner wants it closed, the Python fit would be re-run with the Rust constants through `engine_sizes.py`.
2. **Production passenger seat against the note's box** (−18.6 % at D = 20 m, above): the production seat is the model's, and the note's was a placeholder.
3. **The attitude table's assumed pivot (0.12 m)** reads 4 to 5 % under the note's at every D; the pitch pivot of the note is 0 m and the table has one axis height for both (0.12 m): not tested here (the table's pitch is not an E1 row).

## What was run, and what was not

- Run here: `cargo fmt --check` (clean); `cargo clippy -p cav-sim --all-targets -- -D warnings` (clean); `cargo nextest run -p cav-sim` without `slow_` and `gpu_`: **629 pass, 3 fail**, the three being the platform-trig failures already on `origin/main`
  and recorded in TASK-S6-02's notes (`the_s1_scene_files_are_their_builders`, `folders_save_and_cost_nothing_unused`, `short_scenes_keep_their_bits`), none touching vehicles; `cargo test -p xtask` (72 pass, including the recipes held to the code, so `a-vehicle.md`'s new names exist);
  `slow_the_undo_history_is_bounded_by_bytes` (passes, 0.9 s; no scene field was added).
- **`cargo xtask quick` could not complete on the cloud box**, as for TASK-S6-26: its workspace clippy stops on `winit` ("the platform you're compiling for is not supported") and its pyright on four numpy-stub errors in
  `python/tests/test_figures.py`; neither is in this change. Its style check and `cargo fmt` pass. The `cav` crate's `prof_tests` do not compile here for the same `winit` reason; this task adds no span, counter or catalogue line.
- Not run, by the brief: the gpu, demo and validate tiers.

## For the coordinator on the owner's PC

No GPU test and no picture belongs to this task. Run `cargo xtask quick` (the 12 new tests are `vehicle::effects::tests::*`, about 7 s together; the floor in `xtask/floors.txt` can rise by 12). E1 is a test and not a validation case, so
`cargo xtask validate --report` is unaffected. If any E1 cell misses on that machine, the platform's `sin` and `cos` (the wheels' ring points and `place`'s heading) are the only things that differ: the miss table prints the row, range, the note's value and the read.
