# TASK-S6-24: vehicles done properly: wheels and steering rig

Built on a cloud session (Linux, CPU only). Branch `task/TASK-S6-24`. Code: `crates/cav-sim/src/vehicle/rig.rs`, tests
`vehicle/rig/tests.rs` (W1, W2, twins, joints, classes) and `crates/cav-sim/tests/wheels.rs` (W3). Research: `docs/research/vehicles.md` §4.1, §4.3, §7.

## What is there

- `Alignment` (straights, arcs, clothoids end to end: curvature, heading by arc length, exact; a displacement by Gauss-Legendre),
  `Rig::from_spec` (wheels of a `VehicleSpec`: front axle steered, twin tyres share a hub, a semi-trailer's wheels left to its own rig),
  `Rig::at(lane, s)` -> `WheelState { centre, steer, spin, rate_per_speed, slip_per_speed }`, `ackermann`, `bicycle_steer`.
- **Fixed wheel:** spin = `(s - y psi) / r_eff`, closed form (the offset curve's length), no integration.
  **Front wheel:** steer `atan2(L kappa, 1 - kappa y)`, spin = `integral sqrt((1 - kappa y)^2 + L^2 kappa^2) ds / r_eff` by 8-point Gauss-Legendre on 2 m
  stretches aligned to each piece (so two nearby arc lengths share their whole stretches: a difference of spins is not blurred).
- **Ackermann pair** is the front wheels at `y = +/- t/2`; `cot d_out - cot d_in = t/L` exactly.
- **Twin tyres** share the hub's spin; each scrubs by `kappa (y - y_hub)` of the speed (stated in `slip_per_speed`).
- **Spin is drawn, never read:** `pose_for_read` = steer only, `pose_for_draw` = steer and spin.
- Independent of S6-23 (the part library): it needs only the wheel parts a spec lists. Not wired to a scene yet (the walker rig S6-02 and the library are its consumers).

## Results (criteria written in the test files' headers before measuring)

| Test | Criterion | Measured |
|---|---|---|
| W1 `wheels_roll_without_slip` (hatchback, rigid lorry; 10^4 times over straights, clothoids, arcs left and right) | centre speed (a sixth-order difference of the wheel's position from the geometry, not the rig's formulas) = `omega r_eff` 1e-12 relative; contact point velocity 0 to 1e-12 of the centre speed; spin derivative = rate 1e-12 | speed 4.7e-13, contact 4.7e-13, spin 2.3e-13 (hatchback); 4.8e-13, 4.8e-13, 2.1e-13 (lorry). Controls: rate x1.1 > 5 %, centre-line arc length for every wheel > 1e-3, no steer > 1e-3 |
| W2 `ackermann_holds` (8 classes, R 8 m to 2 km, both senses) | `cot d_out - cot d_in = t/L` 1e-12 relative; every front axle line meets the rear axle line at the turning centre 1e-12 R | passes; control: parallel steering misses by > 90 % of `t/L` |
| twins | spin shared to the bit; scrub `kappa (y - y_hub)` | exact to 1e-15; control: free-running twins spin apart |
| joints | steer and spin continuous across every clothoid joint; a corner (arc glued to a straight) jumps | passes; control jumps by > 0.1 rad |
| W3 `spin_does_not_change_the_read` | analytic wheel and 10 cm voxel wheel: the read at the read pose is the same bits at 29 spins | **bit for bit** (both). Control: the draw pose changes the engine's bits: **2.6e-16 rad** for the exact cylinder, **3.0e-6 rad** for the voxel wheel |

### W3 and the brief's 1e-8: **not met as written, and why**

The brief asked that a voxel wheel *with spin in the read* stay within 1e-8 rad at 3 m for cells up to 10 cm (from the note's point-cell
model, which the note's section 8 already says is not the cube kernel). The engine's read of the spun voxel wheel, peak to peak over 24
angles, 27 sub-samples a cell, D = 3 m, 21 kg, radius 0.31 m, width 0.2 m:

| cell | 40 cm | 20 cm | 10 cm | 5 cm | 2.5 cm |
|---|---|---|---|---|---|
| axle along the line of sight | 3.2e-6 | 5.1e-7 | **1.3e-7** | 2.3e-8 | 4.5e-9 |
| axle across | 7.6e-5 | 1.2e-5 | **3.0e-6** | 5.3e-7 | 1.0e-7 |

The note's 4.3e-9 (10 cm) is 30x to 700x smaller. So the bound **cannot be met** by a spun voxel wheel at 10 cm and I did not move it:
the decision follows from it. The rig leaves spin out of the read pose, so the voxel wheel's read is **identical to the bit** at every spin and
the lattice artefact never enters; the test records the table above, asserts that 10 cm exceeds 1e-8 (the reason for the policy) and that the
artefact falls with the cell (it is the lattice). The note's remark "spin the wheel in the render and the rig for show; keep it in the read only if a
bit-identical result is wanted" is what the code now does. The exact cylinder is not bit-identical when turned (2.6e-16): the same policy covers it.
The harness can see a real asymmetry: a 60 g rim mass moved half a turn changes the read at 3 m by 1.7e-4 to 2.5e-4 rad (a stopped wheel; the note's
flight-averaged rolling figures are smaller), bar 1e-5 set after measuring.

## Calls worth a second look

- The spin-derivative criterion in W1 (my addition, not the brief's) first measured 1.6e-12 against a 1e-12 bar. The cause was quadrature noise
  (chunk boundaries moved with `s`), fixed in the code by aligning chunks to each piece, not by moving the bar (now 2.3e-13).
- W1 uses the tread speed (centre speed + scrub) for a twin tyre: a twin's centre speed is *not* `omega r`; that is the physics, and the scrub is asserted separately.
- The Alignment type duplicates what S6-25's lane paths will need; S6-25 may take it or replace it (its job is only curvature and heading by arc length).
- `r_eff` is the spec's wheel radius (the spec's `wheels()` states it as the rolling radius). The note's loaded/unloaded difference (0.316 against 0.31) is not modelled.
- Steer is not limited (a class lock, IDEAS.md); a wheel on the turning centre is refused.

## Tiers run here

`cargo test -p cav-sim --lib vehicle` 24 of 24; `--test wheels` 3 of 3; `xtask recipes` test ok; `slow_the_undo_history_is_bounded_by_bytes` ok (no spec field added: nothing in `SceneSpec` changed, so the memory is the same);
clippy `-D warnings` and `cargo fmt` clean for `cav-sim`. No speed claim is made, so no profiler spans were added.

## For the coordinator

Nothing to run on the owner PC: no GPU code, no picture, no validation case. `cargo xtask quick` on the PC is the usual gate.
