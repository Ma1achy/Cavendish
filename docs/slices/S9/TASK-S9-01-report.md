# TASK-S9-01: Balanced octree grid with level transfers

Branch: `task/TASK-S9-01` (off `origin/main` `4918d1bf`).
Specification: `docs/research/fluids.md` (§§1, 5, 12), `reference/design/voxel.md` (§9.2), and `plan/tasks.yaml` (`TASK-S9-01`).
Crate placement:
- 2:1 graded Morton octree grid, O(1) deterministic spatial neighbour table, conservative restriction & minmod-limited linear prolongation, staggered T-junction face topology & divergence telescoping, uniform `MacGrid` bridge, `f32`/packed GPU export hooks, and paired failing controls: `cav-core::fluid::octree` (`crates/cav-core/src/fluid/octree.rs`, re-exported from `crates/cav-core/src/fluid/mod.rs`).
- Unit tests and `cav_validate::case!` validation cases: `crates/cav-core/src/fluid/octree.rs` (`#[cfg(test)] mod tests`).

## 1. Pre-Registration

`git log -- docs/slices/S9/TASK-S9-01-report.md` records this section committed **alone** prior to any Rust implementation of `TASK-S9-01`. Mathematical definitions, quantitative acceptance criteria, tolerances, and paired failing controls below are fixed ahead of execution and MUST NOT be altered after this commit.

### Exact Mathematical Definitions

Let the cubic fluid domain $\Omega = \mathbf{x}_0 + [0, L)^3$ have origin $\mathbf{x}_0 \in \mathbb{R}^3$, side length $L > 0$, maximum refinement depth $L_{\max} \in [1, 10]$, and finest cell pitch $h_{\min} = L / 2^{L_{\max}}$. Using Cavendish's Morton convention (`cav_core::voxel::morton`, 30-bit `u32` keys, `level = 0` finest, `level = L_max` root):

1. **Octree Leaf Partition & Exact Volume Conservation:**
   Each leaf $i$ is an aligned cube with Morton key $k_i = \text{encode}([x_i, y_i, z_i])$ (whose low $3\ell_i$ bits are zero), level $\ell_i \in [0, L_{\max}]$, side length $h_i = 2^{\ell_i} h_{\min}$, centre $\mathbf{c}_i = \mathbf{x}_0 + \left([x_i, y_i, z_i] + \tfrac{1}{2} 2^{\ell_i}\right) h_{\min}$, and volume $V_i = h_i^3$. Leaves form a disjoint partition of $\Omega$:
   $$\sum_{i=0}^{N-1} V_i = L^3, \qquad \left|\frac{\sum_i V_i - L^3}{L^3}\right| < 10^{-13}.$$

2. **2:1 Graded Balance Invariant:**
   Under adjacency rule $R \in \{\text{Face} (6), \text{FaceAndEdge} (18), \text{Corner} (26)\}$, every pair of distinct leaves $(a, b)$ sharing a topological entity in $R$ satisfies:
   $$|\ell_a - \ell_b| \le 1.$$
   Arbitrary refinement requests cascade via a single finest-to-coarsest level sweep in $O(N_{\text{leaves}})$ work, backed by a deterministic O(1) open-addressed `(block_key, level) -> leaf_index` lookup table.

3. **Conservative Restriction (Fine $\to$ Coarse) & Prolongation (Coarse $\to$ Fine):**
   - **Restriction:** Merging 8 sibling children $c_0 \dots c_7$ (volumes $V_m$, optional fluid fractions $w_m = \text{vol\_frac}_m$, cell values $\phi_m$) into parent $P$ preserves the total volume-weighted integral:
     $$\phi_P = \frac{\sum_{m=0}^7 w_m V_m \phi_m}{\sum_{m=0}^7 w_m V_m}, \qquad M_P = \sum_{m=0}^7 M_m.$$
   - **Prolongation:** Refining parent $P$ (centre $\mathbf{x}_P$, size $h_P = 2 h_c$, value $\phi_P$) into 8 children $c_m$ at $\mathbf{x}_m = \mathbf{x}_P + \frac{h_P}{4}(\pm 1, \pm 1, \pm 1)$ assigns:
     $$\phi_m = \phi_P + \mathbf{g}_P \cdot (\mathbf{x}_m - \mathbf{x}_P),$$
     where $\mathbf{g}_P \in \mathbb{R}^3$ is reconstructed from the 2:1 balanced neighbourhood via exact linear fit and minmod / interior 26-neighbour monotonicity limiting. Because $\sum_{m=0}^7 (\mathbf{x}_m - \mathbf{x}_P) = \mathbf{0}$, cell-average conservation $\frac{1}{8}\sum_{m=0}^7 \phi_m = \phi_P$ holds identically.

4. **Staggered Face-Flux Matching & Divergence Telescoping Across T-Junctions:**
   Across every coarse–fine T-junction interface (coarse cell at level $\ell + 1$, face area $A_{\text{coarse}} = h_{\ell+1}^2$; 4 fine sub-faces $k \in \{0, 1, 2, 3\}$ at level $\ell$, area $A_{\text{fine}} = h_\ell^2 = A_{\text{coarse}} / 4$) with fine normal fluxes $F_{\text{fine}, k} = u_k$ (or scalar flux):
   $$\sum_{k=0}^3 F_{\text{fine}, k} \, A_{\text{fine}} = F_{\text{coarse}} \, A_{\text{coarse}}, \qquad F_{\text{coarse}} = \frac{1}{4}\sum_{k=0}^3 F_{\text{fine}, k}.$$
   With outward face fluxes summing on every leaf $i$ to $V_i (\nabla_h \cdot \mathbf{u})_i = \sum_{f \in \partial i} F_f A_f s_f$, every internal equal-level and T-junction interface cancels pairwise, so over any subset $S \subseteq \Omega$ of leaves:
   $$\sum_{i \in S} V_i (\nabla_h \cdot \mathbf{u})_i = \sum_{f \in \partial S} F_f A_f s_f.$$

### Pre-Registered Acceptance Criteria & Paired Failing Controls

| # | Property | Pass criterion | Paired failing control (must fail the same check) |
|---|---|---|---|
| OC1 | 2:1 graded octree balance, exact volume partition & O(1) neighbour lookup | Arbitrary localized, multi-point, and diagonal refinement requests cascade cleanly under `BalanceRule::Face`, `BalanceRule::FaceAndEdge`, and `BalanceRule::Corner` so every neighbour pair under the active rule satisfies `|l_a - l_b| <= 1`; domain volume partition satisfies `|sum V_i - L^3| / L^3 < 1e-13`; O(1) `OctreeIndexTable` lookup matches exhaustive spatial/Morton scan across all leaves and 26 directions with `0` mismatches; adaptive coarsening refuses any sibling merge that would violate `|l_a - l_b| <= 1`. | **`SkipBalanceControl`**: omits the 2:1 cascade pass on localized refinement requests, leaving `max |l_a - l_b| >= 2` and failing the balance invariant. |
| OC2 | Conservative restriction (fine $\to$ coarse) & regrid scalar/mass conservation | Across multi-level restriction and arbitrary refine/coarsen regrid sequences on smooth, discontinuous, and thermal/density-anomaly fields (both unweighted and `vol_frac`-weighted), total scalar integral `sum(V_i * phi_i)` and total mass `sum(m_i)` are conserved to relative error `< 1e-13`. | **`NonConservativeFluxControl`** (or unweighted injection coarsening): breaks integral conservation (`> 1e-2` relative error on graded regrids). |
| OC3 | Conservative linear / minmod-limited prolongation (coarse $\to$ fine) | Prolongation satisfies: (a) exact cell-average conservation `|mean(children) - parent| / max(|parent|, 1) < 1e-13`; (b) exact affine field reproduction `phi(x) = a + b*x + c*y + d*z` to `< 1e-13` relative/max error across all cells (interior, graded T-junctions, and domain boundary cells); and (c) strict monotonicity bounds (`min_field <= phi_child <= max_field`, zero new extrema) on axis-aligned, diagonal, and spherical step discontinuities. | (a) **`PiecewiseConstantProlongControl`**: piecewise-constant injection preserves averages and bounds but fails affine-field exactness (`> 1e-2` error). (b) **`UnclampedSlopeControl`**: unclamped central/least-squares slopes reproduce affine fields but create overshoot/undershoot (`> 5%` outside `[min, max]`) on step discontinuities. |
| OC4 | Staggered face-flux matching across T-junctions & divergence telescoping | Across every coarse–fine T-junction face on graded grids, `|sum(F_fine * A_fine) - F_coarse * A_coarse| / scale < 1e-13` for both fine-to-coarse restriction and coarse-to-fine prolongation. Over arbitrary coarse+fine subregions $S$ and sealed domains, discrete divergence telescopes to boundary fluxes `|sum_{i in S} V_i * div_i - boundary_flux| / scale < 1e-13` (and `< 1e-13` residual in sealed boxes with zero wall flux). | **`NonConservativeFluxControl`**: uses naive pointwise/unmatched coarse face flux (`F_coarse = F_fine[0]`), violating `sum(F_fine * A_fine) == F_coarse * A_coarse` and breaking divergence telescoping (`> 1e-2` error). |
| OC5 | Uniform `MacGrid` 1-to-1 equivalence, WASM portability & GPU packed export | A fully refined octree (`all leaves at level == 0`) maps 1-to-1 to/from `FluidDims::new(N, N, N, h_min, origin)` and `FluidGridF64` with `scalar_mass` and cell values matching to `< 1e-14`; `OctreePackedGpu` exports finite `f32` centres/extents and aligned `u32` Morton keys for `S9-02` without `unsafe`; crate compiles cleanly for `wasm32-unknown-unknown`. | Deliberately coarsening one region breaks 1-to-1 leaf count (`leaf_count != N^3`) and uniform parity. |


## 2. What was built and verified

### Implementation summary
- **`cav-core::fluid::octree`** (`crates/cav-core/src/fluid/octree.rs`, re-exported from `crates/cav-core/src/fluid/mod.rs`):
  - **Morton octree domain & leaves (`OctreeDims`, `OctreeLeaf`, `RefinementRegion`, `BalanceRule`, `MAX_OCTREE_LEAVES`):** 30-bit `u32` Morton keys (`cav_core::voxel::morton`, `level = 0` finest up to `level = MAX_OCTREE_LEVEL = 10`, root domain side $L > 0$) with single finest-to-coarsest 2:1 cascade balance supporting `BalanceRule::Face` (6-connected), `BalanceRule::FaceAndEdge` (18-connected), and `BalanceRule::Corner` (26-connected), and strict `MAX_OCTREE_LEAVES` (`= MAX_FLUID_CELLS`) OOM guards across `new_uniform`, `from_regions`, `refine_where`, `cascade_balance`, `refine_with_field`, and `prolong_selected`.
  - **Deterministic O(1) spatial table (`OctreeIndexTable`):** Open-addressed SplitMix64-hashed `(key, level) -> leaf_idx` table with tombstones (auto-compacted in `packed_slots_u32` so GPU linear-probe chains never terminate early) and zero randomized hash state (`wasm32`-portable), backing O(1) `find_leaf_at_finest`, `find_leaf_at_point`, `face_neighbour`, and `check_balanced`.
  - **Conservative level transfers (`refine_with_field`, `prolong_selected`, `coarsen_where`, `CoarsenResult`):**
    - Volume-weighted (and optional finite non-negative `vol_frac`-weighted) bottom-up restriction preserving $\sum V_i \phi_i$ while refusing any sibling merge that would violate `BalanceRule` 2:1 grading.
    - Level-by-level conservative minmod-limited linear prolongation reconstructing exact 3D gradients (`solve_linear_gradient`, 4-subface `second_axial_slope` aggregation, affine-stencil check across 26 neighbours + 2-step boundary extensions / 3-plane axes, and universal 26-neighbour Barth–Jespersen monotonicity clamping across ALL interior and boundary cells on non-affine/discontinuous fields) preserving cell averages, affine fields $a + bx + cy + dz$, and strict monotonicity bounds.
  - **Staggered T-junction face topology (`OctreeFaces`, `OctreeFace`, `TJunctionFace`, `FaceAxis`, `FaceKind`, `CoarseSide`):** Extracts unique active faces (`BoundaryMin`, `BoundaryMax`, `Equal`, `FineSubFace`) and grouped `TJunctionFace` interfaces with conservative `t_junction_coarse_flux`, `prolong_t_junction_flux`, `compute_divergence`, and `subset_boundary_flux`.
  - **Uniform `MacGrid` bridge & `S9-02` packed export (`OctreePackedGpu`):** 1-to-1 `from_uniform_mac_theta` / `to_uniform_cell_field` conversion when fully refined (`level == 0`), plus `export_packed_gpu`, `field_to_f32`, and `field_from_f32` without `unsafe`.
  - **Paired failing controls (`OctreeControl`):** `SkipBalanceControl`, `PiecewiseConstantProlongControl`, `NonConservativeFluxControl`, and `UnclampedSlopeControl`.

### Measured verification results (`cav-core::fluid::octree::tests`, `0.244 s`)
- **OC1 — 2:1 balance, volume partition, O(1) lookup & OOM guards:**
  - `BalanceRule::Face` (`981` leaves, `vol_err = 0.000e0`), `FaceAndEdge` (`1044` leaves, `vol_err = 0.000e0`), `Corner` (`1044` leaves, `vol_err = 0.000e0`) — `0` O(1)-vs-brute-force lookup mismatches across all cell centres and 26-direction probes; `coarsen_where` preserves 2:1 balance and refuses unbalancing `level 1 -> 2` merges next to `level 0`; `OctreeIndexTable::packed_slots_u32` tombstone compaction verified via linear-probe parity; hostile `max_level = 10` full-domain `target_level = 0` (`from_regions`, `new_uniform`, `refine_where`, and `prolong_selected`) cleanly rejected with `Err(FluidError::InvalidDims(_))`; `SkipBalanceControl` fails `check_balanced()`.
- **OC2 — Conservative restriction & regrid conservation:**
  - Multi-level `refine_with_field` `refined_err = 1.523e-16`, `coarsen_where` `coarsened_err = 1.523e-16`, `vol_frac`-weighted `vf_err = 4.751e-16` (all `< 1e-13`); negative/NaN `vol_frac` rejected with `Err(FluidError::InvalidParams(_))`; `NonConservativeFluxControl` fails with `bad_ctrl_err = 2.793e-1` (`> 1e-2`).
- **OC3 — Conservative linear / minmod-limited prolongation:**
  - Affine reproduction across graded T-junctions & boundaries `affine_err = 3.745e-16`, integral preservation `avg_err = 1.626e-16` (both `< 1e-13`), plus per-parent `|mean(8 children) - parent| < 1e-13`; zero overshoot/undershoot on axis-aligned, diagonal, and spherical step discontinuities across uniform coarse, `[0, 8)^3` graded boundary + T-junction, `max_level = 1` root, and `2x2x2` restricted-step grids; `PiecewiseConstantProlongControl` fails affine exactness (`pwc_err = 3.092e-1 > 1e-2`); `UnclampedSlopeControl` overshoots `[-2, 5]` step to `[-2.875, 5.875]` (`> 5%`).
- **OC4 — Staggered T-junction flux matching & divergence telescoping:**
  - Across `65` T-junctions: `sum(F_fine * A_fine) == F_coarse * A_coarse` (`< 1e-13`), sealed-box `sum(V_i * div_i) = -3.042e-14`, open coarse+fine subregion telescoping `sub_err = 0.000e0`; `NonConservativeFluxControl` fails (`bad_tj_err = 1.500e-1`, `bad_sub_err = 7.428e-2`, both `> 1e-2`).
- **OC5 — Uniform `MacGrid` equivalence & packed device export:**
  - `8^3` (`512` leaves) `from_uniform_mac_theta` / `to_uniform_cell_field` round-trip: `scalar_mass_err = 0.000e0`, `max_diff = 0.000e0`; aligned Morton keys (`k == block(k, level)`), finite `f32` `OctreePackedGpu` bounds, and 100% GPU `lookup_table_u32` linear-probe parity; coarsening one region breaks 1-to-1 uniform conversion.
- **`validation_octree_balance_transfers_and_flux_conservation` (`cav_validate::case!` `fluid.octree_balance_transfers_and_flux_conservation`):**
  - `vol_err = 0.000e0`, `mass_err = 3.172e-16`, `affine_err = 7.772e-16`, `div_err = 4.071e-15` (all `< 1e-13`), with `SkipBalanceControl` and `NonConservativeFluxControl` failing.

### Verification ledger (via `cargo-s25.ps1`)
- **Formatting:** `cargo fmt --all -- --check` — passed (exit `0`).
- **Workspace clippy:** `cargo clippy --workspace --all-targets -- -D warnings` — passed (exit `0`, zero warnings across all 17 crates).
- **WebAssembly target:** `cargo check --target wasm32-unknown-unknown -p cav-app --no-default-features` — passed (exit `0`).
- **`xtask` quick suite (`cargo test -p xtask -- --skip slow_`):** `71 passed; 0 failed; 2 filtered out` in `15.25 s`.
- **`cav-core` quick suite (`cargo nextest run -p cav-core --lib -E 'not test(slow_) and not test(gpu_)'`):** `526 passed; 0 failed` (`39` skipped) in `72.87 s` (`+6` quick tests; `fluid::octree::tests` `6/6` passed in `0.244 s`).
- **Test floors & task status:** `xtask/floors.txt` updated off `4918d1bf` to `quick 2458` (`+6`), `gpu 257`, `slow 97`, `oracle 72`; `plan/tasks.yaml` marks `TASK-S9-01` `status: done`.
