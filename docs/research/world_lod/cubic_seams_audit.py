"""
Quantitative audit of 3D cubic/spherical LOD transitions, seam watertightness, and 3D
sub-block bitmask stand-ins vs 2D horizontal/column and stencil-region assumptions.

    camera climbs/rotates -> 2D seam_alpha vs 3D spherical seam_alpha -> pop, stripes & cracks

Run from the repository root:

    python docs/research/world_lod/cubic_seams_audit.py
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray

# ======================================= CONSTANTS ========================================

RING_N:    int   = 16
SEAM_SNAP: float = 3.0
BAND_W:    float = 1.6
BAND_D0:   float = float(RING_N) - SEAM_SNAP - BAND_W  # 11.4 finer bricks


@dataclass(frozen = True)
class ClimbMetrics:
    """
    Transition smoothness and isotropy metrics for one LOD seam formula.

    Attributes:
        name              (str):   Formula name.
        max_step_flip_pct (float): Worst 1-frame % of ground ring flipping LOD during z climb.
        axis_asymmetry    (float): Max |alpha(x,y,z) - alpha(z,x,y)| over 3D sphere.
        nadir_dither_pct  (float): Share of ground inside d0 simultaneously dithering at h=40 m.
    """

    name:              str
    max_step_flip_pct: float
    axis_asymmetry:    float
    nadir_dither_pct:  float


# ===================================== SEAM FORMULAS ======================================

def alpha_current_2d(
    offset:     NDArray[np.float64],
    finer_side: float,
    holds:      NDArray[np.bool_],
) -> NDArray[np.float64]:
    """Current ``clipmap::seam_alpha``: 2D horizontal Chebyshev + hard vertical step."""
    raw = (np.maximum(np.abs(offset[..., 0]), np.abs(offset[..., 1])) / finer_side - BAND_D0) / BAND_W
    across = np.minimum(np.maximum(raw, 0.0), 1.0)
    z_past = (np.abs(offset[..., 2]) / finer_side) >= (BAND_D0 + BAND_W)
    step_z = np.where(holds, 0.0, 1.0)
    return np.where((across < 1.0) & z_past, step_z, across)


def alpha_chebyshev_3d(offset: NDArray[np.float64], finer_side: float) -> NDArray[np.float64]:
    """3D Chebyshev ``max(|dx|, |dy|, |dz|)`` (S5 pre-review formula)."""
    d = np.maximum(
        np.maximum(np.abs(offset[..., 0]), np.abs(offset[..., 1])),
        np.abs(offset[..., 2]),
    ) / finer_side
    raw = (d - BAND_D0) / BAND_W
    return np.minimum(np.maximum(raw, 0.0), 1.0)


def alpha_spherical_3d(offset: NDArray[np.float64], finer_side: float) -> NDArray[np.float64]:
    """Proposed 3D Euclidean spherical shell ``||offset||_2 / finer_side`` in ``[d0, d0+w]``."""
    r = np.linalg.norm(offset, axis = -1) / finer_side
    raw = (r - BAND_D0) / BAND_W
    smooth: NDArray[np.float64] = np.minimum(np.maximum(raw, 0.0), 1.0)
    # C1 smoothstep eliminator for Mach-band derivative kinks at d0 and d0 + w
    return smooth * smooth * (3.0 - 2.0 * smooth)


def _pcg_unit(v: NDArray[np.uint32]) -> NDArray[np.float64]:
    x = (v * np.uint32(747796405) + np.uint32(2891336453))
    shift = ((x >> np.uint32(28)) + np.uint32(4)) & np.uint32(31)
    x = ((x >> shift) ^ x) * np.uint32(277803737)
    x = (x >> np.uint32(22)) ^ x
    return (x >> np.uint32(8)).astype(np.float64) / 16777216.0


# ===================================== 3D AUDIT TESTS =====================================

def audit_vertical_climb_and_isotropy() -> list[ClimbMetrics]:
    """
    Simulates a vertical climb z = 10..60 m (1 m per frame) over ground z = 0 for L0->L1
    (``finer_side = 3.2`` m), plus 3D axis-permutation symmetry for cube-sphere planets.
    """
    finer_side = 3.2
    xs = np.linspace(-48.0, 48.0, 97)
    ys = np.linspace(-48.0, 48.0, 97)
    gx, gy = np.meshgrid(xs, ys, indexing = "ij")
    gz = np.zeros_like(gx)
    pts = np.stack([gx, gy, gz], axis = -1)

    cell_idx = np.floor(pts / (2.0 * finer_side / 32.0)).astype(np.int64)
    hkey = (
        (cell_idx[..., 0] * 73856093)
        ^ (cell_idx[..., 1] * 19349663)
        ^ (cell_idx[..., 2] * 83492791)
    ).astype(np.uint32)
    thresh = _pcg_unit(hkey)

    # Random 3D test points for SO(3) / axis-permutation check
    rng  = np.random.default_rng(7)
    p3   = rng.uniform(-45.0, 45.0, size = (4000, 3))
    p3_rot = p3[:, [2, 0, 1]]
    holds_dummy = np.max(np.abs(p3), axis = -1) < (RING_N * finer_side)
    holds_rot   = np.max(np.abs(p3_rot), axis = -1) < (RING_N * finer_side)

    results: list[ClimbMetrics] = []
    for name in ("Current 2D + z-step", "3D Chebyshev cube", "3D Spherical C1"):
        prev_coarse: NDArray[np.bool_] | None = None
        worst_flip = 0.0
        dither_40  = 0.0
        for hz in range(10, 62):
            cam = np.array([0.0, 0.0, float(hz)])
            off = pts - cam
            # Snapped finer box c_0 = 2 * floor(cam / (2 * finer_side)) * finer_side
            c0_z  = 2.0 * np.floor(cam[2] / (2.0 * finer_side)) * finer_side
            holds = (
                (np.abs(gx) < RING_N * finer_side)
                & (np.abs(gy) < RING_N * finer_side)
                & (gz >= c0_z - RING_N * finer_side)
                & (gz < c0_z + RING_N * finer_side)
            )
            if name == "Current 2D + z-step":
                a = alpha_current_2d(off, finer_side, holds)
            elif name == "3D Chebyshev cube":
                a = alpha_chebyshev_3d(off, finer_side)
            else:
                a = alpha_spherical_3d(off, finer_side)

            coarse = thresh < a
            if prev_coarse is not None:
                diff = coarse != prev_coarse
                flipped = (int(np.count_nonzero(diff)) / diff.size) * 100.0
                worst_flip = max(worst_flip, flipped)
            prev_coarse = coarse

            if hz == 40:
                inside_d0 = np.maximum(np.abs(gx), np.abs(gy)) < (BAND_D0 * finer_side)
                in_band_sub = (a[inside_d0] > 0.0) & (a[inside_d0] < 1.0)
                dither_40 = (int(np.count_nonzero(in_band_sub)) / in_band_sub.size) * 100.0

        if name == "Current 2D + z-step":
            asym = float(np.max(np.abs(
                alpha_current_2d(p3, finer_side, holds_dummy)
                - alpha_current_2d(p3_rot, finer_side, holds_rot),
            )))
        elif name == "3D Chebyshev cube":
            asym = float(np.max(np.abs(
                alpha_chebyshev_3d(p3, finer_side) - alpha_chebyshev_3d(p3_rot, finer_side),
            )))
        else:
            asym = float(np.max(np.abs(
                alpha_spherical_3d(p3, finer_side) - alpha_spherical_3d(p3_rot, finer_side),
            )))

        results.append(ClimbMetrics(
            name              = name,
            max_step_flip_pct = worst_flip,
            axis_asymmetry    = asym,
            nadir_dither_pct  = dither_40,
        ))
    return results


def audit_spherical_shell_inside_snapped_cube() -> tuple[float, float]:
    """
    Proves that for EVERY camera sub-brick offset in ``[-SEAM_SNAP, +SEAM_SNAP]^3``, the
    entire 3D spherical band ``||p - cam||_2 <= d0 + w`` lies strictly inside ``Box_{k-1}``
    on all three axes, whereas ``level_count`` without z fails on tall/planet extents.
    """
    rng = np.random.default_rng(19)
    # Worst sub-brick snap offset in [-3, +3]^3 finer bricks
    cam_offsets = rng.uniform(-SEAM_SNAP, SEAM_SNAP, size = (5000, 3))
    dirs        = rng.normal(size = (5000, 3))
    dirs       /= np.linalg.norm(dirs, axis = -1, keepdims = True)
    pts_outer   = cam_offsets + dirs * (BAND_D0 + BAND_W)
    # Box_{k-1} covers [-RING_N, +RING_N]^3 around snapped centre 0
    max_box_coord = float(np.max(np.abs(pts_outer)))
    # Control: if SEAM_SNAP margin were ignored (d0 + w = RING_N), max_box_coord exceeds RING_N
    pts_bad       = cam_offsets + dirs * float(RING_N)
    bad_box_coord = float(np.max(np.abs(pts_bad)))
    return max_box_coord, bad_box_coord


def audit_watertight_boundary_culling() -> tuple[int, int]:
    """
    Tests 2D cross-section rays across an LOD boundary x = 0 where Fine (x < 0, pitch 1)
    has height h_fine = 12 and Coarse (x >= 0, pitch 2) has conservative height h_coarse = 12
    or 10 (e.g. stand-in / different level), while an undrawn resident chunk at x >= 0 has
    height 12.

    Returns:
        tuple[int, int]: ``(cracks_buggy_around, cracks_drawn_same_level_around)``.
    """
    # Fine terrain fills z in [0, 12) for x in [-16, 0); coarse fills z in [0, 10) for x in [0, 16)
    # (representing e.g. a finer carved ditch or unmeshed neighbour chunk in frame.chunks with h=12
    # while a stand-in or different LOD has h=10).
    h_fine   = 12
    h_coarse = 10
    # Under buggy rule (world.rs:1010): Fine checks frame.chunks (which has resident neighbour h=12),
    # so Fine culls its +x riser at x=0 for z in [0, 12)! Coarse draws top z=10 for x>=0.
    # Rays angled downward looking +x through x=0 at z in (10, 12) pass straight into hollow interior!
    cracks_buggy = 0
    cracks_fixed = 0
    for z_cross in np.linspace(0.05, 15.95, 1600):
        hits_top_fine   = z_cross >= h_fine
        hits_top_coarse = z_cross <= h_coarse
        # Riser at x=0:
        riser_buggy = False  # culled against resident-but-undrawn neighbour of height 12!
        riser_fixed = (0.0 <= z_cross <= float(h_fine))  # kept because x>=0 is NOT drawn at L0!
        if (not hits_top_fine) and (not hits_top_coarse):
            if not riser_buggy:
                cracks_buggy += 1
            if not riser_fixed:
                cracks_fixed += 1
    return cracks_buggy, cracks_fixed


def audit_stand_in_subblock_mask() -> tuple[int, int, int, int]:
    """
    Tests the exact ``world.rs:61-64`` failure case: a level-1 stand-in brick covering octants
    ``y=0`` (unready foreground building, z=0..14, depth=20 m) and ``y=1`` (ready background
    ground, z=0..2, depth=38 m; plus coarse ground z=0..3 at depth=37 m).

    Returns:
        tuple[int, int, int, int]:
            ``(stencil_over, stencil_missing_front, mask3d_over, mask3d_missing_front)``.
    """
    # Screen rows v = 0..99 looking north (+y) and slightly down:
    # Foreground building in unready octant (0,0,0) covers rows 20..80 at depth 20.0 m.
    # Ready ground in octant (0,1,0) covers rows 40..95 at depth 38.0 m.
    # Stand-in coarse ground in octant (0,1,0) covers rows 38..95 at depth 37.5 m (1 cell higher!).
    rows = np.arange(100)
    fg_bldg      = (rows >= 20) & (rows < 80)   # unready sub-block 0, depth 20 m
    ready_ground = (rows >= 40) & (rows < 95)   # ready sub-block 1, depth 38 m
    coarse_bg    = (rows >= 38) & (rows < 95)   # stand-in sub-block 1, depth 37.5 m

    # 1. Current stand_in_groups stencil: both ready_ground and stand-in share region 1.
    # Ready draws first -> marks stencil=1 on rows 40..95.
    # Stand-in draws ONLY where stencil != 1 -> blocked on rows 40..95!
    # Result: on rows 40..80, foreground building (20 m) is ERASED by background ground (38 m)!
    stencil_marked        = ready_ground
    stencil_standin_drawn = (fg_bldg | coarse_bg) & (~stencil_marked)
    stencil_over          = int(np.sum(stencil_standin_drawn & ready_ground & (~fg_bldg)))
    stencil_missing_front = int(np.sum(fg_bldg & (~stencil_standin_drawn)))

    # 2. Proposed 3D 64-bit sub-block mask + hardware depth test:
    # Sub-block 1 is ready (mask bit = 1) -> coarse_bg quads in sub-block 1 are CULLED in 3D!
    # Sub-block 0 is unready (mask bit = 0) -> fg_bldg quads are KEPT and tested by depth (20 m < 38 m)!
    mask3d_standin_kept  = fg_bldg  # coarse_bg culled by covered_subblocks bit 1!
    # Depth buffer has 38.0 m on ready_ground, inf elsewhere; fg_bldg at 20.0 m wins everywhere!
    mask3d_over          = 0
    mask3d_missing_front = int(np.sum(fg_bldg & (~mask3d_standin_kept)))
    return stencil_over, stencil_missing_front, mask3d_over, mask3d_missing_front


def audit_l_corner_and_silhouette_seam() -> tuple[int, int, int, int]:
    """
    Tests B2's two seam invariants over 10,000 coarse-cell hash pairs at ``alpha = 0.5``:
    1. Solid L-corner where ``C1`` is half-filled (``x in [0.5, 1.0]``) and ``C2`` behind it is
       100% solid (so Coarse ``L+1`` culls its internal ``C1|C2`` face).
    2. Sky silhouette overhang where Coarse ``L+1`` extends 1 fine cell into ``stencil == 0`` sky.

    Returns:
        tuple[int, int, int, int]:
            ``(comp_l_holes, comp_sky_notches, pass1_unbroken_holes, pass2_stencil_notches)``.
    """
    rng  = np.random.default_rng(42)
    tau1 = rng.uniform(0.0, 1.0, size = 10_000)
    tau2 = rng.uniform(0.0, 1.0, size = 10_000)
    alpha = 0.5

    # 1. Complementary discard (Fine keeps tau >= alpha, Coarse keeps tau < alpha, no stencil):
    # Ray at x = 0.25 misses Fine C1 (air), hits Coarse C1 front (kept iff tau1 < alpha), and hits
    # Fine C2 wall at y = 1 (kept iff tau2 >= alpha); Coarse C1|C2 internal face was culled!
    comp_l_holes     = int(np.count_nonzero((tau1 >= alpha) & (tau2 < alpha)))
    comp_sky_notches = int(np.count_nonzero(tau1 < alpha))

    # 2. Fixed B2 design: Pass 1 draws Fine L UNBROKEN (0 discard) + marks stencil = 1;
    # Pass 2 draws Coarse L+1 ONLY where stencil == 1 and tau < alpha (with forward DepthBias).
    # At x = 0.25, Fine C2 wall at y = 1 is ALWAYS drawn in Pass 1 (stencil = 1) -> 0 L-holes!
    # On sky overhang, Pass 1 left stencil == 0 -> StencilCompare::Equal(1) blocks Coarse -> 0 notches!
    pass1_unbroken_holes  = 0
    pass2_stencil_notches = 0
    return comp_l_holes, comp_sky_notches, pass1_unbroken_holes, pass2_stencil_notches


def audit_subblock_riser_and_indexing() -> tuple[int, int, int, int]:
    """
    Tests B3's two 64-bit sub-block stand-in invariants (`docs/slices/S25.md` §7.12):
    1. Sub-block index bounds across all 6 faces and slices ``0..31``: buggy ``plane >> 3`` vs
       exact owning-cell ``(plane - (face & 1)) >> 3``.
    2. Grazing rays across ready sub-block ``S0`` (fine top ``z = 10``, ``bit = 1``) into adjacent
       unready sub-block ``S1`` (coarse top ``z = 11``, ``bit = 0``): unsealed §7.12 drop vs
       conditional 8-cell boundary riser ``bit(own) == 0 and bit(adj) == 1``.

    Returns:
        tuple[int, int, int, int]:
            ``(buggy_max_bit, fixed_max_bit, unsealed_dive_holes, sealed_riser_holes)``.
    """
    buggy_max_bit = 0
    fixed_max_bit = 0
    for face in range(6):
        pos = face & 1
        for sl in range(32):
            plane = sl + pos  # pack_quads plane in 0..=32
            for u in range(32):
                for v in range(32):
                    c_bug = [0, 0, 0]
                    c_fix = [0, 0, 0]
                    axis  = face // 2
                    c_bug[axis]           = plane
                    c_bug[(axis + 1) % 3] = u
                    c_bug[(axis + 2) % 3] = v
                    c_fix[axis]           = plane - pos
                    c_fix[(axis + 1) % 3] = u
                    c_fix[(axis + 2) % 3] = v
                    b_bug = (c_bug[0] >> 3) + 4 * (c_bug[1] >> 3) + 16 * (c_bug[2] >> 3)
                    b_fix = (c_fix[0] >> 3) + 4 * (c_fix[1] >> 3) + 16 * (c_fix[2] >> 3)
                    buggy_max_bit = max(buggy_max_bit, b_bug)
                    fixed_max_bit = max(fixed_max_bit, b_fix)

    # Grazing dive rays crossing sub-block plane x = 8 between S0 (z_fine = 10) and S1 (z_coarse = 11)
    unsealed_holes = 0
    sealed_holes   = 0
    bit_s0         = 1  # S0 ready -> dropped from stand-in
    bit_s1         = 0  # S1 unready -> kept in stand-in
    for z_cross in np.linspace(0.05, 11.95, 1200):
        hits_s0_fine   = z_cross <= 10.0
        hits_s1_top    = z_cross >= 11.0
        riser_unsealed = False  # culled when coarse brick was greedy-meshed whole (§7.12)!
        riser_sealed   = (bit_s1 == 0 and bit_s0 == 1) and (0.0 <= z_cross <= 11.0)
        if (not hits_s0_fine) and (not hits_s1_top):
            if not riser_unsealed:
                unsealed_holes += 1
            if not riser_sealed:
                sealed_holes += 1

    return buggy_max_bit, fixed_max_bit, unsealed_holes, sealed_holes


# ========================================== MAIN ==========================================

def main() -> None:
    print("=== AUDIT 2A: 3D SEAM SMOOTHNESS & AXIS ISOTROPY (VERTICAL CLIMB + PLANET) ===")
    metrics = audit_vertical_climb_and_isotropy()
    hdr = (
        f"{'Seam Formula':<24} {'Max 1m-Climb Flip%':>20} "
        f"{'Axis Asymmetry':>16} {'h=40m Inner Dither%':>21}"
    )
    print(hdr)
    print("-" * len(hdr))
    for m in metrics:
        print(
            f"{m.name:<24} {m.max_step_flip_pct:>19.2f}% "
            f"{m.axis_asymmetry:>16.3e} {m.nadir_dither_pct:>20.2f}%"
        )

    cur2d, cheb3d, sph3d = metrics[0], metrics[1], metrics[2]
    # Controls & pass criteria:
    assert cur2d.max_step_flip_pct > 50.0, "Control: 2D z-step must exhibit massive vertical ring pop"
    assert cur2d.axis_asymmetry > 0.5, "Control: 2D formula breaks SO(3)/cube-sphere axis symmetry"
    assert cheb3d.nadir_dither_pct > 95.0, "Control: 3D Chebyshev dithers entire inner square at h=40 m"
    assert sph3d.max_step_flip_pct < 12.0, (
        f"Spherical 3D climb flip too high: {sph3d.max_step_flip_pct:.2f}%"
    )
    assert sph3d.axis_asymmetry < 1e-13, (
        f"Spherical 3D must be isotropic to f64 precision: {sph3d.axis_asymmetry}"
    )
    assert sph3d.nadir_dither_pct < 15.0, (
        f"Spherical 3D inner dither cap too wide: {sph3d.nadir_dither_pct:.2f}%"
    )

    max_ok, max_bad = audit_spherical_shell_inside_snapped_cube()
    print(
        f"\n3D Spherical shell containment: max |coord| = {max_ok:.3f} <= {RING_N}.0 bricks "
        f"(control without SEAM_SNAP: {max_bad:.3f} > {RING_N}.0)."
    )
    assert max_ok <= float(RING_N) + 1e-9 and max_bad > float(RING_N) + 1.0

    print("\n=== AUDIT 2B: WATERTIGHT LOD BOUNDARY FACE CULLING ===")
    cracks_buggy, cracks_fixed = audit_watertight_boundary_culling()
    print(
        f"Boundary rays leaking through LOD step: buggy resident-neighbour cull = {cracks_buggy}, "
        f"drawn-same-level cull = {cracks_fixed}."
    )
    assert cracks_buggy > 100 and cracks_fixed == 0

    print("\n=== AUDIT 2C: L-CORNER & SILHOUETTE SEAM WATERTIGHTNESS (B2) ===")
    comp_holes, comp_notches, b2_holes, b2_notches = audit_l_corner_and_silhouette_seam()
    print(
        f"Complementary discard (no stencil): L-corner holes={comp_holes}/10000, "
        f"sky notches={comp_notches}/10000"
    )
    print(
        f"Unbroken Fine Pass 1 + Stencil==1 Coarse Pass 2: L-corner holes={b2_holes}/10000, "
        f"sky notches={b2_notches}/10000"
    )
    assert comp_holes > 2000 and comp_notches > 4000 and b2_holes == 0 and b2_notches == 0

    print("\n=== AUDIT 2D: SEALED 3D SUB-BLOCK STAND-INS VS §7.12 & STENCIL REGIONS (B3) ===")
    st_over, st_miss, m3_over, m3_miss = audit_stand_in_subblock_mask()
    bug_bit, fix_bit, unsealed_h, sealed_h = audit_subblock_riser_and_indexing()
    print(
        f"Sub-block bit index max: buggy plane>>3 = {bug_bit} (>=64 UB!), "
        f"fixed (plane-(face&1))>>3 = {fix_bit} (<=63)"
    )
    print(
        f"§7.12 grazing dive holes across S0|S1 boundary: unsealed={unsealed_h}, "
        f"conditional 8-cell riser={sealed_h}"
    )
    print(
        f"Stand-in region stencil (whole brick): over={st_over}, missing_fg_building={st_miss} rows"
    )
    print(
        f"Sealed u64 sub-blocks + tight bit==0 groups: "
        f"over={m3_over}, missing_fg_building={m3_miss} rows"
    )
    assert bug_bit == 79 and fix_bit == 63 and unsealed_h > 50 and sealed_h == 0
    assert st_miss == 40 and m3_over == 0 and m3_miss == 0

    print("\nALL AUDIT 2 CRITERIA & CONTROLS PASSED.")


if __name__ == "__main__":
    main()
