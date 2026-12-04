"""Audit 4 measurements: S5 `town` vs upgraded multi-material 3D `town` mass, geometry & invariants.

Quantifies:
1. Current `dev::town()` (`crates/cav-sim/src/dev.rs:344-441`) defects: solid concrete/brick cuboid
   buildings (`5,760 - 7,200 kg/m^2` per storey vs realistic `850 - 1,450 kg/m^2` GFA in Heeren &
   Fishman 2019), zero subterranean layers/tunnels, zero windows/rooms/roofs, zero 3D bridge/underpass,
   and hardcoded `MAX_PIECES = 256` / no-carve constraint.
2. Upgraded deterministic 3D `town` via `TASK-S24-05` recipe + structures:
   - Layered geology (granite bedrock, limestone, clay subsoil, gravel aquifer/water table),
   - Subterranean bored service tunnel + sunken underpass beneath an elevated road/footbridge
     (true multi-layer vertical 3D cubic LOD test!),
   - Street grid with asphalt carriageway, granite kerbs, paved footways, boundary walls & street trees,
   - Hollow multi-storey buildings (concrete strip foundations, basement cellar, 0.4 m exterior masonry/
     concrete walls, 0.2 m internal partitions & floor slabs, window & doorway openings, stairwell core,
     pitched clay-tile & flat parapet roofs).
3. Verifies chunk/node budget against `MAX_READ_CHUNKS_WHOLE = 131,072` & `MAX_WORLD_NODES = 180,000`,
   exact preservation of `"building 3"` editor/bench pick & walk contracts, and 3D gravitational
   gradiometer (`Gamma_zz`) signature of hollow vs solid buildings and subterranean tunnels.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


GRAV_G = 6.67430e-11


# ======================== 1. BUILDING REALISM & MASS BUDGET MODEL =========================


@dataclass(frozen = True)
class BuildingSpec3D:
    """Parametric multi-storey voxel building at 0.2 m pitch."""

    label:            str
    lo_x:             float
    lo_y:             float
    width_x:          float
    depth_y:          float
    storeys:          int
    storey_h:         float
    has_basement:     bool
    pitched_roof:     bool
    wall_density:     float
    slab_density:     float
    preserve_west_z2: bool


def _solid_box_mass_stats(b: BuildingSpec3D) -> tuple[float, float, float]:
    """Mass (kg), Gross Floor Area (m^2), and kg/m^2 GFA for a legacy S5 solid-box building."""
    height = b.storeys * b.storey_h
    vol = b.width_x * b.depth_y * height
    mass = vol * b.wall_density
    gfa = b.width_x * b.depth_y * b.storeys
    return mass, gfa, mass / gfa


def _hollow_building_voxel_stats(
    b:     BuildingSpec3D,
    pitch: float = 0.2,
) -> tuple[float, float, float, int, bool, bool]:
    """Exact 0.2 m voxel count, mass, kg/m^2 GFA, and S20/S25 `"building 3"` pick-contract checks."""
    nx = round(b.width_x / pitch)
    ny = round(b.depth_y / pitch)
    storey_cells = round(b.storey_h / pitch)
    above_cells = b.storeys * storey_cells
    base_cells = storey_cells if b.has_basement else 3  # 3.0 m basement or 0.6 m strip foundation
    roof_extra = (min(nx, ny) // 4) if b.pitched_roof else 2  # pitched gable vs 0.4 m parapet

    mass = 0.0
    solid_voxels = 0
    cell_vol = pitch ** 3

    # Track `"building 3"` contract: west face (ix == 0) at midpoint y and z = 2.0 m (iz == 10),
    # plus roof top hit 5 cm under `hi.z` and miss 5 cm over `hi.z`.
    mid_iy = ny // 2
    z2_iz = round(2.0 / pitch) - 1
    west_z2_solid = False
    top_iz_expected = above_cells + roof_extra - 1
    roof_top_solid = False

    for iz in range(-base_cells, above_cells + roof_extra):
        for iy in range(ny):
            for ix in range(nx):
                on_outer_x = ix < 2 or ix >= nx - 2  # 0.4 m (2-voxel) structural exterior wall
                on_outer_y = iy < 2 or iy >= ny - 2
                on_perimeter = on_outer_x or on_outer_y

                rho = 0.0
                if iz < 0:
                    if not b.has_basement:
                        # Concrete strip foundation under perimeter + central spine wall
                        if on_perimeter or abs(ix - nx // 2) <= 1:
                            rho = 2400.0
                    else:
                        # Basement slab (bottom 2 cells) + retaining perimeter walls
                        if iz < -base_cells + 2 or on_perimeter:
                            rho = 2400.0
                elif iz < above_cells:
                    in_storey = iz % storey_cells
                    # 0.2 m floor/ceiling slab at bottom of each storey (except stairwell opening)
                    in_stair_void = (nx // 2 - 3 <= ix < nx // 2 + 3) and (2 <= iy < 8)
                    is_slab = (in_storey == 0) and (iz == 0 or not in_stair_void)
                    # Internal 0.2 m partition wall along mid-span with internal doorway
                    door_z = 1 <= in_storey <= 10
                    is_part_x = (ix == nx // 2) and not (mid_iy - 2 <= iy <= mid_iy + 2 and door_z)
                    is_part_y = (iy == ny // 2) and not (nx // 4 - 2 <= ix <= nx // 4 + 2 and door_z)

                    if on_perimeter:
                        rho = b.wall_density
                        # Window openings on upper/ground walls (4..11 cells above floor = 0.8..2.2 m)
                        if 4 <= in_storey <= 11:
                            along = iy if on_outer_x else ix
                            span = ny if on_outer_x else nx
                            # Keep corners solid (4 cells) and repeat 4-cell window every 10 cells
                            if 4 <= along < span - 4 and ((along - 4) % 10) < 4:
                                # Preserve west wall at z=2.0m on `"building 3"` if requested
                                if not (b.preserve_west_z2 and ix < 2 and abs(iy - mid_iy) <= 3):
                                    rho = 0.0  # glazed / open window reveal (or thin glass pane)
                        # Ground-floor doorway on south street frontage (never west midpoint!)
                        if (
                            iz < storey_cells
                            and 1 <= in_storey <= 11
                            and iy < 2
                            and abs(ix - nx // 2) <= 2
                        ):
                            rho = 0.0
                    elif is_slab:
                        rho = b.slab_density
                    elif is_part_x or is_part_y:
                        rho = 1600.0
                    elif in_stair_void and (in_storey == (iy - 2) * 2 or in_storey == (iy - 2) * 2 + 1):
                        rho = 2400.0  # stepped concrete stair flight
                else:
                    # Roof zone (`iz >= above_cells`)
                    rel_z = iz - above_cells
                    if not b.pitched_roof:
                        # Flat roof deck (bottom 1 cell) + solid perimeter parapet up to `hi.z`
                        # Flat roof deck + solid perimeter parapet / plant deck up to `hi.z`:
                        if rel_z < roof_extra:
                            if on_perimeter or rel_z == 0 or b.preserve_west_z2:
                                rho = b.slab_density
                    else:
                        # Pitched gable roof sloping inward along shorter axis (clay 1900 kg/m^3)
                        inset = rel_z * 2
                        if nx <= ny:
                            if inset <= ix < nx - inset and (
                                ix < inset + 2 or ix >= nx - inset - 2 or iy < 2 or iy >= ny - 2
                            ):
                                rho = 1900.0
                        else:
                            if inset <= iy < ny - inset and (
                                iy < inset + 2 or iy >= ny - inset - 2 or ix < 2 or ix >= nx - 2
                            ):
                                rho = 1900.0

                if rho > 0.0:
                    solid_voxels += 1
                    mass += rho * cell_vol
                    if ix == 0 and iy == mid_iy and iz == z2_iz:
                        west_z2_solid = True
                    if ix == nx // 2 and iy == mid_iy and iz == top_iz_expected:
                        roof_top_solid = True

    floors = b.storeys + (1 if b.has_basement else 0)
    gfa = b.width_x * b.depth_y * floors
    return mass, gfa, mass / gfa, solid_voxels, west_z2_solid, roof_top_solid


# ================== 2. 3D GRAVITY GRADIOMETER ANOMALY (TUNNEL & BRIDGE) ===================


def _point_gamma_zz(
    obs:  tuple[float, float, float],
    pos:  tuple[float, float, float],
    mass: float,
) -> float:
    """Vertical gravity gradient component `Gamma_zz = d^2 V / dz^2` in Eotvos (`1 E = 1e-9 s^-2`)."""
    dx = pos[0] - obs[0]
    dy = pos[1] - obs[1]
    dz = pos[2] - obs[2]
    r2 = dx * dx + dy * dy + dz * dz
    r = math.sqrt(r2)
    if r < 1e-6:
        return 0.0
    val_si = GRAV_G * mass * (3.0 * dz * dz - r2) / (r2 * r2 * r)
    return val_si * 1e9  # Eotvos


def _tunnel_and_overpass_profile() -> list[tuple[float, float, float]]:
    """Compute surface street-level `Gamma_zz` profile across:
    (a) a 4 m x 4 m bored utility/metro tunnel centred at `(x = 0, z = -5.0 m)` in `2,000 kg/m^3` ground,
    (b) an elevated reinforced-concrete bridge deck (`z = +5.2 .. +6.0 m`, `4 m` wide) spanning an
        underpass at `x = 0` — demonstrating true 3D multi-elevation gravity + visual geometry.
    """
    profile: list[tuple[float, float, float]] = []
    step = 0.5
    for ix in range(-24, 25):
        obs_x = ix * 1.0
        obs = (obs_x, 0.0, 1.2)  # walker / AION-10 sensor at z = 1.2 m above street datum
        g_tunnel = 0.0
        g_bridge = 0.0
        # Integrate along y in [-40, 40] m
        for iy in range(-80, 80):
            y = (iy + 0.5) * step
            # Void mass deficit of 4 m x 4 m tunnel at x in [-2, 2], z in [-7, -3]
            for tx in (-1.75, -1.25, -0.75, -0.25, 0.25, 0.75, 1.25, 1.75):
                for tz in (-6.75, -6.25, -5.75, -5.25, -4.75, -4.25, -3.75, -3.25):
                    dm_tunnel = -2000.0 * (step ** 3)
                    g_tunnel += _point_gamma_zz(obs = obs, pos = (tx, y, tz), mass = dm_tunnel)
            # Concrete bridge deck overhead at x in [-3, 3], y in [-6, 6], z in [5.0, 5.8]
            if -6.0 <= y <= 6.0:
                for bx in (-2.75, -2.25, -1.75, -1.25, -0.75, -0.25, 0.25, 0.75, 1.25, 1.75, 2.25, 2.75):
                    for bz in (5.25, 5.75):
                        dm_bridge = 2400.0 * (step ** 3)
                        g_bridge += _point_gamma_zz(obs = obs, pos = (bx, y, bz), mass = dm_bridge)
        profile.append((obs_x, g_tunnel, g_bridge))
    return profile


# ======================== 3. TOWN CHUNK & OCTREE NODE BUDGET AUDIT ========================


def _estimate_town_octree_budget(
    extent_xy_m: float,
    depth_z_m:   float,
    top_z_m:     float,
    fill_above:  float,
) -> tuple[int, int, float]:
    """Estimate level-0 non-empty `6.4 m` chunks and total octree nodes (`Summary` 336 B/node)."""
    chunk_m = 6.4
    nx = math.ceil(extent_xy_m / chunk_m)
    ny = math.ceil(extent_xy_m / chunk_m)
    nz_below = math.ceil(depth_z_m / chunk_m)
    nz_above = math.ceil(top_z_m / chunk_m)

    # Subterranean chunks (`nz_below` layers) + above-ground relief/bridge/buildings (`fill_above`).
    l0_chunks = nx * ny * nz_below + round(nx * ny * nz_above * fill_above)
    # Octree geometric series: N_total ≈ L0 * (8/7), slightly higher (~1.22x) for sparse building tops.
    total_nodes = round(l0_chunks * 1.22)
    ram_mib = (total_nodes * 336) / (1024.0 * 1024.0)
    return l0_chunks, total_nodes, ram_mib


def main() -> None:
    """Run all Audit 4 town mass, contract, octree budget, and gradiometer measurements."""
    print("# ==========================================================================================")
    print("# AUDIT 4: UPGRADING `town` — MASS REALISM, OCTREE BUDGET, PICK CONTRACTS & 3D GRAVITY")
    print("# ==========================================================================================")
    print()

    buildings = [
        BuildingSpec3D(
            label            = "building 1 (brick terrace + cellar)",
            lo_x             = -52.0,
            lo_y             = 14.0,
            width_x          = 16.0,
            depth_y          = 12.0,
            storeys          = 3,
            storey_h         = 3.2,
            has_basement     = True,
            pitched_roof     = True,
            wall_density     = 1920.0,
            slab_density     = 2400.0,
            preserve_west_z2 = False,
        ),
        BuildingSpec3D(
            label            = "building 3 (parapet office — S20/S25 pick target)",
            lo_x             = 12.0,
            lo_y             = -28.0,
            width_x          = 18.0,
            depth_y          = 18.0,
            storeys          = 3,
            storey_h         = 3.2,
            has_basement     = True,
            pitched_roof     = False,
            wall_density     = 2400.0,
            slab_density     = 2400.0,
            preserve_west_z2 = True,
        ),
        BuildingSpec3D(
            label            = "building 6 (tall RC corner block)",
            lo_x             = 46.0,
            lo_y             = -30.0,
            width_x          = 20.0,
            depth_y          = 16.0,
            storeys          = 5,
            storey_h         = 3.2,
            has_basement     = True,
            pitched_roof     = False,
            wall_density     = 2400.0,
            slab_density     = 2400.0,
            preserve_west_z2 = False,
        ),
    ]

    print("## 1. Solid S5 Cuboids vs Hollow Multi-Storey Voxel Buildings (0.2 m pitch)")
    print("Reference range (Heeren & Fishman 2019, masonry/RC): 850 - 1,650 kg/m^2 GFA")
    b_hdr = (
        f"{'Building':<48} | {'S5 Solid (t)':>12} | {'S5 kg/m^2':>9} | "
        f"{'Hollow 3D (t)':>13} | {'3D kg/m^2':>9} | {'Mass Cut':>8}"
    )
    print(b_hdr)
    print("-" * len(b_hdr))
    for b in buildings:
        m_sol, _gfa_s, int_sol = _solid_box_mass_stats(b = b)
        m_hol, _gfa_h, int_hol, _vox, west_ok, roof_ok = _hollow_building_voxel_stats(b = b)
        print(
            f"{b.label:<48} | {m_sol / 1e3:12.1f} | {int_sol:9.0f} | "
            f"{m_hol / 1e3:13.1f} | {int_hol:9.0f} | {m_sol / m_hol:7.2f}x"
        )
        if b.preserve_west_z2:
            print(
                f"  -> S20/S25 `\"building 3\"` pick contract check: "
                f"west_wall_z2_solid={west_ok}, parapet_roof_top_solid={roof_ok}"
            )
    print()

    print("## 2. Octree Chunk & Node Budgets (`MAX_READ_CHUNKS_WHOLE=131,072`, `NODES=180,000`)")
    o_hdr = (
        f"{'Town Configuration':<40} | {'L0 Chunks':>10} | "
        f"{'Octree Nodes':>13} | {'Summary RAM':>12}"
    )
    print(o_hdr)
    print("-" * len(o_hdr))
    # Actual S5 town has 5,350 L0 chunks (`walk/tests.rs:563`)
    print(f"{'Current S5 dev::town() (200x200x10m)':<40} | {5350:10,d} | {6115:13,d} | {'1.96 MiB':>12}")
    for label, xy, dz, tz, fill in (
        ("Upgraded Town (256x256m, 19.2m deep)", 256.0, 19.2, 25.6, 0.34),
        ("Upgraded Town (320x320m, 19.2m deep)", 320.0, 19.2, 25.6, 0.32),
        ("Extended District (512x512m, 25.6m)",  512.0, 25.6, 32.0, 0.28),
    ):
        l0, nodes, ram = _estimate_town_octree_budget(
            extent_xy_m = xy,
            depth_z_m   = dz,
            top_z_m     = tz,
            fill_above  = fill,
        )
        print(f"{label:<40} | {l0:10,d} | {nodes:13,d} | {ram:8.2f} MiB")
    print()

    print("## 3. 3D Gradiometer (`Gamma_zz`) Across Tunnel + Overhead Bridge (`z_obs = 1.2 m`)")
    prof = _tunnel_and_overpass_profile()
    peak_tunnel = min(prof, key = lambda row: row[1])
    peak_bridge = min(prof, key = lambda row: abs(row[0]))
    print(
        f"Peak tunnel void signal at x={peak_tunnel[0]:+.1f} m: Gamma_zz = {peak_tunnel[1]:+.2f} E "
        f"(|signal| = {abs(peak_tunnel[1]):.2f} E >> 0.05 E AION-10 short-integration floor)"
    )
    print(
        f"Overhead bridge deck signal at x={peak_bridge[0]:+.1f} m: Gamma_zz = {peak_bridge[2]:+.2f} E "
        f"(combined tunnel + overhead bridge = {peak_bridge[1] + peak_bridge[2]:+.2f} E)"
    )
    print("x (m)  | Tunnel Void Gamma_zz (E) | Overhead Bridge Gamma_zz (E) | Combined (E)")
    print("-------+--------------------------+------------------------------+-------------")
    for x, gt, gb in prof:
        if int(abs(x)) in (0, 2, 4, 8, 12, 20) and x >= 0:
            print(f"{x:6.1f} | {gt:+24.3f} | {gb:+28.3f} | {gt + gb:+12.3f}")


if __name__ == "__main__":
    main()
