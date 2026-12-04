"""
Quantitative audit of greedy meshing across all world LOD levels (0..4) and voxel bodies.

    world/body voxels -> cell/hybrid/bitwise greedy mesh -> quad counts, VRAM & body triangles

Run from the repository root:

    python docs/research/world_lod/greedy_lod_audit.py
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray

# ======================================= CONSTANTS ========================================

SIDE:              int = 32
BRICK_WORDS:       int = 1042
BRICK_GPU_BYTES:   int = BRICK_WORDS * 4
QUAD_GPU_BYTES:    int = 8
MAX_BRICK_SLOTS:   int = 8192
MAX_WORLD_QUADS:   int = 6 * 1024 * 1024
VERTEX_BODY_BYTES: int = 40


@dataclass(frozen = True)
class BrickStats:
    """
    Measurements for one 32^3 chunk or coarse LOD brick.

    Attributes:
        label          (str):   Category or level description.
        occupied       (int):   Non-empty cells out of 32,768.
        exposed_faces  (int):   Unit voxel faces exposed to air.
        quads_cell     (int):   Quads from scalar cell-by-cell greedy mesher.
        quads_bitwise  (int):   Quads from 32-bit binary bitwise greedy mesher.
        arena_quads    (int):   Power-of-two buddy block size in QuadArena.
        subblock_wrong (int):   Exposed faces given wrong material by 8^3 sub-block mode.
        scalar_ops     (int):   Inner-loop cell checks in scalar mask mesher.
        bitwise_ops    (int):   Inner-loop row/word operations in bitwise mesher.
    """

    label:          str
    occupied:       int
    exposed_faces:  int
    quads_cell:     int
    quads_bitwise:  int
    arena_quads:    int
    subblock_wrong: int
    scalar_ops:     int
    bitwise_ops:    int


@dataclass(frozen = True)
class BodyStats:
    """
    Triangle and byte counts for a voxel body in ``scene.rs``.

    Attributes:
        name            (str): Body scene name.
        octree_leaves   (int): Merged octree leaves emitted as cuboids today.
        tris_cuboid     (int): Current ``b.cuboid`` triangles (12 per leaf).
        tris_culled     (int): Exposed surface triangles (continuous Phase field).
        tris_greedy_mat (int): Coplanar greedy-merged triangles (Material/Level field).
    """

    name:            str
    octree_leaves:   int
    tris_cuboid:     int
    tris_culled:     int
    tris_greedy_mat: int


# =================================== DETERMINISTIC RNG ====================================

def _pcg_hash(v: int) -> int:
    x = ((v * 747796405) + 2891336453) & 0xFFFFFFFF
    shift = ((x >> 28) + 4) & 31
    x = (((x >> shift) ^ x) * 277803737) & 0xFFFFFFFF
    return ((x >> 22) ^ x) & 0xFFFFFFFF


def _noise2d(ix: int, iy: int, seed: int) -> float:
    h = _pcg_hash((ix * 374761393 + iy * 668265263 + seed * 1442695041) & 0xFFFFFFFF)
    return (h / 2147483647.5) - 1.0


def _smooth_height(x: float, y: float, wavelength: float, relief: float) -> float:
    total = 0.0
    amp   = 1.0 / 1.75
    step  = wavelength
    for octave in range(3):
        gx = x / step
        gy = y / step
        ix = int(np.floor(gx))
        iy = int(np.floor(gy))
        fx = gx - ix
        fy = gy - iy
        ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
        uy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)
        c00 = _noise2d(ix, iy, octave + 1)
        c10 = _noise2d(ix + 1, iy, octave + 1)
        c01 = _noise2d(ix, iy + 1, octave + 1)
        c11 = _noise2d(ix + 1, iy + 1, octave + 1)
        nx0 = c00 + ux * (c10 - c00)
        nx1 = c01 + ux * (c11 - c01)
        total += amp * (nx0 + uy * (nx1 - nx0))
        amp  *= 0.5
        step *= 0.5
    return -0.3 + relief * total


# ==================================== BRICK SYNTHESIS =====================================

def _make_town_brick(
    level:     int,
    bx:        int,
    by:        int,
    bz:        int,
    rich_town: bool = False,
) -> NDArray[np.uint8]:
    """
    Voxelises one 32^3 brick at LOD ``level`` (cell pitch ``0.1 * 2^level`` m).

    Args:
        level     (int):  LOD level (0 for chunk, 1..4 for coarse bricks).
        bx        (int):  Brick x key.
        by        (int):  Brick y key.
        bz        (int):  Brick z key.
        rich_town (bool): True for multi-material hollow town, False for S5 8-box town.
    Returns:
        NDArray[np.uint8]: Shape ``[32, 32, 32]``, 0 empty, 1..N material id.
    """
    cell = 0.1 * float(1 << level)
    side = SIDE * cell
    ox   = bx * side
    oy   = by * side
    oz   = bz * side
    grid = np.zeros((SIDE, SIDE, SIDE), dtype = np.uint8)

    xs = ox + (np.arange(SIDE, dtype = np.float64) + 0.5) * cell
    ys = oy + (np.arange(SIDE, dtype = np.float64) + 0.5) * cell
    zs = oz + (np.arange(SIDE, dtype = np.float64) + 0.5) * cell

    if oz > 26.0 or oz + side < -8.0:
        return grid

    for ix, x in enumerate(xs):
        if abs(x) > 100.0:
            continue
        for iy, y in enumerate(ys):
            if abs(y) > 100.0:
                continue
            h = _smooth_height(float(x), float(y), 60.0, 0.25)
            bottom = -6.0 if rich_town else -1.55
            for iz, z in enumerate(zs):
                if bottom <= z <= h:
                    if not rich_town:
                        grid[ix, iy, iz] = 1
                    elif z < -3.5:
                        grid[ix, iy, iz] = 5  # bedrock
                    elif z < -1.2:
                        grid[ix, iy, iz] = 6  # gravel aquifer
                    else:
                        grid[ix, iy, iz] = 1  # topsoil
                if not rich_town:
                    if -0.9 <= z <= -0.05 and 52.0 <= y <= 59.0:
                        grid[ix, iy, iz] = 3  # asphalt road
                    if -1.0 <= z <= 10.0 and 35.0 <= x <= 49.0 and -55.0 <= y <= -40.0:
                        grid[ix, iy, iz] = 2  # solid building 3
                else:
                    # Street grid + kerbs + pavements
                    in_ns = abs(x - 24.0) <= 5.5
                    in_ew = abs(y - 24.0) <= 5.5
                    if (in_ns or in_ew) and h - 0.35 <= z <= h + 0.05:
                        if abs(x - 24.0) <= 3.5 or abs(y - 24.0) <= 3.5:
                            grid[ix, iy, iz] = 3  # carriageway
                        elif abs(abs(x - 24.0) - 3.7) <= 0.2 or abs(abs(y - 24.0) - 3.7) <= 0.2:
                            grid[ix, iy, iz] = 7  # granite kerb
                        else:
                            grid[ix, iy, iz] = 8  # paved footway
                    # Hollow multi-storey building with windows, slabs & roof parapet
                    if 35.0 <= x <= 49.0 and -55.0 <= y <= -40.0 and -2.8 <= z <= 12.6:
                        wall_x = (x - 35.0 < 0.35) or (49.0 - x < 0.35)
                        wall_y = (y - (-55.0) < 0.35) or (-40.0 - y < 0.35)
                        slab   = abs((z + 2.8) % 3.2) < 0.25 or z > 12.1
                        part   = abs(x - 42.0) < 0.20 and (y < -49.0 or y > -46.0)
                        win_z  = 1.0 <= (z % 3.2) <= 2.3 and z > 0.2 and z < 11.6
                        win_xy = ((int(np.floor(x)) % 3 == 1) and wall_y) or (
                            (int(np.floor(y)) % 3 == 1) and wall_x
                        )
                        if slab:
                            grid[ix, iy, iz] = 2  # concrete slab
                        elif wall_x or wall_y:
                            grid[ix, iy, iz] = 9 if (win_z and win_xy) else 4  # glass vs brick
                        elif part and z > 0.0 and z < 12.0:
                            grid[ix, iy, iz] = 2
                        else:
                            grid[ix, iy, iz] = 0  # hollow room interior!
                    # Subterranean utility tunnel along x = 24 m
                    if abs(x - 24.0) <= 1.5 and -4.8 <= z <= -2.0:
                        lining = abs(x - 24.0) >= 1.2 or z <= -4.5 or z >= -2.3
                        grid[ix, iy, iz] = 2 if lining else 0
    return grid


# ===================================== GREEDY MESHERS =====================================

def scalar_greedy_mesh(
    cells:      NDArray[np.uint8],
    neighbours: list[NDArray[np.uint8] | None],
) -> tuple[list[tuple[int, int, int, int, int, int, int]], int]:
    """
    Reference scalar cell-by-cell greedy mesher matching ``greedy_mesh_by_cells``.

    Args:
        cells      (NDArray[np.uint8]):              32^3 material+0 array.
        neighbours (list[NDArray[np.uint8] | None]): Six face neighbours (-x,+x,-y,+y,-z,+z).
    Returns:
        tuple[list[tuple[int, int, int, int, int, int, int]], int]:
            ``(quads, scalar_ops)`` where each quad is ``(face, plane, a, b, w, h, mat)``.
    """
    padded = np.zeros((SIDE + 2, SIDE + 2, SIDE + 2), dtype = np.uint8)
    padded[1:33, 1:33, 1:33] = cells
    if neighbours[0] is not None:
        padded[0, 1:33, 1:33] = neighbours[0][31, :, :]
    if neighbours[1] is not None:
        padded[33, 1:33, 1:33] = neighbours[1][0, :, :]
    if neighbours[2] is not None:
        padded[1:33, 0, 1:33] = neighbours[2][:, 31, :]
    if neighbours[3] is not None:
        padded[1:33, 33, 1:33] = neighbours[3][:, 0, :]
    if neighbours[4] is not None:
        padded[1:33, 1:33, 0] = neighbours[4][:, :, 31]
    if neighbours[5] is not None:
        padded[1:33, 1:33, 33] = neighbours[5][:, :, 0]

    quads: list[tuple[int, int, int, int, int, int, int]] = []
    ops   = 0
    mask  = np.zeros((SIDE, SIDE), dtype = np.uint8)

    for face in range(6):
        axis     = face // 2
        positive = (face % 2) == 1
        u_axis   = (axis + 1) % 3
        v_axis   = (axis + 2) % 3
        step     = 1 if positive else -1
        for sl in range(SIDE):
            mask.fill(0)
            for b in range(SIDE):
                for a in range(SIDE):
                    ops += 1
                    c = [0, 0, 0]
                    c[axis]   = sl + 1
                    c[u_axis] = a + 1
                    c[v_axis] = b + 1
                    here = int(padded[c[0], c[1], c[2]])
                    c[axis] += step
                    beyond = int(padded[c[0], c[1], c[2]])
                    if here != 0 and beyond == 0:
                        mask[a, b] = here
            for b in range(SIDE):
                a = 0
                while a < SIDE:
                    ops += 1
                    m = int(mask[a, b])
                    if m == 0:
                        a += 1
                        continue
                    w = 1
                    while a + w < SIDE and int(mask[a + w, b]) == m:
                        ops += 1
                        w += 1
                    h = 1
                    while b + h < SIDE:
                        ok = True
                        for k in range(w):
                            ops += 1
                            if int(mask[a + k, b + h]) != m:
                                ok = False
                                break
                        if not ok:
                            break
                        h += 1
                    mask[a:a + w, b:b + h] = 0
                    plane = sl + (1 if positive else 0)
                    quads.append((face, plane, a, b, w, h, m))
                    a += w
    return quads, ops


def _tzcnt32(v: int) -> int:
    return (v & -v).bit_length() - 1


def _trailing_ones32(v: int) -> int:
    inv = (~v) & 0xFFFFFFFF
    if inv == 0:
        return 32
    return (inv & -inv).bit_length() - 1


def bitwise_binary_greedy_mesh(
    cells:      NDArray[np.uint8],
    neighbours: list[NDArray[np.uint8] | None],
) -> tuple[list[tuple[int, int, int, int, int, int, int]], int]:
    """
    32-bit bitwise binary greedy mesher using ``u32`` row masks, ``tzcnt``, and bit-run
    height merging across chunk-local palette masks.

    Args:
        cells      (NDArray[np.uint8]):              32^3 material+0 array.
        neighbours (list[NDArray[np.uint8] | None]): Six face neighbours (-x,+x,-y,+y,-z,+z).
    Returns:
        tuple[list[tuple[int, int, int, int, int, int, int]], int]:
            ``(quads, bitwise_ops)`` covering the exact exposed faces.
    """
    occ_x = [[0] * (SIDE + 2) for _ in range(SIDE + 2)]
    for z in range(SIDE):
        for y in range(SIDE):
            word = 0
            row  = cells[:, y, z]
            for x in range(SIDE):
                if int(row[x]) != 0:
                    word |= 1 << (x + 1)
            if neighbours[0] is not None and int(neighbours[0][31, y, z]) != 0:
                word |= 1
            if neighbours[1] is not None and int(neighbours[1][0, y, z]) != 0:
                word |= 1 << 33
            occ_x[y + 1][z + 1] = word
    for idx, face_nb in ((0, neighbours[2]), (33, neighbours[3])):
        if face_nb is not None:
            sl_y = 31 if idx == 0 else 0
            for z in range(SIDE):
                w = 0
                for x in range(SIDE):
                    if int(face_nb[x, sl_y, z]) != 0:
                        w |= 1 << (x + 1)
                occ_x[idx][z + 1] = w
    for idx, face_nb in ((0, neighbours[4]), (33, neighbours[5])):
        if face_nb is not None:
            sl_z = 31 if idx == 0 else 0
            for y in range(SIDE):
                w = 0
                for x in range(SIDE):
                    if int(face_nb[x, y, sl_z]) != 0:
                        w |= 1 << (x + 1)
                occ_x[y + 1][idx] = w

    inside = 0xFFFFFFFF << 1
    quads: list[tuple[int, int, int, int, int, int, int]] = []
    ops   = 0

    for face in range(6):
        axis     = face // 2
        positive = (face % 2) == 1
        exposed  = [[0] * SIDE for _ in range(SIDE)]
        any_bits = 0
        for z in range(1, SIDE + 1):
            for y in range(1, SIDE + 1):
                ops += 1
                here = occ_x[y][z]
                if axis == 0:
                    beyond = (here >> 1) if positive else (here << 1)
                elif axis == 1:
                    beyond = occ_x[y + (1 if positive else -1)][z]
                else:
                    beyond = occ_x[y][z + (1 if positive else -1)]
                bits = ((here & ~beyond) & inside) >> 1
                exposed[y - 1][z - 1] = bits
                any_bits |= bits
        if any_bits == 0:
            continue

        for sl in range(SIDE):
            # Build 32 row bitmasks (bit a = u, index b = v) per material in this slice
            mat_rows: dict[int, list[int]] = {}
            if axis == 0:
                if ((any_bits >> sl) & 1) == 0:
                    continue
                for z in range(SIDE):
                    ops += 1
                    col_bits = 0
                    for y in range(SIDE):
                        if (exposed[y][z] >> sl) & 1:
                            col_bits |= 1 << y
                    while col_bits != 0:
                        ops += 1
                        y = _tzcnt32(col_bits)
                        col_bits &= col_bits - 1
                        m = int(cells[sl, y, z])
                        if m not in mat_rows:
                            mat_rows[m] = [0] * SIDE
                        mat_rows[m][z] |= 1 << y
            elif axis == 1:
                for z in range(SIDE):
                    ops += 1
                    bits = exposed[sl][z]
                    while bits != 0:
                        ops += 1
                        x = _tzcnt32(bits)
                        bits &= bits - 1
                        m = int(cells[x, sl, z])
                        if m not in mat_rows:
                            mat_rows[m] = [0] * SIDE
                        mat_rows[m][x] |= 1 << z
            else:
                for y in range(SIDE):
                    ops += 1
                    bits = exposed[y][sl]
                    while bits != 0:
                        ops += 1
                        x = _tzcnt32(bits)
                        bits &= bits - 1
                        m = int(cells[x, y, sl])
                        if m not in mat_rows:
                            mat_rows[m] = [0] * SIDE
                        mat_rows[m][y] |= 1 << x

            plane = sl + (1 if positive else 0)
            for m, rows in sorted(mat_rows.items()):
                for b in range(SIDE):
                    row = rows[b]
                    while row != 0:
                        ops  += 1
                        a     = _tzcnt32(row)
                        w     = _trailing_ones32(row >> a)
                        wmask = (((1 << w) - 1) << a) & 0xFFFFFFFF
                        rows[b] &= ~wmask
                        row     &= ~wmask
                        h = 1
                        while b + h < SIDE and (rows[b + h] & wmask) == wmask:
                            ops += 1
                            rows[b + h] &= ~wmask
                            h += 1
                        quads.append((face, plane, a, b, w, h, m))
    return quads, ops


def _expand_quads_to_unit_faces(
    quads: list[tuple[int, int, int, int, int, int, int]],
) -> dict[tuple[int, int, int, int], int]:
    out: dict[tuple[int, int, int, int], int] = {}
    for face, plane, a, b, w, h, m in quads:
        for dv in range(h):
            for du in range(w):
                key = (face, plane, a + du, b + dv)
                assert key not in out, f"overlapping quad face at {key}"
                out[key] = m
    return out


def _subblock_wrong_faces(
    cells:      NDArray[np.uint8],
    unit_faces: dict[tuple[int, int, int, int], int],
) -> int:
    sub_mat = np.zeros((4, 4, 4), dtype = np.uint8)
    for sx in range(4):
        for sy in range(4):
            for sz in range(4):
                sub = cells[sx * 8:(sx + 1) * 8, sy * 8:(sy + 1) * 8, sz * 8:(sz + 1) * 8]
                nz  = sub[sub != 0]
                if nz.size > 0:
                    vals, counts = np.unique(nz, return_counts = True)
                    sub_mat[sx, sy, sz] = int(vals[int(np.argmax(counts))])
    wrong = 0
    for (face, plane, a, b), true_m in unit_faces.items():
        axis     = face // 2
        positive = (face % 2) == 1
        c        = [0, 0, 0]
        c[axis]           = plane - (1 if positive else 0)
        c[(axis + 1) % 3] = a
        c[(axis + 2) % 3] = b
        approx = int(sub_mat[c[0] // 8, c[1] // 8, c[2] // 8])
        if approx != true_m:
            wrong += 1
    return wrong


def _buddy_quads(n: int) -> int:
    if n <= 0:
        return 0
    p = 1
    while p < n:
        p <<= 1
    return p


# ==================================== VOXEL BODY AUDIT ====================================

def _octree_leaf_count(vol: NDArray[np.uint8]) -> int:
    n = vol.shape[0]
    if n == 1:
        return 1 if int(vol[0, 0, 0]) != 0 else 0
    if np.all(vol == vol[0, 0, 0]):
        return 1 if int(vol[0, 0, 0]) != 0 else 0
    half = n // 2
    total = 0
    for ox in (0, half):
        for oy in (0, half):
            for oz in (0, half):
                total += _octree_leaf_count(
                    vol[ox:ox + half, oy:oy + half, oz:oz + half],
                )
    return total


def _audit_body(name: str, vol: NDArray[np.uint8]) -> BodyStats:
    leaves = _octree_leaf_count(vol)
    quads, _ = bitwise_binary_greedy_mesh(vol, [None] * 6)
    unit_faces = _expand_quads_to_unit_faces(quads)
    return BodyStats(
        name            = name,
        octree_leaves   = leaves,
        tris_cuboid     = leaves * 12,
        tris_culled     = len(unit_faces) * 2,
        tris_greedy_mat = len(quads) * 2,
    )


def _sphere_body(shell: bool) -> NDArray[np.uint8]:
    vol = np.zeros((SIDE, SIDE, SIDE), dtype = np.uint8)
    for x in range(SIDE):
        for y in range(SIDE):
            for z in range(SIDE):
                dx = (x + 0.5) / SIDE - 0.5
                dy = (y + 0.5) / SIDE - 0.5
                dz = (z + 0.5) / SIDE - 0.5
                r  = float(np.sqrt(dx * dx + dy * dy + dz * dz))
                if r <= 0.48 and (not shell or r >= 0.34):
                    vol[x, y, z] = 1
    return vol


def _walker_body() -> NDArray[np.uint8]:
    vol = np.zeros((SIDE, SIDE, SIDE), dtype = np.uint8)
    # Two legs, torso, two arms, head in a 32^3 body grid (multi-material: 1 suit, 2 skin, 3 boot)
    vol[11:15, 14:18, 0:13]  = 1
    vol[17:21, 14:18, 0:13]  = 1
    vol[11:15, 13:19, 0:3]   = 3
    vol[17:21, 13:19, 0:3]   = 3
    vol[10:22, 13:19, 13:24] = 1
    vol[7:10, 14:18, 13:23]  = 1
    vol[22:25, 14:18, 13:23] = 1
    vol[13:19, 13:19, 24:30] = 2
    return vol


# ========================================== MAIN ==========================================

def main() -> None:
    # M1 correctness & control on random multi-material 32^3 bricks with neighbours
    rng = np.random.default_rng(42)
    for trial in range(6):
        fill  = 0.15 + 0.15 * trial
        raw   = (rng.random((SIDE, SIDE, SIDE)) < fill).astype(np.uint8)
        mats  = rng.integers(1, 5, size = (SIDE, SIDE, SIDE), dtype = np.uint8)
        cells = raw * mats
        nbs: list[NDArray[np.uint8] | None] = [
            ((rng.random((SIDE, SIDE, SIDE)) < fill).astype(np.uint8) * mats)
            if (trial + f) % 2 == 0 else None
            for f in range(6)
        ]
        q_scalar, _  = scalar_greedy_mesh(cells, nbs)
        q_bitwise, _ = bitwise_binary_greedy_mesh(cells, nbs)
        u_scalar     = _expand_quads_to_unit_faces(q_scalar)
        u_bitwise    = _expand_quads_to_unit_faces(q_bitwise)
        assert u_scalar == u_bitwise, f"M1 failed on trial {trial}"
        assert len(q_scalar) == len(q_bitwise), f"quad count mismatch on trial {trial}"

    # M1 control: dropping a present +x neighbour changes exposed faces
    ctrl_cells = np.ones((SIDE, SIDE, SIDE), dtype = np.uint8)
    q_with, _    = bitwise_binary_greedy_mesh(ctrl_cells, [ctrl_cells] * 6)
    q_without, _ = bitwise_binary_greedy_mesh(ctrl_cells, [ctrl_cells] * 5 + [None])
    assert len(q_with) == 0 and len(q_without) == 1, "M1 control failed"

    print("=== AUDIT 1A: WORLD CHUNK & LOD BRICK GREEDY MESHING (LEVELS 0..3) ===")
    rows: list[BrickStats] = []
    rich_l2_sealed_arena = 0
    for rich, tag in ((False, "S5-town"), (True, "Rich-town")):
        for level in (0, 1, 2, 3):
            cell   = 0.1 * float(1 << level)
            side   = SIDE * cell
            b_lo   = int(np.floor(-100.0 / side))
            b_hi   = int(np.floor(99.999 / side))
            z_lo   = int(np.floor((-6.0 if rich else -1.6) / side))
            z_hi   = int(np.floor((14.0 if rich else 22.0) / side))
            # Sample up to 36 bricks covering buildings, roads, tunnels, and terrain
            coords: list[tuple[int, int, int]] = []
            step_xy = max(1, (b_hi - b_lo + 1) // 6)
            for bx in range(b_lo, b_hi + 1, step_xy):
                for by in range(b_lo, b_hi + 1, step_xy):
                    for bz in range(z_lo, z_hi + 1):
                        coords.append((bx, by, bz))
            vol_map: dict[tuple[int, int, int], NDArray[np.uint8]] = {}
            for key in coords:
                b = _make_town_brick(level, key[0], key[1], key[2], rich_town = rich)
                if np.any(b != 0):
                    vol_map[key] = b

            occ_sum = faces_sum = qc_sum = qb_sum = arena_sum = wrong_sum = 0
            sops_sum = bops_sum = sealed_arena_sum = count = 0
            for (bx, by, bz), cells in vol_map.items():
                # Neighbours at the SAME LOD level (watertight boundary rule: None if absent)
                nbs_same: list[NDArray[np.uint8] | None] = [
                    vol_map.get((bx - 1, by, bz)),
                    vol_map.get((bx + 1, by, bz)),
                    vol_map.get((bx, by - 1, bz)),
                    vol_map.get((bx, by + 1, bz)),
                    vol_map.get((bx, by, bz - 1)),
                    vol_map.get((bx, by, bz + 1)),
                ]
                qc, sops = scalar_greedy_mesh(cells, nbs_same)
                qb, bops = bitwise_binary_greedy_mesh(cells, nbs_same)
                ufaces   = _expand_quads_to_unit_faces(qb)
                if not ufaces:
                    continue
                count     += 1
                occ_sum   += int(np.count_nonzero(cells))
                faces_sum += len(ufaces)
                qc_sum    += len(qc)
                qb_sum    += len(qb)
                arena_sum += _buddy_quads(len(qb))
                if level >= 1:
                    # B3 sealed stand-in capability: split quads at 8-cell sub-block planes +
                    # emit conditional internal risers on sl in (8, 16, 24) where both sides solid
                    split_q = sum(
                        (((a + w - 1) >> 3) - (a >> 3) + 1) * (((b_c + h - 1) >> 3) - (b_c >> 3) + 1)
                        for (_f, _p, a, b_c, w, h, _m) in qb
                    )
                    riser_q = 0
                    c = cells
                    for sb in (8, 16, 24):
                        for u0 in (0, 8, 16, 24):
                            for v0 in (0, 8, 16, 24):
                                u1, v1 = u0 + 8, v0 + 8
                                rx = (c[sb - 1, u0:u1, v0:v1] != 0) & (c[sb, u0:u1, v0:v1] != 0)
                                ry = (c[u0:u1, sb - 1, v0:v1] != 0) & (c[u0:u1, sb, v0:v1] != 0)
                                rz = (c[u0:u1, v0:v1, sb - 1] != 0) & (c[u0:u1, v0:v1, sb] != 0)
                                riser_q += 2 * (int(np.any(rx)) + int(np.any(ry)) + int(np.any(rz)))
                    sealed_arena_sum += _buddy_quads(split_q + riser_q)
                else:
                    sealed_arena_sum += _buddy_quads(len(qb))
                wrong_sum += _subblock_wrong_faces(cells, ufaces)
                sops_sum  += sops
                bops_sum  += bops

            if rich and level == 2:
                rich_l2_sealed_arena = sealed_arena_sum // count
            rows.append(BrickStats(
                label          = f"{tag} L{level} ({count} bricks)",
                occupied       = occ_sum // count,
                exposed_faces  = faces_sum // count,
                quads_cell     = qc_sum // count,
                quads_bitwise  = qb_sum // count,
                arena_quads    = arena_sum // count,
                subblock_wrong = int(round(1000.0 * wrong_sum / max(1, faces_sum))),
                scalar_ops     = sops_sum // count,
                bitwise_ops    = bops_sum // count,
            ))

    header = (
        f"{'Case':<26} {'Occ':>6} {'Faces':>6} {'Quads':>6} "
        f"{'QuadB':>6} {'ArenaB':>7} {'vsBrick':>8} {'SubErr%':>8} {'OpRatio':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        quad_b  = r.quads_bitwise * QUAD_GPU_BYTES
        arena_b = r.arena_quads * QUAD_GPU_BYTES
        ratio   = BRICK_GPU_BYTES / max(1, quad_b)
        sub_pct = 0.1 * r.subblock_wrong
        op_rat  = r.scalar_ops / max(1, r.bitwise_ops)
        print(
            f"{r.label:<26} {r.occupied:>6} {r.exposed_faces:>6} {r.quads_bitwise:>6} "
            f"{quad_b:>6} {arena_b:>7} {ratio:>7.1f}x {sub_pct:>7.1f}% {op_rat:>7.1f}x"
        )
        assert quad_b <= 0.25 * BRICK_GPU_BYTES, f"M2 failed on {r.label}: {quad_b} B"

    # M3 check: Rich-town coarse bricks suffer >= 15% material corruption in 8^3 Brick format
    rich_coarse_err = max(
        0.1 * r.subblock_wrong
        for r in rows
        if "Rich-town L" in r.label and "L0" not in r.label
    )
    s5_l0_err = min(0.1 * r.subblock_wrong for r in rows if "S5-town L0" in r.label)
    assert rich_coarse_err >= 15.0, (
        f"M3 expected >=15% sub-block material error, got {rich_coarse_err:.1f}%"
    )
    print(
        f"\nM3 verified: 8^3 sub-block material smearing corrupts up to {rich_coarse_err:.1f}% "
        f"of coarse faces (S5 L0 baseline {s5_l0_err:.1f}%), vs 0.0% for per-cell greedy quads."
    )

    # Full 8,192-slot GPU memory budget check
    mean_arena_quads = max(r.arena_quads for r in rows)
    total_8k_quads   = MAX_BRICK_SLOTS * mean_arena_quads
    print(
        f"M2 GPU budget: 8,192 slots x {mean_arena_quads} buddy quads = "
        f"{total_8k_quads:,} quads ({total_8k_quads * 8 / (1024 * 1024):.2f} MiB; "
        f"with B3 8-cell split + conditional risers: {rich_l2_sealed_arena} buddy quads/slot = "
        f"{MAX_BRICK_SLOTS * rich_l2_sealed_arena * 8 / (1024 * 1024):.2f} MiB) "
        f"inside 48.00 MiB QuadArena, retiring the 34.14 MB brick store + 0.13 MB around table."
    )
    assert total_8k_quads < MAX_WORLD_QUADS

    print("\n=== AUDIT 1B: VOXEL BODY MESHING IN scene.rs ===")
    bodies = [
        _audit_body("sphere (r/16)", _sphere_body(shell = False)),
        _audit_body("hollow-sphere", _sphere_body(shell = True)),
        _audit_body("articulated-walker", _walker_body()),
    ]
    b_hdr = (
        f"{'Body':<22} {'Leaves':>7} {'CuboidTris':>11} {'CulledTris':>11} "
        f"{'GreedyTris':>11} {'PhaseGain':>10} {'MatGain':>9} {'SavedKB':>9}"
    )
    print(b_hdr)
    print("-" * len(b_hdr))
    for b in bodies:
        gain_phase = b.tris_cuboid / max(1, b.tris_culled)
        gain_mat   = b.tris_cuboid / max(1, b.tris_greedy_mat)
        saved_kb   = (b.tris_cuboid - b.tris_greedy_mat) * 3 * VERTEX_BODY_BYTES / 1024.0
        print(
            f"{b.name:<22} {b.octree_leaves:>7} {b.tris_cuboid:>11} {b.tris_culled:>11} "
            f"{b.tris_greedy_mat:>11} {gain_phase:>9.2f}x {gain_mat:>8.2f}x {saved_kb:>8.1f}"
        )
        assert gain_phase >= 2.0, f"M4 phase culling gain too small on {b.name}"
        assert gain_mat >= 5.0, f"M4 greedy material gain too small on {b.name}"

    print("\nALL AUDIT 1 CRITERIA (M1..M4 + CONTROLS) PASSED.")


if __name__ == "__main__":
    main()
