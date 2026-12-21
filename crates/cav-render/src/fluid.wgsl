// Uniform 3D staggered MAC fluid projection compute passes (TASK-S8-01, `docs/research/fluids.md`).
//
// Core WebGPU compliant: uses only `f32` storage buffers (7 `var<storage,` declarations total,
// <= 6 per compute stage) and `@workgroup_size(4, 4, 4)` (64 invocations).
//
// Indexing convention (`x` fastest, `y`, `z` slowest):
//   cell(i,j,k)  = (k * ny + j) * nx + i
//   u(i,j,k)     = (k * ny + j) * (nx + 1) + i
//   v(i,j,k)     = (k * (ny + 1) + j) * nx + i
//   w(i,j,k)     = (k * ny + j) * nx + i
//   faces(i,j,k) = (k * (ny + 1) + j) * (nx + 1) + i  (.x=ax, .y=ay, .z=az, .w=is_fluid)

struct FluidUniform {
    // [nx, ny, nz, rb_color]
    dims: vec4<u32>,
    // [cnx, cny, cnz, stride_x]
    cdims: vec4<u32>,
    // [stride_y, stride_z, advect_scheme, flags_bits (bit0=no_slip, bit1=non_cons_control)]
    flags: vec4<u32>,
    // [h, dt, nu, kappa]
    phys0: vec4<f32>,
    // [g_beta, helmholtz_lambda, omega, restrict_scale]
    phys1: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: FluidUniform;

@group(1) @binding(0) var<storage, read> buf_in0: array<f32>;
@group(1) @binding(1) var<storage, read> buf_in1: array<f32>;
@group(1) @binding(2) var<storage, read> buf_in2: array<f32>;
@group(1) @binding(3) var<storage, read> buf_in3: array<f32>;
@group(1) @binding(4) var<storage, read> buf_faces: array<vec4<f32>>;
@group(1) @binding(5) var<storage, read_write> buf_out0: array<f32>;
@group(1) @binding(6) var<storage, read_write> buf_out1: array<f32>;

const EPS_SLOPE: f32 = 1e-12;
const EPS_DIAG: f32 = 1e-10;

fn cidx(i: u32, j: u32, k: u32, nx: u32, ny: u32) -> u32 {
    return (k * ny + j) * nx + i;
}

fn uidx(i: u32, j: u32, k: u32, nx: u32, ny: u32) -> u32 {
    return (k * ny + j) * (nx + 1u) + i;
}

fn vidx(i: u32, j: u32, k: u32, nx: u32, ny: u32) -> u32 {
    return (k * (ny + 1u) + j) * nx + i;
}

fn widx(i: u32, j: u32, k: u32, nx: u32, ny: u32) -> u32 {
    return (k * ny + j) * nx + i;
}

fn fidx(i: u32, j: u32, k: u32, nx: u32, ny: u32) -> u32 {
    return (k * (ny + 1u) + j) * (nx + 1u) + i;
}

fn tvd_face_value(
    q_ll: f32,
    q_l: f32,
    q_r: f32,
    q_rr: f32,
    open_ll: bool,
    open_rr: bool,
    vel: f32,
    scheme: u32,
) -> f32 {
    if (scheme == 1u) {
        return 0.5 * (q_l + q_r);
    }
    if (scheme == 2u) {
        if (vel >= 0.0) {
            return q_l;
        }
        return q_r;
    }
    if (vel >= 0.0) {
        if (!open_ll) {
            return q_l;
        }
        let dq = q_r - q_l;
        if (abs(dq) <= EPS_SLOPE) {
            return q_l;
        }
        let r = (q_l - q_ll) / dq;
        var phi = 0.0;
        if (r > 1.0) {
            phi = 2.0 / (1.0 + (1.0 / r));
        } else if (r > 0.0) {
            phi = (2.0 * r) / (1.0 + r);
        }
        return q_l + (0.5 * phi * dq);
    }
    if (!open_rr) {
        return q_r;
    }
    let dq = q_l - q_r;
    if (abs(dq) <= EPS_SLOPE) {
        return q_r;
    }
    let r = (q_r - q_rr) / dq;
    var phi = 0.0;
    if (r > 1.0) {
        phi = 2.0 / (1.0 + (1.0 / r));
    } else if (r > 0.0) {
        phi = (2.0 * r) / (1.0 + r);
    }
    return q_r + (0.5 * phi * dq);
}

fn scalar_flux_x(i: u32, j: u32, k: u32, nx: u32, ny: u32, h: f32, kappa: f32, scheme: u32) -> f32 {
    if (i == 0u || i == nx) {
        return 0.0;
    }
    let a = buf_faces[fidx(i, j, k, nx, ny)].x;
    if (a <= 0.0) {
        return 0.0;
    }
    let vel = buf_in1[uidx(i, j, k, nx, ny)];
    let q_l = buf_in0[cidx(i - 1u, j, k, nx, ny)];
    let q_r = buf_in0[cidx(i, j, k, nx, ny)];
    var open_ll = false;
    if (i >= 2u) {
        open_ll = buf_faces[fidx(i - 1u, j, k, nx, ny)].x > 0.0;
    }
    var open_rr = false;
    if ((i + 1u) < nx) {
        open_rr = buf_faces[fidx(i + 1u, j, k, nx, ny)].x > 0.0;
    }
    var q_ll = q_l;
    if (open_ll) {
        q_ll = buf_in0[cidx(i - 2u, j, k, nx, ny)];
    }
    var q_rr = q_r;
    if (open_rr) {
        q_rr = buf_in0[cidx(i + 1u, j, k, nx, ny)];
    }
    let q_face = tvd_face_value(q_ll, q_l, q_r, q_rr, open_ll, open_rr, vel, scheme);
    let diff = (kappa * (q_r - q_l)) / h;
    return a * ((vel * q_face) - diff);
}

fn scalar_flux_y(i: u32, j: u32, k: u32, nx: u32, ny: u32, h: f32, kappa: f32, scheme: u32) -> f32 {
    if (j == 0u || j == ny) {
        return 0.0;
    }
    let a = buf_faces[fidx(i, j, k, nx, ny)].y;
    if (a <= 0.0) {
        return 0.0;
    }
    let vel = buf_in2[vidx(i, j, k, nx, ny)];
    let q_l = buf_in0[cidx(i, j - 1u, k, nx, ny)];
    let q_r = buf_in0[cidx(i, j, k, nx, ny)];
    var open_ll = false;
    if (j >= 2u) {
        open_ll = buf_faces[fidx(i, j - 1u, k, nx, ny)].y > 0.0;
    }
    var open_rr = false;
    if ((j + 1u) < ny) {
        open_rr = buf_faces[fidx(i, j + 1u, k, nx, ny)].y > 0.0;
    }
    var q_ll = q_l;
    if (open_ll) {
        q_ll = buf_in0[cidx(i, j - 2u, k, nx, ny)];
    }
    var q_rr = q_r;
    if (open_rr) {
        q_rr = buf_in0[cidx(i, j + 1u, k, nx, ny)];
    }
    let q_face = tvd_face_value(q_ll, q_l, q_r, q_rr, open_ll, open_rr, vel, scheme);
    let diff = (kappa * (q_r - q_l)) / h;
    return a * ((vel * q_face) - diff);
}

fn scalar_flux_z(i: u32, j: u32, k: u32, nx: u32, ny: u32, nz: u32, h: f32, kappa: f32, scheme: u32) -> f32 {
    if (k == 0u || k == nz) {
        return 0.0;
    }
    let a = buf_faces[fidx(i, j, k, nx, ny)].z;
    if (a <= 0.0) {
        return 0.0;
    }
    let vel = buf_in3[widx(i, j, k, nx, ny)];
    let q_l = buf_in0[cidx(i, j, k - 1u, nx, ny)];
    let q_r = buf_in0[cidx(i, j, k, nx, ny)];
    var open_ll = false;
    if (k >= 2u) {
        open_ll = buf_faces[fidx(i, j, k - 1u, nx, ny)].z > 0.0;
    }
    var open_rr = false;
    if ((k + 1u) < nz) {
        open_rr = buf_faces[fidx(i, j, k + 1u, nx, ny)].z > 0.0;
    }
    var q_ll = q_l;
    if (open_ll) {
        q_ll = buf_in0[cidx(i, j, k - 2u, nx, ny)];
    }
    var q_rr = q_r;
    if (open_rr) {
        q_rr = buf_in0[cidx(i, j, k + 1u, nx, ny)];
    }
    let q_face = tvd_face_value(q_ll, q_l, q_r, q_rr, open_ll, open_rr, vel, scheme);
    let diff = (kappa * (q_r - q_l)) / h;
    return a * ((vel * q_face) - diff);
}

// buf_in0=theta, buf_in1=u, buf_in2=v, buf_in3=w, buf_faces=faces, buf_out0=theta_next
@compute @workgroup_size(4, 4, 4)
fn cs_advect_scalar(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nx = params.dims.x;
    let ny = params.dims.y;
    let nz = params.dims.z;
    let i = gid.x;
    let j = gid.y;
    let k = gid.z;
    if (i >= nx || j >= ny || k >= nz) {
        return;
    }
    let c = cidx(i, j, k, nx, ny);
    let fl = buf_faces[fidx(i, j, k, nx, ny)].w;
    if (fl <= 0.0) {
        buf_out0[c] = 0.0;
        return;
    }

    let h = params.phys0.x;
    let dt = params.phys0.y;
    let kappa = params.phys0.w;
    let scheme = params.flags.z;
    let non_cons = (params.flags.w & 2u) != 0u;
    let tc = buf_in0[c];

    if (non_cons) {
        let inv_h = 1.0 / h;
        let ax_l = buf_faces[fidx(i, j, k, nx, ny)].x;
        let ax_r = buf_faces[fidx(i + 1u, j, k, nx, ny)].x;
        let ay_l = buf_faces[fidx(i, j, k, nx, ny)].y;
        let ay_r = buf_faces[fidx(i, j + 1u, k, nx, ny)].y;
        let az_l = buf_faces[fidx(i, j, k, nx, ny)].z;
        let az_r = buf_faces[fidx(i, j, k + 1u, nx, ny)].z;

        let uc = 0.5 * ((ax_l * buf_in1[uidx(i, j, k, nx, ny)]) + (ax_r * buf_in1[uidx(i + 1u, j, k, nx, ny)]));
        let vc = 0.5 * ((ay_l * buf_in2[vidx(i, j, k, nx, ny)]) + (ay_r * buf_in2[vidx(i, j + 1u, k, nx, ny)]));
        let wc = 0.5 * ((az_l * buf_in3[widx(i, j, k, nx, ny)]) + (az_r * buf_in3[widx(i, j, k + 1u, nx, ny)]));

        var t_xm = tc;
        if (i > 0u && ax_l > 0.0) { t_xm = buf_in0[cidx(i - 1u, j, k, nx, ny)]; }
        var t_xp = tc;
        if ((i + 1u) < nx && ax_r > 0.0) { t_xp = buf_in0[cidx(i + 1u, j, k, nx, ny)]; }
        var t_ym = tc;
        if (j > 0u && ay_l > 0.0) { t_ym = buf_in0[cidx(i, j - 1u, k, nx, ny)]; }
        var t_yp = tc;
        if ((j + 1u) < ny && ay_r > 0.0) { t_yp = buf_in0[cidx(i, j + 1u, k, nx, ny)]; }
        var t_zm = tc;
        if (k > 0u && az_l > 0.0) { t_zm = buf_in0[cidx(i, j, k - 1u, nx, ny)]; }
        var t_zp = tc;
        if ((k + 1u) < nz && az_r > 0.0) { t_zp = buf_in0[cidx(i, j, k + 1u, nx, ny)]; }

        var dtx = (t_xp - tc) * inv_h;
        if (uc >= 0.0) { dtx = (tc - t_xm) * inv_h; }
        var dty = (t_yp - tc) * inv_h;
        if (vc >= 0.0) { dty = (tc - t_ym) * inv_h; }
        var dtz = (t_zp - tc) * inv_h;
        if (wc >= 0.0) { dtz = (tc - t_zm) * inv_h; }

        let adv = (uc * dtx) + (vc * dty) + (wc * dtz);
        let lap_x = (ax_r * (t_xp - tc)) - (ax_l * (tc - t_xm));
        let lap_y = (ay_r * (t_yp - tc)) - (ay_l * (tc - t_ym));
        let lap_z = (az_r * (t_zp - tc)) - (az_l * (tc - t_zm));
        let lap = (lap_x + lap_y + lap_z) * (inv_h * inv_h);
        buf_out0[c] = tc - (dt * (adv - (kappa * lap)));
        return;
    }

    let fx_lo = scalar_flux_x(i, j, k, nx, ny, h, kappa, scheme);
    let fx_hi = scalar_flux_x(i + 1u, j, k, nx, ny, h, kappa, scheme);
    let fy_lo = scalar_flux_y(i, j, k, nx, ny, h, kappa, scheme);
    let fy_hi = scalar_flux_y(i, j + 1u, k, nx, ny, h, kappa, scheme);
    let fz_lo = scalar_flux_z(i, j, k, nx, ny, nz, h, kappa, scheme);
    let fz_hi = scalar_flux_z(i, j, k + 1u, nx, ny, nz, h, kappa, scheme);

    let div_f = (fx_hi - fx_lo) + (fy_hi - fy_lo) + (fz_hi - fz_lo);
    buf_out0[c] = tc - ((dt * div_f) / h);
}

// buf_in0=u, buf_in1=v, buf_in2=w, buf_faces=faces, buf_out0=u_next
@compute @workgroup_size(4, 4, 4)
fn cs_advect_u(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nx = params.dims.x;
    let ny = params.dims.y;
    let nz = params.dims.z;
    let i = gid.x;
    let j = gid.y;
    let k = gid.z;
    if (i > nx || j >= ny || k >= nz) {
        return;
    }
    let idx = uidx(i, j, k, nx, ny);
    let ax_c = buf_faces[fidx(i, j, k, nx, ny)].x;
    if (i == 0u || i == nx || ax_c <= 0.0) {
        buf_out0[idx] = 0.0;
        return;
    }

    let h = params.phys0.x;
    let inv_h = 1.0 / h;
    let inv_h2 = inv_h * inv_h;
    let dt = params.phys0.y;
    let nu = params.phys0.z;
    let scheme = params.flags.z;
    let no_slip = (params.flags.w & 1u) != 0u;

    let uc = buf_in0[idx];
    var wall = uc;
    if (no_slip) { wall = -uc; }

    let u_xm = buf_in0[uidx(i - 1u, j, k, nx, ny)];
    let u_xp = buf_in0[uidx(i + 1u, j, k, nx, ny)];
    var u_xm2 = 0.0;
    if (i >= 2u) { u_xm2 = buf_in0[uidx(i - 2u, j, k, nx, ny)]; }
    var u_xp2 = 0.0;
    if ((i + 2u) <= nx) { u_xp2 = buf_in0[uidx(i + 2u, j, k, nx, ny)]; }

    var open_ym = false;
    var u_ym = wall;
    if (j > 0u) {
        if (buf_faces[fidx(i, j - 1u, k, nx, ny)].x > 0.0) {
            open_ym = true;
            u_ym = buf_in0[uidx(i, j - 1u, k, nx, ny)];
        }
    }
    var open_yp = false;
    var u_yp = wall;
    if ((j + 1u) < ny) {
        if (buf_faces[fidx(i, j + 1u, k, nx, ny)].x > 0.0) {
            open_yp = true;
            u_yp = buf_in0[uidx(i, j + 1u, k, nx, ny)];
        }
    }
    var open_ym2 = false;
    var u_ym2 = u_ym;
    if (j >= 2u) {
        if (buf_faces[fidx(i, j - 2u, k, nx, ny)].x > 0.0) {
            open_ym2 = true;
            u_ym2 = buf_in0[uidx(i, j - 2u, k, nx, ny)];
        }
    }
    var open_yp2 = false;
    var u_yp2 = u_yp;
    if ((j + 2u) < ny) {
        if (buf_faces[fidx(i, j + 2u, k, nx, ny)].x > 0.0) {
            open_yp2 = true;
            u_yp2 = buf_in0[uidx(i, j + 2u, k, nx, ny)];
        }
    }

    var open_zm = false;
    var u_zm = wall;
    if (k > 0u) {
        if (buf_faces[fidx(i, j, k - 1u, nx, ny)].x > 0.0) {
            open_zm = true;
            u_zm = buf_in0[uidx(i, j, k - 1u, nx, ny)];
        }
    }
    var open_zp = false;
    var u_zp = wall;
    if ((k + 1u) < nz) {
        if (buf_faces[fidx(i, j, k + 1u, nx, ny)].x > 0.0) {
            open_zp = true;
            u_zp = buf_in0[uidx(i, j, k + 1u, nx, ny)];
        }
    }
    var open_zm2 = false;
    var u_zm2 = u_zm;
    if (k >= 2u) {
        if (buf_faces[fidx(i, j, k - 2u, nx, ny)].x > 0.0) {
            open_zm2 = true;
            u_zm2 = buf_in0[uidx(i, j, k - 2u, nx, ny)];
        }
    }
    var open_zp2 = false;
    var u_zp2 = u_zp;
    if ((k + 2u) < nz) {
        if (buf_faces[fidx(i, j, k + 2u, nx, ny)].x > 0.0) {
            open_zp2 = true;
            u_zp2 = buf_in0[uidx(i, j, k + 2u, nx, ny)];
        }
    }

    let u_cell_l = 0.5 * (u_xm + uc);
    let u_cell_r = 0.5 * (uc + u_xp);
    let open_xm = buf_faces[fidx(i - 1u, j, k, nx, ny)].x > 0.0;
    let open_xp = buf_faces[fidx(i + 1u, j, k, nx, ny)].x > 0.0;
    var open_xm2 = false;
    if (i >= 2u) { open_xm2 = buf_faces[fidx(i - 2u, j, k, nx, ny)].x > 0.0; }
    var open_xp2 = false;
    if ((i + 2u) <= nx) { open_xp2 = buf_faces[fidx(i + 2u, j, k, nx, ny)].x > 0.0; }

    let fx_l = u_cell_l * tvd_face_value(u_xm2, u_xm, uc, u_xp, open_xm2, open_xp, u_cell_l, scheme);
    let fx_r = u_cell_r * tvd_face_value(u_xm, uc, u_xp, u_xp2, open_xm, open_xp2, u_cell_r, scheme);

    var fy_l = 0.0;
    if (open_ym) {
        let ve = 0.5 * (buf_in1[vidx(i - 1u, j, k, nx, ny)] + buf_in1[vidx(i, j, k, nx, ny)]);
        fy_l = ve * tvd_face_value(u_ym2, u_ym, uc, u_yp, open_ym2, open_yp, ve, scheme);
    }
    var fy_r = 0.0;
    if (open_yp) {
        let ve = 0.5 * (buf_in1[vidx(i - 1u, j + 1u, k, nx, ny)] + buf_in1[vidx(i, j + 1u, k, nx, ny)]);
        fy_r = ve * tvd_face_value(u_ym, uc, u_yp, u_yp2, open_ym, open_yp2, ve, scheme);
    }
    var fz_l = 0.0;
    if (open_zm) {
        let we = 0.5 * (buf_in2[widx(i - 1u, j, k, nx, ny)] + buf_in2[widx(i, j, k, nx, ny)]);
        fz_l = we * tvd_face_value(u_zm2, u_zm, uc, u_zp, open_zm2, open_zp, we, scheme);
    }
    var fz_r = 0.0;
    if (open_zp) {
        let we = 0.5 * (buf_in2[widx(i - 1u, j, k + 1u, nx, ny)] + buf_in2[widx(i, j, k + 1u, nx, ny)]);
        fz_r = we * tvd_face_value(u_zm, uc, u_zp, u_zp2, open_zm, open_zp2, we, scheme);
    }

    let adv = ((fx_r - fx_l) + (fy_r - fy_l) + (fz_r - fz_l)) * inv_h;
    let lap = ((u_xm + u_xp + u_ym + u_yp + u_zm + u_zp) - (6.0 * uc)) * inv_h2;
    buf_out0[idx] = uc + (dt * ((nu * lap) - adv));
}

// buf_in0=u, buf_in1=v, buf_in2=w, buf_faces=faces, buf_out0=v_next
@compute @workgroup_size(4, 4, 4)
fn cs_advect_v(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nx = params.dims.x;
    let ny = params.dims.y;
    let nz = params.dims.z;
    let i = gid.x;
    let j = gid.y;
    let k = gid.z;
    if (i >= nx || j > ny || k >= nz) {
        return;
    }
    let idx = vidx(i, j, k, nx, ny);
    let ay_c = buf_faces[fidx(i, j, k, nx, ny)].y;
    if (j == 0u || j == ny || ay_c <= 0.0) {
        buf_out0[idx] = 0.0;
        return;
    }

    let h = params.phys0.x;
    let inv_h = 1.0 / h;
    let inv_h2 = inv_h * inv_h;
    let dt = params.phys0.y;
    let nu = params.phys0.z;
    let scheme = params.flags.z;
    let no_slip = (params.flags.w & 1u) != 0u;

    let vc = buf_in1[idx];
    var wall = vc;
    if (no_slip) { wall = -vc; }

    var open_xm = false;
    var v_xm = wall;
    if (i > 0u) {
        if (buf_faces[fidx(i - 1u, j, k, nx, ny)].y > 0.0) {
            open_xm = true;
            v_xm = buf_in1[vidx(i - 1u, j, k, nx, ny)];
        }
    }
    var open_xp = false;
    var v_xp = wall;
    if ((i + 1u) < nx) {
        if (buf_faces[fidx(i + 1u, j, k, nx, ny)].y > 0.0) {
            open_xp = true;
            v_xp = buf_in1[vidx(i + 1u, j, k, nx, ny)];
        }
    }
    var open_xm2 = false;
    var v_xm2 = v_xm;
    if (i >= 2u) {
        if (buf_faces[fidx(i - 2u, j, k, nx, ny)].y > 0.0) {
            open_xm2 = true;
            v_xm2 = buf_in1[vidx(i - 2u, j, k, nx, ny)];
        }
    }
    var open_xp2 = false;
    var v_xp2 = v_xp;
    if ((i + 2u) < nx) {
        if (buf_faces[fidx(i + 2u, j, k, nx, ny)].y > 0.0) {
            open_xp2 = true;
            v_xp2 = buf_in1[vidx(i + 2u, j, k, nx, ny)];
        }
    }

    let v_ym = buf_in1[vidx(i, j - 1u, k, nx, ny)];
    let v_yp = buf_in1[vidx(i, j + 1u, k, nx, ny)];
    var v_ym2 = 0.0;
    if (j >= 2u) { v_ym2 = buf_in1[vidx(i, j - 2u, k, nx, ny)]; }
    var v_yp2 = 0.0;
    if ((j + 2u) <= ny) { v_yp2 = buf_in1[vidx(i, j + 2u, k, nx, ny)]; }
    let open_ym = buf_faces[fidx(i, j - 1u, k, nx, ny)].y > 0.0;
    let open_yp = buf_faces[fidx(i, j + 1u, k, nx, ny)].y > 0.0;
    var open_ym2 = false;
    if (j >= 2u) { open_ym2 = buf_faces[fidx(i, j - 2u, k, nx, ny)].y > 0.0; }
    var open_yp2 = false;
    if ((j + 2u) <= ny) { open_yp2 = buf_faces[fidx(i, j + 2u, k, nx, ny)].y > 0.0; }

    var open_zm = false;
    var v_zm = wall;
    if (k > 0u) {
        if (buf_faces[fidx(i, j, k - 1u, nx, ny)].y > 0.0) {
            open_zm = true;
            v_zm = buf_in1[vidx(i, j, k - 1u, nx, ny)];
        }
    }
    var open_zp = false;
    var v_zp = wall;
    if ((k + 1u) < nz) {
        if (buf_faces[fidx(i, j, k + 1u, nx, ny)].y > 0.0) {
            open_zp = true;
            v_zp = buf_in1[vidx(i, j, k + 1u, nx, ny)];
        }
    }
    var open_zm2 = false;
    var v_zm2 = v_zm;
    if (k >= 2u) {
        if (buf_faces[fidx(i, j, k - 2u, nx, ny)].y > 0.0) {
            open_zm2 = true;
            v_zm2 = buf_in1[vidx(i, j, k - 2u, nx, ny)];
        }
    }
    var open_zp2 = false;
    var v_zp2 = v_zp;
    if ((k + 2u) < nz) {
        if (buf_faces[fidx(i, j, k + 2u, nx, ny)].y > 0.0) {
            open_zp2 = true;
            v_zp2 = buf_in1[vidx(i, j, k + 2u, nx, ny)];
        }
    }

    var fx_l = 0.0;
    if (open_xm) {
        let ue = 0.5 * (buf_in0[uidx(i, j - 1u, k, nx, ny)] + buf_in0[uidx(i, j, k, nx, ny)]);
        fx_l = ue * tvd_face_value(v_xm2, v_xm, vc, v_xp, open_xm2, open_xp, ue, scheme);
    }
    var fx_r = 0.0;
    if (open_xp) {
        let ue = 0.5 * (buf_in0[uidx(i + 1u, j - 1u, k, nx, ny)] + buf_in0[uidx(i + 1u, j, k, nx, ny)]);
        fx_r = ue * tvd_face_value(v_xm, vc, v_xp, v_xp2, open_xm, open_xp2, ue, scheme);
    }

    let v_cell_l = 0.5 * (v_ym + vc);
    let v_cell_r = 0.5 * (vc + v_yp);
    let fy_l = v_cell_l * tvd_face_value(v_ym2, v_ym, vc, v_yp, open_ym2, open_yp, v_cell_l, scheme);
    let fy_r = v_cell_r * tvd_face_value(v_ym, vc, v_yp, v_yp2, open_ym, open_yp2, v_cell_r, scheme);

    var fz_l = 0.0;
    if (open_zm) {
        let we = 0.5 * (buf_in2[widx(i, j - 1u, k, nx, ny)] + buf_in2[widx(i, j, k, nx, ny)]);
        fz_l = we * tvd_face_value(v_zm2, v_zm, vc, v_zp, open_zm2, open_zp, we, scheme);
    }
    var fz_r = 0.0;
    if (open_zp) {
        let we = 0.5 * (buf_in2[widx(i, j - 1u, k + 1u, nx, ny)] + buf_in2[widx(i, j, k + 1u, nx, ny)]);
        fz_r = we * tvd_face_value(v_zm, vc, v_zp, v_zp2, open_zm, open_zp2, we, scheme);
    }

    let adv = ((fx_r - fx_l) + (fy_r - fy_l) + (fz_r - fz_l)) * inv_h;
    let lap = ((v_xm + v_xp + v_ym + v_yp + v_zm + v_zp) - (6.0 * vc)) * inv_h2;
    buf_out0[idx] = vc + (dt * ((nu * lap) - adv));
}

// buf_in0=u, buf_in1=v, buf_in2=w, buf_in3=theta_next, buf_faces=faces, buf_out0=w_next
@compute @workgroup_size(4, 4, 4)
fn cs_advect_w(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nx = params.dims.x;
    let ny = params.dims.y;
    let nz = params.dims.z;
    let i = gid.x;
    let j = gid.y;
    let k = gid.z;
    if (i >= nx || j >= ny || k > nz) {
        return;
    }
    let idx = widx(i, j, k, nx, ny);
    let az_c = buf_faces[fidx(i, j, k, nx, ny)].z;
    if (k == 0u || k == nz || az_c <= 0.0) {
        buf_out0[idx] = 0.0;
        return;
    }

    let h = params.phys0.x;
    let inv_h = 1.0 / h;
    let inv_h2 = inv_h * inv_h;
    let dt = params.phys0.y;
    let nu = params.phys0.z;
    let g_beta = params.phys1.x;
    let scheme = params.flags.z;
    let no_slip = (params.flags.w & 1u) != 0u;

    let wc = buf_in2[idx];
    var wall = wc;
    if (no_slip) { wall = -wc; }

    var open_xm = false;
    var w_xm = wall;
    if (i > 0u) {
        if (buf_faces[fidx(i - 1u, j, k, nx, ny)].z > 0.0) {
            open_xm = true;
            w_xm = buf_in2[widx(i - 1u, j, k, nx, ny)];
        }
    }
    var open_xp = false;
    var w_xp = wall;
    if ((i + 1u) < nx) {
        if (buf_faces[fidx(i + 1u, j, k, nx, ny)].z > 0.0) {
            open_xp = true;
            w_xp = buf_in2[widx(i + 1u, j, k, nx, ny)];
        }
    }
    var open_xm2 = false;
    var w_xm2 = w_xm;
    if (i >= 2u) {
        if (buf_faces[fidx(i - 2u, j, k, nx, ny)].z > 0.0) {
            open_xm2 = true;
            w_xm2 = buf_in2[widx(i - 2u, j, k, nx, ny)];
        }
    }
    var open_xp2 = false;
    var w_xp2 = w_xp;
    if ((i + 2u) < nx) {
        if (buf_faces[fidx(i + 2u, j, k, nx, ny)].z > 0.0) {
            open_xp2 = true;
            w_xp2 = buf_in2[widx(i + 2u, j, k, nx, ny)];
        }
    }

    var open_ym = false;
    var w_ym = wall;
    if (j > 0u) {
        if (buf_faces[fidx(i, j - 1u, k, nx, ny)].z > 0.0) {
            open_ym = true;
            w_ym = buf_in2[widx(i, j - 1u, k, nx, ny)];
        }
    }
    var open_yp = false;
    var w_yp = wall;
    if ((j + 1u) < ny) {
        if (buf_faces[fidx(i, j + 1u, k, nx, ny)].z > 0.0) {
            open_yp = true;
            w_yp = buf_in2[widx(i, j + 1u, k, nx, ny)];
        }
    }
    var open_ym2 = false;
    var w_ym2 = w_ym;
    if (j >= 2u) {
        if (buf_faces[fidx(i, j - 2u, k, nx, ny)].z > 0.0) {
            open_ym2 = true;
            w_ym2 = buf_in2[widx(i, j - 2u, k, nx, ny)];
        }
    }
    var open_yp2 = false;
    var w_yp2 = w_yp;
    if ((j + 2u) < ny) {
        if (buf_faces[fidx(i, j + 2u, k, nx, ny)].z > 0.0) {
            open_yp2 = true;
            w_yp2 = buf_in2[widx(i, j + 2u, k, nx, ny)];
        }
    }

    let w_zm = buf_in2[widx(i, j, k - 1u, nx, ny)];
    let w_zp = buf_in2[widx(i, j, k + 1u, nx, ny)];
    var w_zm2 = 0.0;
    if (k >= 2u) { w_zm2 = buf_in2[widx(i, j, k - 2u, nx, ny)]; }
    var w_zp2 = 0.0;
    if ((k + 2u) <= nz) { w_zp2 = buf_in2[widx(i, j, k + 2u, nx, ny)]; }
    let open_zm = buf_faces[fidx(i, j, k - 1u, nx, ny)].z > 0.0;
    let open_zp = buf_faces[fidx(i, j, k + 1u, nx, ny)].z > 0.0;
    var open_zm2 = false;
    if (k >= 2u) { open_zm2 = buf_faces[fidx(i, j, k - 2u, nx, ny)].z > 0.0; }
    var open_zp2 = false;
    if ((k + 2u) <= nz) { open_zp2 = buf_faces[fidx(i, j, k + 2u, nx, ny)].z > 0.0; }

    var fx_l = 0.0;
    if (open_xm) {
        let ue = 0.5 * (buf_in0[uidx(i, j, k - 1u, nx, ny)] + buf_in0[uidx(i, j, k, nx, ny)]);
        fx_l = ue * tvd_face_value(w_xm2, w_xm, wc, w_xp, open_xm2, open_xp, ue, scheme);
    }
    var fx_r = 0.0;
    if (open_xp) {
        let ue = 0.5 * (buf_in0[uidx(i + 1u, j, k - 1u, nx, ny)] + buf_in0[uidx(i + 1u, j, k, nx, ny)]);
        fx_r = ue * tvd_face_value(w_xm, wc, w_xp, w_xp2, open_xm, open_xp2, ue, scheme);
    }
    var fy_l = 0.0;
    if (open_ym) {
        let ve = 0.5 * (buf_in1[vidx(i, j, k - 1u, nx, ny)] + buf_in1[vidx(i, j, k, nx, ny)]);
        fy_l = ve * tvd_face_value(w_ym2, w_ym, wc, w_yp, open_ym2, open_yp, ve, scheme);
    }
    var fy_r = 0.0;
    if (open_yp) {
        let ve = 0.5 * (buf_in1[vidx(i, j + 1u, k - 1u, nx, ny)] + buf_in1[vidx(i, j + 1u, k, nx, ny)]);
        fy_r = ve * tvd_face_value(w_ym, wc, w_yp, w_yp2, open_ym, open_yp2, ve, scheme);
    }

    let w_cell_l = 0.5 * (w_zm + wc);
    let w_cell_r = 0.5 * (wc + w_zp);
    let fz_l = w_cell_l * tvd_face_value(w_zm2, w_zm, wc, w_zp, open_zm2, open_zp, w_cell_l, scheme);
    let fz_r = w_cell_r * tvd_face_value(w_zm, wc, w_zp, w_zp2, open_zm, open_zp2, w_cell_r, scheme);

    let adv = ((fx_r - fx_l) + (fy_r - fy_l) + (fz_r - fz_l)) * inv_h;
    let lap = ((w_xm + w_xp + w_ym + w_yp + w_zm + w_zp) - (6.0 * wc)) * inv_h2;
    let theta_face = 0.5 * (buf_in3[cidx(i, j, k - 1u, nx, ny)] + buf_in3[cidx(i, j, k, nx, ny)]);
    let buoy = g_beta * theta_face;
    buf_out0[idx] = wc + (dt * (((nu * lap) - adv) + buoy));
}

// buf_in0=u_star, buf_in1=v_star, buf_in2=w_star, buf_faces=faces_0, buf_out0=rhs_0, buf_out1=p_0
@compute @workgroup_size(4, 4, 4)
fn cs_divergence(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nx = params.dims.x;
    let ny = params.dims.y;
    let nz = params.dims.z;
    let i = gid.x;
    let j = gid.y;
    let k = gid.z;
    if (i >= nx || j >= ny || k >= nz) {
        return;
    }
    let c = cidx(i, j, k, nx, ny);
    buf_out1[c] = 0.0;
    let f_lo = buf_faces[fidx(i, j, k, nx, ny)];
    if (f_lo.w <= 0.0) {
        buf_out0[c] = 0.0;
        return;
    }
    let ax_r = buf_faces[fidx(i + 1u, j, k, nx, ny)].x;
    let ay_r = buf_faces[fidx(i, j + 1u, k, nx, ny)].y;
    let az_r = buf_faces[fidx(i, j, k + 1u, nx, ny)].z;

    let u_lo = buf_in0[uidx(i, j, k, nx, ny)];
    let u_hi = buf_in0[uidx(i + 1u, j, k, nx, ny)];
    let v_lo = buf_in1[vidx(i, j, k, nx, ny)];
    let v_hi = buf_in1[vidx(i, j + 1u, k, nx, ny)];
    let w_lo = buf_in2[widx(i, j, k, nx, ny)];
    let w_hi = buf_in2[widx(i, j, k + 1u, nx, ny)];

    let h = params.phys0.x;
    let dt = params.phys0.y;
    let div_u = (((ax_r * u_hi) - (f_lo.x * u_lo)) + ((ay_r * v_hi) - (f_lo.y * v_lo)) + ((az_r * w_hi) - (f_lo.z * w_lo))) / h;
    buf_out0[c] = (-(h * h) / dt) * div_u;
}

// buf_in0=rhs_l, buf_faces=faces_l, buf_out0=p_l (in/out)
@compute @workgroup_size(4, 4, 4)
fn cs_rb_smooth(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nx = params.dims.x;
    let ny = params.dims.y;
    let nz = params.dims.z;
    let color = params.dims.w;
    let i = gid.x;
    let j = gid.y;
    let k = gid.z;
    if (i >= nx || j >= ny || k >= nz) {
        return;
    }
    let parity = (i + j + k) & 1u;
    if (parity != color) {
        return;
    }
    let c = cidx(i, j, k, nx, ny);
    let f_lo = buf_faces[fidx(i, j, k, nx, ny)];
    if (f_lo.w <= 0.0) {
        buf_out0[c] = 0.0;
        return;
    }
    let ax_l = f_lo.x;
    let ax_r = buf_faces[fidx(i + 1u, j, k, nx, ny)].x;
    let ay_l = f_lo.y;
    let ay_r = buf_faces[fidx(i, j + 1u, k, nx, ny)].y;
    let az_l = f_lo.z;
    let az_r = buf_faces[fidx(i, j, k + 1u, nx, ny)].z;

    let h_l = params.phys0.x;
    let lambda = params.phys1.y;
    let omega = params.phys1.z;
    let helm = (-lambda) * h_l * h_l;
    let diag = ax_l + ax_r + ay_l + ay_r + az_l + az_r + helm;
    if (diag <= EPS_DIAG) {
        return;
    }
    var sum_nb = 0.0;
    if (i > 0u && ax_l > 0.0) { sum_nb += ax_l * buf_out0[cidx(i - 1u, j, k, nx, ny)]; }
    if ((i + 1u) < nx && ax_r > 0.0) { sum_nb += ax_r * buf_out0[cidx(i + 1u, j, k, nx, ny)]; }
    if (j > 0u && ay_l > 0.0) { sum_nb += ay_l * buf_out0[cidx(i, j - 1u, k, nx, ny)]; }
    if ((j + 1u) < ny && ay_r > 0.0) { sum_nb += ay_r * buf_out0[cidx(i, j + 1u, k, nx, ny)]; }
    if (k > 0u && az_l > 0.0) { sum_nb += az_l * buf_out0[cidx(i, j, k - 1u, nx, ny)]; }
    if ((k + 1u) < nz && az_r > 0.0) { sum_nb += az_r * buf_out0[cidx(i, j, k + 1u, nx, ny)]; }

    let gs = (buf_in0[c] + sum_nb) / diag;
    let pc = buf_out0[c];
    buf_out0[c] = pc + (omega * (gs - pc));
}

// buf_in0=p_fine, buf_in1=rhs_fine, buf_faces=faces_fine, buf_out0=rhs_coarse, buf_out1=p_coarse
@compute @workgroup_size(4, 4, 4)
fn cs_restrict_residual(@builtin(global_invocation_id) gid: vec3<u32>) {
    let fnx = params.dims.x;
    let fny = params.dims.y;
    let fnz = params.dims.z;
    let cnx = params.cdims.x;
    let cny = params.cdims.y;
    let cnz = params.cdims.z;
    let sx = params.cdims.w;
    let sy = params.flags.x;
    let sz = params.flags.y;

    let ic = gid.x;
    let jc = gid.y;
    let kc = gid.z;
    if (ic >= cnx || jc >= cny || kc >= cnz) {
        return;
    }
    let cc = cidx(ic, jc, kc, cnx, cny);
    buf_out1[cc] = 0.0;

    let h_f = params.phys0.x;
    let lambda = params.phys1.y;
    let scale = params.phys1.w;
    let helm = (-lambda) * h_f * h_f;

    var any_fluid = false;
    var sum_r = 0.0;
    for (var dz: u32 = 0u; dz < sz; dz += 1u) {
        for (var dy: u32 = 0u; dy < sy; dy += 1u) {
            for (var dx: u32 = 0u; dx < sx; dx += 1u) {
                let fi = (ic * sx) + dx;
                let fj = (jc * sy) + dy;
                let fk = (kc * sz) + dz;
                let fc = cidx(fi, fj, fk, fnx, fny);
                let f_lo = buf_faces[fidx(fi, fj, fk, fnx, fny)];
                if (f_lo.w <= 0.0) {
                    continue;
                }
                any_fluid = true;
                let ax_l = f_lo.x;
                let ax_r = buf_faces[fidx(fi + 1u, fj, fk, fnx, fny)].x;
                let ay_l = f_lo.y;
                let ay_r = buf_faces[fidx(fi, fj + 1u, fk, fnx, fny)].y;
                let az_l = f_lo.z;
                let az_r = buf_faces[fidx(fi, fj, fk + 1u, fnx, fny)].z;

                let diag = ax_l + ax_r + ay_l + ay_r + az_l + az_r + helm;
                var sum_nb = 0.0;
                if (fi > 0u && ax_l > 0.0) { sum_nb += ax_l * buf_in0[cidx(fi - 1u, fj, fk, fnx, fny)]; }
                if ((fi + 1u) < fnx && ax_r > 0.0) { sum_nb += ax_r * buf_in0[cidx(fi + 1u, fj, fk, fnx, fny)]; }
                if (fj > 0u && ay_l > 0.0) { sum_nb += ay_l * buf_in0[cidx(fi, fj - 1u, fk, fnx, fny)]; }
                if ((fj + 1u) < fny && ay_r > 0.0) { sum_nb += ay_r * buf_in0[cidx(fi, fj + 1u, fk, fnx, fny)]; }
                if (fk > 0u && az_l > 0.0) { sum_nb += az_l * buf_in0[cidx(fi, fj, fk - 1u, fnx, fny)]; }
                if ((fk + 1u) < fnz && az_r > 0.0) { sum_nb += az_r * buf_in0[cidx(fi, fj, fk + 1u, fnx, fny)]; }

                let res = buf_in1[fc] - ((diag * buf_in0[fc]) - sum_nb);
                sum_r += res;
            }
        }
    }
    if (any_fluid) {
        buf_out0[cc] = sum_r * scale;
    } else {
        buf_out0[cc] = 0.0;
    }
}

// buf_in0=p_coarse, buf_faces=faces_fine, buf_out0=p_fine (in/out)
@compute @workgroup_size(4, 4, 4)
fn cs_prolongate_add(@builtin(global_invocation_id) gid: vec3<u32>) {
    let fnx = params.dims.x;
    let fny = params.dims.y;
    let fnz = params.dims.z;
    let cnx = params.cdims.x;
    let cny = params.cdims.y;
    let sx = params.cdims.w;
    let sy = params.flags.x;
    let sz = params.flags.y;

    let fi = gid.x;
    let fj = gid.y;
    let fk = gid.z;
    if (fi >= fnx || fj >= fny || fk >= fnz) {
        return;
    }
    let fc = cidx(fi, fj, fk, fnx, fny);
    if (buf_faces[fidx(fi, fj, fk, fnx, fny)].w <= 0.0) {
        return;
    }
    let ic = fi / sx;
    let jc = fj / sy;
    let kc = fk / sz;
    buf_out0[fc] += buf_in0[cidx(ic, jc, kc, cnx, cny)];
}

// buf_in0=p_0, buf_faces=faces_0, buf_out0=u (in/out)
@compute @workgroup_size(4, 4, 4)
fn cs_project_u(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nx = params.dims.x;
    let ny = params.dims.y;
    let nz = params.dims.z;
    let i = gid.x;
    let j = gid.y;
    let k = gid.z;
    if (i > nx || j >= ny || k >= nz) {
        return;
    }
    let idx = uidx(i, j, k, nx, ny);
    let a = buf_faces[fidx(i, j, k, nx, ny)].x;
    if (i > 0u && i < nx && a > 0.0) {
        let dt_over_h = params.phys0.y / params.phys0.x;
        let dp = buf_in0[cidx(i, j, k, nx, ny)] - buf_in0[cidx(i - 1u, j, k, nx, ny)];
        buf_out0[idx] -= dt_over_h * dp;
    } else {
        buf_out0[idx] = 0.0;
    }
}

// buf_in0=p_0, buf_faces=faces_0, buf_out0=v (in/out)
@compute @workgroup_size(4, 4, 4)
fn cs_project_v(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nx = params.dims.x;
    let ny = params.dims.y;
    let nz = params.dims.z;
    let i = gid.x;
    let j = gid.y;
    let k = gid.z;
    if (i >= nx || j > ny || k >= nz) {
        return;
    }
    let idx = vidx(i, j, k, nx, ny);
    let a = buf_faces[fidx(i, j, k, nx, ny)].y;
    if (j > 0u && j < ny && a > 0.0) {
        let dt_over_h = params.phys0.y / params.phys0.x;
        let dp = buf_in0[cidx(i, j, k, nx, ny)] - buf_in0[cidx(i, j - 1u, k, nx, ny)];
        buf_out0[idx] -= dt_over_h * dp;
    } else {
        buf_out0[idx] = 0.0;
    }
}

// buf_in0=p_0, buf_faces=faces_0, buf_out0=w (in/out)
@compute @workgroup_size(4, 4, 4)
fn cs_project_w(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nx = params.dims.x;
    let ny = params.dims.y;
    let nz = params.dims.z;
    let i = gid.x;
    let j = gid.y;
    let k = gid.z;
    if (i >= nx || j >= ny || k > nz) {
        return;
    }
    let idx = widx(i, j, k, nx, ny);
    let a = buf_faces[fidx(i, j, k, nx, ny)].z;
    if (k > 0u && k < nz && a > 0.0) {
        let dt_over_h = params.phys0.y / params.phys0.x;
        let dp = buf_in0[cidx(i, j, k, nx, ny)] - buf_in0[cidx(i, j, k - 1u, nx, ny)];
        buf_out0[idx] -= dt_over_h * dp;
    } else {
        buf_out0[idx] = 0.0;
    }
}
