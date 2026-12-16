// Cavendish S21 / TASK-S21-35: Clouds C2 — 2-level hierarchical voxel DDA volumetric multi-type
// clouds coupled to `WindField` and Hillaire (2020) atmosphere LUTs (`docs/research/atmosphere.md`
// §6.1).
//
// Concatenated after `tone.wgsl` (`hdr_cap_rgb`), `aerial.wgsl` (`aerial_is_on`,
// `aerial_transmittance`, `aerial_inscatter`), and `clouds_density.wgsl` (`CloudC2Uniform`,
// `@group(0)` bindings `0..3`, `c2_sample_cheap`, `c2_sample_full`).
//
// Half-resolution render pass (`ceil(width / 2) x ceil(height / 2)` `Rgba16Float`):
//   - `@group(0)`: `CloudC2Uniform`, `128^3` shape noise, `32^3` erosion noise, `256^2` weather map.
//   - `@group(1)`: `resolved_depth` (`R32Float`, conservative Reversed-Z).
//   - `@group(2)`: `aerial` (`AerialUniform`, `aerial_lut` 3D froxel texture).

const C2_MAX_DIST_M: f32 = 45000.0;
const C2_MACRO_CELLS: f32 = 4.0;

@group(1) @binding(0) var c2_resolved_depth: texture_2d<f32>;

@vertex
fn vs_clouds_march(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((vertex << 1u) & 2u), f32(vertex & 2u));
    return vec4<f32>(uv * 2.0 - vec2<f32>(1.0), 0.0, 1.0);
}

fn c2_hg(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let mu = clamp(cos_theta, -1.0, 1.0);
    let denom = max(1.0 + g2 - 2.0 * g * mu, 1.0e-5);
    return (1.0 - g2) / (4.0 * C2_PI * denom * sqrt(denom));
}

fn c2_dual_lobe_hg(cos_theta: f32, g0: f32, g1: f32, w: f32) -> f32 {
    let wt = clamp(w, 0.0, 1.0);
    return (1.0 - wt) * c2_hg(cos_theta, g0) + wt * c2_hg(cos_theta, g1);
}

fn c2_analytic_step(scatter_source: f32, sigma_t: f32, ds: f32) -> f32 {
    if ds <= 0.0 || scatter_source <= 0.0 {
        return 0.0;
    }
    let tau = sigma_t * ds;
    if tau < 1.0e-4 {
        return scatter_source * ds * (1.0 - 0.5 * tau);
    }
    return scatter_source * (1.0 - exp(-tau)) / sigma_t;
}

fn c2_beer_powder(tau_sun: f32, cos_theta: f32, strength: f32) -> f32 {
    let k = clamp(strength, 0.0, 0.9);
    let back_weight = 0.5 + 0.5 * (1.0 - clamp(cos_theta, -1.0, 1.0));
    return clamp(1.0 - k * exp(-2.0 * max(tau_sun, 0.0)) * back_weight, 0.05, 1.0);
}

fn c2_cone_light_optical_depth(pos_uvz: vec3<f32>) -> f32 {
    let sun_u = c2.sun_albedo.x * c2.basis_orig.x + c2.sun_albedo.y * c2.basis_orig.y;
    let sun_v = -c2.sun_albedo.x * c2.basis_orig.y + c2.sun_albedo.y * c2.basis_orig.x;
    let sun_uvz = vec3<f32>(sun_u, sun_v, c2.sun_albedo.z);
    let step_base = max(c2.pitch_dom.x, c2.pitch_dom.z);

    let offsets = array<vec3<f32>, 6>(
        vec3<f32>(0.0, 0.0, 0.0),
        vec3<f32>(0.35, 0.0, 0.15),
        vec3<f32>(-0.25, 0.30, 0.10),
        vec3<f32>(-0.20, -0.32, 0.20),
        vec3<f32>(0.25, -0.25, -0.15),
        vec3<f32>(0.05, 0.05, 0.0),
    );
    let mults = array<f32, 6>(0.6, 1.3, 2.2, 3.3, 4.6, 10.5);
    let ds_mults = array<f32, 6>(0.8, 0.7, 0.9, 1.1, 1.3, 3.0);

    var tau = 0.0;
    for (var m = 0u; m < 6u; m = m + 1u) {
        let dist = mults[m] * step_base;
        let cone_r = select(0.10, 0.28, m < 5u) * dist;
        let p = pos_uvz + sun_uvz * dist + offsets[m] * cone_r;
        let y_norm = (p.z - c2.shell.x) / c2.shell.y;
        if y_norm > 0.0 && y_norm < 1.0 {
            let d_cheap = c2_sample_cheap(p, y_norm);
            tau = tau + d_cheap * c2.shear_ext.w * 0.75 * (step_base * ds_mults[m]);
        }
    }
    return tau;
}

fn c2_hit_sphere(r0: f32, h0: f32, ground_r: f32, b: f32, h_shell: f32) -> vec3<f32> {
    let r_s = ground_r + h_shell;
    let c_term = (h0 - h_shell) * (r0 + r_s);
    let disc = b * b - c_term;
    if disc < 0.0 {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let s = sqrt(disc);
    if c_term < 0.0 {
        let t_neg = select(c_term / (s - b), -b - s, b >= 0.0);
        let t_far = select(-b + s, (-c_term) / (s + b), b >= 0.0);
        return vec3<f32>(t_neg, t_far, 1.0);
    }
    let t0 = select(c_term / (s - b), -b - s, b >= 0.0);
    let t1 = select(-b + s, (-c_term) / (s + b), b >= 0.0);
    return vec3<f32>(min(t0, t1), max(t0, t1), 1.0);
}

fn c2_intersect_shell(h0_in: f32, rd_z: f32, max_t: f32) -> vec3<f32> {
    let z_base = c2.shell.x;
    let z_top = z_base + c2.shell.y;
    if z_top <= z_base || max_t <= 0.0 {
        return vec3<f32>(0.0);
    }
    let ground_r = c2.shell.z;
    let h0 = max(h0_in, 0.0);
    let r0 = ground_r + h0;
    let b = r0 * rd_z;

    let hb = c2_hit_sphere(r0, h0, ground_r, b, z_base);
    let ht = c2_hit_sphere(r0, h0, ground_r, b, z_top);
    if h0 < z_base {
        if hb.z < 0.5 || ht.z < 0.5 {
            return vec3<f32>(0.0);
        }
        let enter = max(hb.y, 0.0);
        let exit = min(ht.y, max_t);
        if exit > enter {
            return vec3<f32>(enter, exit, 1.0);
        }
        return vec3<f32>(0.0);
    }
    if h0 <= z_top {
        if ht.z < 0.5 {
            return vec3<f32>(0.0);
        }
        var exit = min(ht.y, max_t);
        if hb.z > 0.5 && hb.x > 0.0 {
            exit = min(exit, hb.x);
        }
        if exit > 0.0 {
            return vec3<f32>(0.0, exit, 1.0);
        }
        return vec3<f32>(0.0);
    }
    if ht.z < 0.5 {
        return vec3<f32>(0.0);
    }
    let enter = max(ht.x, 0.0);
    var exit = min(ht.y, max_t);
    if hb.z > 0.5 && hb.x > enter {
        exit = min(exit, hb.x);
    }
    if exit > enter {
        return vec3<f32>(enter, exit, 1.0);
    }
    return vec3<f32>(0.0);
}

@fragment
fn fs_clouds_march(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
    if (c2.counts.y & 1u) == 0u {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let hx = i32(clip.x);
    let hy = i32(clip.y);
    let full_max = vec2<i32>(i32(c2.dims.x) - 1, i32(c2.dims.y) - 1);
    let base_px = vec2<i32>(hx * 2, hy * 2);
    let d00 = textureLoad(c2_resolved_depth, clamp(base_px, vec2<i32>(0), full_max), 0).r;
    let d10 = textureLoad(c2_resolved_depth, clamp(base_px + vec2<i32>(1, 0), vec2<i32>(0), full_max), 0).r;
    let d01 = textureLoad(c2_resolved_depth, clamp(base_px + vec2<i32>(0, 1), vec2<i32>(0), full_max), 0).r;
    let d11 = textureLoad(c2_resolved_depth, clamp(base_px + vec2<i32>(1, 1), vec2<i32>(0), full_max), 0).r;
    let d_min = min(min(d00, d10), min(d01, d11));

    let u_px = (f32(hx) + 0.5) * c2.cam_forward.w;
    let v_px = (f32(hy) + 0.5) * c2.cam_right.w;
    let sx = 2.0 * u_px - 1.0;
    let sy = 1.0 - 2.0 * v_px;

    let near = c2.cam_up.w;
    // `c2.basis_orig.zw` (`origin_wrapped_uv`) and `c2.shell.w` (`observer_height_m`) already
    // include `camera.origin + camera.eye`; keep `ro_rel = 0` in perspective and only add the
    // camera-relative ortho pixel offset in orthographic mode.
    var ro_rel = vec3<f32>(0.0);
    var rd = c2.cam_forward.xyz;
    var t_scene = C2_MAX_DIST_M;
    if near > 0.0 {
        let raw_dir = c2.cam_forward.xyz + sx * c2.cam_right.xyz + sy * c2.cam_up.xyz;
        let raw_len = length(raw_dir);
        if raw_len > 1.0e-12 {
            rd = raw_dir / raw_len;
        }
        if d_min > 0.0 {
            t_scene = min((near / d_min) * raw_len, C2_MAX_DIST_M);
        }
    } else {
        let far = c2.eye_far.w;
        ro_rel = sx * c2.ortho_right.xyz * c2.ortho_right.w
            + sy * c2.ortho_up.xyz * c2.ortho_up.w;
        if d_min > 0.0 {
            t_scene = clamp(far * (1.0 - 2.0 * d_min), 0.0, C2_MAX_DIST_M);
        }
    }

    let h0_ray = max(c2.shell.w + ro_rel.z, 0.0);
    let hit = c2_intersect_shell(h0_ray, rd.z, t_scene);
    if hit.z < 0.5 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let t_enter = hit.x;
    let t_exit = hit.y;

    let bu = c2.basis_orig.xy;
    let bv = vec2<f32>(-bu.y, bu.x);
    let ro_u = ro_rel.x * bu.x + ro_rel.y * bu.y + c2.basis_orig.z;
    let ro_v = ro_rel.x * bv.x + ro_rel.y * bv.y + c2.basis_orig.w;
    let ro_z = c2.shell.w + ro_rel.z;
    let rd_u = rd.x * bu.x + rd.y * bu.y;
    let rd_v = rd.x * bv.x + rd.y * bv.y;
    let rd_z = rd.z;

    let du = c2.pitch_dom.x;
    let dv = c2.pitch_dom.y;
    let dz = c2.pitch_dom.z;
    let m_du = du * C2_MACRO_CELLS;
    let m_dv = dv * C2_MACRO_CELLS;
    let m_dz = dz * C2_MACRO_CELLS;

    let inv_du = select(select(-1.0e7, 1.0e7, rd_u >= 0.0), 1.0 / rd_u, abs(rd_u) > 1.0e-7);
    let inv_dv = select(select(-1.0e7, 1.0e7, rd_v >= 0.0), 1.0 / rd_v, abs(rd_v) > 1.0e-7);
    let inv_dz = select(select(-1.0e7, 1.0e7, rd_z >= 0.0), 1.0 / rd_z, abs(rd_z) > 1.0e-7);
    let step_u = select(-1, 1, rd_u >= 0.0);
    let step_v = select(-1, 1, rd_v >= 0.0);
    let step_z = select(-1, 1, rd_z >= 0.0);

    let cos_theta = clamp(dot(rd, c2.sun_albedo.xyz), -1.0, 1.0);
    let w_a = c2.sky_top.w;
    let w_b = c2.sky_bot.w;
    let w_c = c2.phase_wren.w;
    let b_pow = vec3<f32>(1.0, w_b, w_b * w_b);
    let a_pow = vec3<f32>(1.0, w_a, w_a * w_a);
    let p0 = c2_dual_lobe_hg(cos_theta, c2.phase_wren.x, c2.phase_wren.y, c2.phase_wren.z);
    let p1 = c2_dual_lobe_hg(cos_theta, c2.phase_wren.x * w_c, c2.phase_wren.y * w_c, c2.phase_wren.z);
    let p2 = c2_dual_lobe_hg(cos_theta, c2.phase_wren.x * w_c * w_c, c2.phase_wren.y * w_c * w_c, c2.phase_wren.z);
    let phase_oct = vec3<f32>(p0, p1, p2);

    var l_acc = vec3<f32>(0.0);
    var t_beam = 1.0;
    var t_oct = vec3<f32>(1.0);
    var depth_sum = 0.0;

    let eps_t = 1.0e-3;
    let start_p = vec3<f32>(
        ro_u + (t_enter + eps_t) * rd_u,
        ro_v + (t_enter + eps_t) * rd_v,
        ro_z + (t_enter + eps_t) * rd_z,
    );
    var mu = i32(floor(start_p.x / m_du));
    var mv = i32(floor(start_p.y / m_dv));
    var mz = i32(floor(start_p.z / m_dz));

    var m_tmax_u = (f32(mu + select(0, 1, step_u > 0)) * m_du - ro_u) * inv_du;
    var m_tmax_v = (f32(mv + select(0, 1, step_v > 0)) * m_dv - ro_v) * inv_dv;
    var m_tmax_z = (f32(mz + select(0, 1, step_z > 0)) * m_dz - ro_z) * inv_dz;
    let m_tdelta_u = abs(m_du * inv_du);
    let m_tdelta_v = abs(m_dv * inv_dv);
    let m_tdelta_z = abs(m_dz * inv_dz);

    var t_curr = t_enter;
    var fine_steps = 0u;
    var macro_steps = 0u;
    let max_fine = c2.counts.z;
    let ground_r = c2.shell.z;
    let omega_0 = c2.sun_albedo.w;
    let ext_ref = max(c2.shear_ext.w, 1.0e-4);

    while t_curr < t_exit && t_beam > 0.005 && fine_steps < max_fine && macro_steps < 64u {
        macro_steps = macro_steps + 1u;
        let t_macro_next = min(min(m_tmax_u, m_tmax_v), min(m_tmax_z, t_exit));
        let mc_u = (f32(mu) + 0.5) * m_du;
        let mc_v = (f32(mv) + 0.5) * m_dv;
        let mc_z = (f32(mz) + 0.5) * m_dz;
        let drop = (t_curr * t_curr) / (2.0 * ground_r);
        let y_mid = ((mc_z - drop) - c2.shell.x) / c2.shell.y;

        let w0 = c2_sample_weather_256(mc_u, mc_v).x;
        let w1 = c2_sample_weather_256(mc_u - 0.4 * m_du, mc_v).x;
        let w2 = c2_sample_weather_256(mc_u + 0.4 * m_du, mc_v).x;
        let w3 = c2_sample_weather_256(mc_u, mc_v - 0.4 * m_dv).x;
        let w4 = c2_sample_weather_256(mc_u, mc_v + 0.4 * m_dv).x;
        let cov_macro = max(max(w0, max(w1, w2)), max(w3, w4));
        let anvil_maybe = c2.counts.x == 5u && y_mid > 0.65;

        if (cov_macro > 0.0 || anvil_maybe) && t_macro_next > t_curr {
            let fp = vec3<f32>(
                ro_u + (t_curr + eps_t) * rd_u,
                ro_v + (t_curr + eps_t) * rd_v,
                ro_z + (t_curr + eps_t) * rd_z,
            );
            var iu = i32(floor(fp.x / du));
            var iv = i32(floor(fp.y / dv));
            var iz = i32(floor(fp.z / dz));
            var f_tmax_u = (f32(iu + select(0, 1, step_u > 0)) * du - ro_u) * inv_du;
            var f_tmax_v = (f32(iv + select(0, 1, step_v > 0)) * dv - ro_v) * inv_dv;
            var f_tmax_z = (f32(iz + select(0, 1, step_z > 0)) * dz - ro_z) * inv_dz;
            let f_tdelta_u = abs(du * inv_du);
            let f_tdelta_v = abs(dv * inv_dv);
            let f_tdelta_z = abs(dz * inv_dz);

            var ft = t_curr;
            var last_face = vec3<f32>(0.0, 0.0, select(1.0, -1.0, rd_z >= 0.0));
            while ft < t_macro_next && t_beam > 0.005 && fine_steps < max_fine {
                fine_steps = fine_steps + 1u;
                let ft_next = min(min(f_tmax_u, f_tmax_v), min(f_tmax_z, t_macro_next));
                let ds = max(ft_next - ft, 0.0);
                if ds > 1.0e-4 {
                    let cu = (f32(iu) + 0.5) * du;
                    let cv = (f32(iv) + 0.5) * dv;
                    let cz = (f32(iz) + 0.5) * dz;
                    let t_mid = 0.5 * (ft + ft_next);
                    let h_drop = (t_mid * t_mid) / (2.0 * ground_r);
                    let cell_pos = vec3<f32>(cu, cv, cz - h_drop);
                    let y_norm = (cell_pos.z - c2.shell.x) / c2.shell.y;
                    let cheap = c2_sample_cheap(cell_pos, y_norm);
                    if cheap > 0.0 {
                        let sigma_t = c2_sample_full(cell_pos, y_norm, cheap);
                        if sigma_t > 1.0e-5 {
                            let tau_sun = c2_cone_light_optical_depth(cell_pos);
                            let powder = c2_beer_powder(tau_sun, cos_theta, c2.sun_irrad.w);
                            let tr_beam = exp(-sigma_t * ds);
                            let w_step = t_beam * (1.0 - tr_beam);
                            depth_sum = depth_sum + w_step * t_mid;

                            // Voxel-face shading, 6-neighbour face AO, and subtle UV edge bevel.
                            let n_world = vec3<f32>(
                                last_face.x * bu.x + last_face.y * bv.x,
                                last_face.x * bu.y + last_face.y * bv.y,
                                last_face.z,
                            );
                            let alpha_face = clamp(sigma_t / ext_ref, 0.0, 1.0);
                            let sun_face = 0.85 + 0.30 * max(dot(n_world, c2.sun_albedo.xyz), -0.5);

                            var bevel_ao = 1.0;
                            if alpha_face > 0.25 {
                                let hit_p = vec3<f32>(
                                    ro_u + ft * rd_u,
                                    ro_v + ft * rd_v,
                                    ro_z + ft * rd_z,
                                );
                                let fuv = vec3<f32>(
                                    fract(hit_p.x / du),
                                    fract(hit_p.y / dv),
                                    fract(hit_p.z / dz),
                                );
                                var edge = 0.5;
                                if abs(last_face.x) > 0.5 {
                                    edge = min(min(fuv.y, 1.0 - fuv.y), min(fuv.z, 1.0 - fuv.z));
                                } else if abs(last_face.y) > 0.5 {
                                    edge = min(min(fuv.x, 1.0 - fuv.x), min(fuv.z, 1.0 - fuv.z));
                                } else {
                                    edge = min(min(fuv.x, 1.0 - fuv.x), min(fuv.y, 1.0 - fuv.y));
                                }
                                let bevel = 0.90 + 0.10 * smoothstep(0.0, 0.08, edge);
                                let up_n = c2_sample_cheap(cell_pos + vec3<f32>(0.0, 0.0, dz), y_norm + dz / c2.shell.y);
                                let occ = clamp(1.0 - 0.18 * up_n, 0.78, 1.0);
                                bevel_ao = mix(1.0, bevel * occ, alpha_face);
                            }
                            let face_mod = (1.0 + (sun_face - 1.0) * 0.45 * alpha_face) * bevel_ao;

                            let n_oct = min(c2.counts.w, 3u);
                            for (var oct = 0u; oct < n_oct; oct = oct + 1u) {
                                let sigma_n = sigma_t * b_pow[oct];
                                let tr_n = exp(-sigma_n * ds);
                                let factor = a_pow[oct]
                                    * omega_0
                                    * sigma_t
                                    * phase_oct[oct]
                                    * exp(-b_pow[oct] * tau_sun)
                                    * powder
                                    * face_mod;
                                let step_int = c2_analytic_step(factor, sigma_n, ds);
                                l_acc = l_acc + c2.sun_irrad.xyz * (t_oct[oct] * step_int);
                                t_oct[oct] = t_oct[oct] * tr_n;
                            }

                            let amb_step = c2_analytic_step(omega_0 * sigma_t * face_mod, sigma_t, ds);
                            let up_mix = (0.35 + 0.65 * y_norm) * (0.85 + 0.15 * n_world.z);
                            let amb = mix(c2.sky_bot.xyz, c2.sky_top.xyz, up_mix);
                            l_acc = l_acc + amb * (t_beam * amb_step);
                            t_beam = t_beam * tr_beam;
                        }
                    }
                }

                ft = ft_next;
                if f_tmax_u <= f_tmax_v && f_tmax_u <= f_tmax_z {
                    iu = iu + step_u;
                    f_tmax_u = f_tmax_u + f_tdelta_u;
                    last_face = vec3<f32>(-f32(step_u), 0.0, 0.0);
                } else if f_tmax_v <= f_tmax_z {
                    iv = iv + step_v;
                    f_tmax_v = f_tmax_v + f_tdelta_v;
                    last_face = vec3<f32>(0.0, -f32(step_v), 0.0);
                } else {
                    iz = iz + step_z;
                    f_tmax_z = f_tmax_z + f_tdelta_z;
                    last_face = vec3<f32>(0.0, 0.0, -f32(step_z));
                }
            }
        }

        t_curr = t_macro_next;
        if m_tmax_u <= m_tmax_v && m_tmax_u <= m_tmax_z {
            mu = mu + step_u;
            m_tmax_u = m_tmax_u + m_tdelta_u;
        } else if m_tmax_v <= m_tmax_z {
            mv = mv + step_v;
            m_tmax_v = m_tmax_v + m_tdelta_v;
        } else {
            mz = mz + step_z;
            m_tmax_z = m_tmax_z + m_tdelta_z;
        }
    }

    var l_out = l_acc;
    let disable_aerial = (c2.counts.y & 4u) != 0u;
    if aerial_is_on() && !disable_aerial && t_beam < 0.9999 {
        let d_cloud = depth_sum / max(1.0 - t_beam, 1.0e-5);
        let t_air = aerial_transmittance(rd.z, d_cloud);
        var u_air = u_px;
        if aerial.extra.y >= 0.5 {
            u_air = 1.0 - u_air;
        }
        let l_air = aerial_inscatter(u_air, v_px, d_cloud);
        l_out = l_out * t_air + l_air * (1.0 - t_beam);
    }

    return vec4<f32>(hdr_cap_rgb(max(l_out, vec3<f32>(0.0))), clamp(t_beam, 0.0, 1.0));
}
