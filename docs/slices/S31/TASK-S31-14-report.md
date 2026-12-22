# TASK-S31-14: Aeroacoustic sources from resolved flow (`SA-14`)

Branch `task/TASK-S31-14`. Brief: `plan/tasks.yaml` TASK-S31-14; `docs/research/audio.md` §§4.1, 4.4,
5.2, 6.2 (`SA-14`), 9, 10.

## 1. Pre-Registration (written and committed before any code edit)

`git log -- docs/slices/S31/TASK-S31-14-report.md` shows this section committed on
`task/TASK-S31-14` as its very first commit, before any Rust source, configuration, scene, or
other documentation file was created or modified. No equation, literature constant, tolerance, or
control criterion below is moved after measuring.

### 1.1 Equations and published literature constants

All models take resolved flow state (`WindField` / `AnalyticWind`, `cav_core::fluid::MacGrid<T>`,
`MediumClipmap`, or explicit flow parameters) — never a Lighthill volume integral over resolved
quadrupoles (`docs/research/audio.md` §5.2) — and feed Cavendish's shared `SoundSource`
(`ear_power_watts` `[W; 8]`, `infra_power_watts` `[W; 9]`, `Directivity`, `GainLaw`, pure
sample-indexed `Generator`) using only bit-exact portable arithmetic (`+`, `-`, `*`, `/`, `sqrt`,
`cav_core::trig`, `cav_core::portable`, `cav_core::acoustics::portable_log10`).

1. **Aeolian tones (cylinders, wires, and struts in crossflow — Curle 1955; Phillips 1956; Etkin,
   Korbacher & Keefe 1957; Williamson 1996; Norberg 2003):**
   - For cylinder diameter $d > 0$ ($\mathrm{m}$), span $L > 0$ ($\mathrm{m}$), span unit axis
     $\hat{\mathbf{e}}$, and local resolved flow velocity $\mathbf{u}$ ($\mathrm{m/s}$):
     $$\mathbf{u}_\perp = \mathbf{u} - (\mathbf{u} \cdot \hat{\mathbf{e}})\,\hat{\mathbf{e}}, \qquad U_\perp = \|\mathbf{u}_\perp\|$$
   - Strouhal vortex-shedding frequency:
     $$f = \mathrm{St}\,\frac{U_\perp}{d}, \qquad \mathrm{St} = 0.20$$
     (subcritical circular-cylinder regime $300 \lesssim \mathrm{Re} \lesssim 10^5$, Williamson
     1996 *Annu. Rev. Fluid Mech.* 28:477–539 / Roshko 1954 NACA Rep. 1191).
   - Curle / Phillips compact dipole radiated acoustic power ($U_\perp^6$ scaling):
     $$W_{\text{Aeolian}} = \frac{\pi\,\mathrm{St}^2\,C_{L,\text{rms}}^2}{12}\,\frac{\rho_0\,U_\perp^6}{c_0^3}\,L_{\text{eff}}^2, \qquad L_{\text{eff}}^2 = L \cdot \min(L, k_c d)$$
     with published subcritical cylinder constants $C_{L,\text{rms}} = 0.40$ (Norberg 2003 /
     Etkin et al. 1957), spanwise correlation factor $k_c = 4.0$ ($\ell_c = 4d$), standard dry-air
     density $\rho_0 = 1.204\,\mathrm{kg/m^3}$ and sound speed $c_0 = 343.2\,\mathrm{m/s}$ (or
     local medium state).
   - Dipole directivity axis perpendicular to both crossflow and cylinder span:
     $\hat{\mathbf{n}}_{\text{lift}} = (\hat{\mathbf{u}}_\perp \times \hat{\mathbf{e}}) / \|\hat{\mathbf{u}}_\perp \times \hat{\mathbf{e}}\|$
     (`Directivity::Dipole { weight: 1.0, axis: lift_axis }`).
   - Frequencies $f \ge 44.5477\,\mathrm{Hz}$ (`EAR_BAND_MIN_HZ`) populate the containing octave
     band of `ear_power_watts` with `Generator::Tone`; frequencies $0 < f < 44.5477\,\mathrm{Hz}$
     populate `infra_power_watts` with `ear_power_watts = [0.0; 8]` and `Generator::Silence`.
   - Zero crossflow ($U_\perp = 0$, including still air or purely axial flow
     $\mathbf{u} \parallel \hat{\mathbf{e}}$) yields `0.0 W` in all bands and `Generator::Silence`.

2. **Wind, foliage, and bluff-body broadband noise (`WindField` / `MacGrid<T>` / `MediumClipmap`):**
   - **Resolved-flow wind noise (`from_wind_mac_grid`, `from_wind_medium_clipmap`):** samples
     $\mathbf{u}(\mathbf{x})$ trilinearly from `MacGrid<T>` or `MediumClipmap` (with optional
     subgrid velocity fluctuation $u'$ or Smagorinsky estimate from local velocity shear) and
     feeds `SoundSource::from_wind_speed`.
   - **Foliage / canopy rustle (`FoliageWindSpec`):** broadband leaf-flutter noise driven by
     resolved wind speed $U = \|\mathbf{u}\|$ and leaf/canopy area $A_{\text{leaf}}$ ($\mathrm{m^2}$):
     $$W_{\text{foliage}} = k_{\text{leaf}}\,\rho_0\,A_{\text{leaf}}\,U^3, \qquad k_{\text{leaf}} = 2.0 \times 10^{-8}$$
     distributed across the 8 octave bands with a high-frequency leaf-rustle spectral envelope
     peaking at $1\text{--}2\,\mathrm{kHz}$ and `Generator::BandNoise`.
   - **Bluff-body wake / surface-dipole noise (`BluffBodyFlowSpec`):** broadband Curle dipole
     noise from a bluff obstacle of characteristic width $D$ ($\mathrm{m}$) and frontal area
     $A$ ($\mathrm{m^2}$):
     $$W_{\text{bluff}} = C_{\text{bluff}}\,\frac{\rho_0\,U^6}{c_0^3}\,A, \qquad C_{\text{bluff}} = 5.0 \times 10^{-4}$$
     with broadband octave spectrum centred at $f_p = 0.20\,U / D$ and `Generator::BandNoise`.
   - Zero local flow ($U = 0$ and $u' = 0$) or zero area yields `0.0 W` and `Generator::Silence`.

3. **Fans and vents by ASHRAE specific sound power (Graham 1972; ASHRAE Handbook — HVAC Applications):**
   - In SI units ($Q$ volumetric flow rate in $\mathrm{m^3/s}$, $\Delta P$ pressure rise/drop in
     $\mathrm{Pa}$; conversion from IP $\mathrm{cfm}$ and $\mathrm{in.\,w.g.}$ is
     $10\log_{10}(2118.880) - 20\log_{10}(249.0889) = -14.66602\,\mathrm{dB}$):
     $$L_{W,\text{broad}}(b) = K_{W,\text{SI}}(b) + \Delta K_W + 10\log_{10}\!\left(\frac{Q}{1\,\mathrm{m^3/s}}\right) + 20\log_{10}\!\left(\frac{\Delta P}{1\,\mathrm{Pa}}\right) \quad [\mathrm{dB\ re\ } 10^{-12}\,\mathrm{W}]$$
     $$W_{\text{broad}}(b) = 10^{-12} \cdot 10^{L_{W,\text{broad}}(b)/10}, \qquad K_{W,\text{SI}}(b) = K_{W,\text{IP}}(b) - 14.66602\,\mathrm{dB}$$
     with published ASHRAE $K_{W,\text{IP}}(b)$ tables (`63 Hz … 8 kHz`) and Blade Frequency
     Increment ($\mathrm{BFI}$):
     - `CentrifugalBackward`: `[35, 35, 34, 32, 31, 26, 22, 18]` dB, $\mathrm{BFI} = 3\,\mathrm{dB}$;
     - `CentrifugalForward`: `[40, 38, 34, 30, 27, 24, 21, 18]` dB, $\mathrm{BFI} = 2\,\mathrm{dB}$;
     - `VaneAxial`: `[42, 39, 41, 42, 40, 37, 35, 33]` dB, $\mathrm{BFI} = 6\,\mathrm{dB}$;
     - `TubeAxial`: `[44, 42, 43, 41, 39, 36, 33, 30]` dB, $\mathrm{BFI} = 7\,\mathrm{dB}$;
     - `PropellerVent`: `[51, 48, 49, 47, 45, 45, 43, 39]` dB, $\mathrm{BFI} = 5\,\mathrm{dB}$.
   - Blade-passing frequency (BPF) tone + harmonics ($B$ blades, $N$ RPM):
     $$f_{\text{BPF}} = \frac{B \cdot N}{60}, \qquad f_k = k \cdot f_{\text{BPF}} \quad (k = 1, 2, 3)$$
     with BFI tonal power $W_{\text{BPF}} = W_{\text{broad}}(b_{\text{BPF}})\,(10^{\mathrm{BFI}/10} - 1)$
     split across harmonics $[1.0, 0.25, 0.08]$ using combined tonal + broadband synthesis
     (`Generator::TonePlusBandNoise`).
   - Solver vent adapter (`from_vent_mac_grid`) integrates volume flux
     $Q = \int_A |\mathbf{u} \cdot \hat{\mathbf{n}}|\,dA$ and pressure drop $\Delta P$ across a
     vent aperture in `MacGrid<T>`.
   - Zero flow ($Q = 0$), zero pressure ($\Delta P = 0$), or zero RPM ($N = 0$ for a powered fan)
     yields `0.0 W` in all bands and `Generator::Silence`.

4. **Proudman subgrid isotropic turbulence power (Proudman 1952; Sarkar & Hussaini 1993):**
   - Turbulent kinetic energy $k = \frac{3}{2} u'^2$, turbulent Mach number
     $M_t = \sqrt{2k}/c_0 = \sqrt{3}\,u'/c_0$, dissipation $\epsilon = u'^3 / L$ (when derived from
     integral scale $L$, or explicit $\epsilon$), and default $\alpha_\epsilon = 0.1$:
     $$P_A = \alpha_\epsilon\,\rho_0\,\epsilon\,M_t^5 = 9\sqrt{3}\,\alpha_\epsilon\,\rho_0\,\frac{u'^8}{c_0^5\,L} \quad [\mathrm{W/m^3}], \qquad W = P_A \cdot V$$
   - `MacGrid<T>` subgrid closure (`from_proudman_mac_grid`): evaluates symmetric strain-rate
     magnitude $|S| = \sqrt{2 S_{ij} S_{ij}}$ at each fluid cell with Smagorinsky constant
     $C_s = 0.17$, $L = C_s h$, $u' = C_s h |S|$, $\epsilon = (C_s h)^2 |S|^3$, and integrates
     $W = \sum_c P_A(c)\,h^3$.
   - Zero turbulence ($u' = 0$, $k = 0$, $\epsilon = 0$, or uniform laminar `MacGrid` with
     $S_{ij} = 0$) yields `0.0 W` and `Generator::Silence`.

### 1.2 Pre-registered pass criteria and paired failing controls

| # | Property | Pass criterion | Control arm (must fail the same test) |
|---|---|---|---|
| SA-14-AEOLIAN | **Aeolian Strouhal frequency sweep, dipole $U^6$ scaling, and zero-flow exact silence (`§5.2`, `§6.2`)** | Over a sweep $U \in \{2, 4, 6, 8, 10, 14, 20\}\,\mathrm{m/s}$ on a circular cylinder/wire ($d = 0.004\,\mathrm{m}$ and $d = 0.008\,\mathrm{m}$), both `AeolianSpec::shedding_frequency_hz()` and the FFT spectral peak of `SoundSource::sample_at` (`48 000 Hz`, Hann-windowed `N = 32 768` -> `1.465 Hz` bin) equal $f = \mathrm{St}\,U / d$ ($\mathrm{St} = 0.20$) within **`<= 5.0 %`**; doubling $U_\perp$ increases $W_{\text{Aeolian}}$ by $2^6 = 64\times$ (`<= 1e-10` rel); Etkin et al. (1957) reference case ($d = 0.0127\,\mathrm{m}$, $L = 0.50\,\mathrm{m}$, $U = 20\,\mathrm{m/s}$) lies in $L_W \in [72, 85]\,\mathrm{dB}$; both $U = 0$ and purely axial flow ($\mathbf{u} \parallel \hat{\mathbf{e}}$) produce **exact silence** (`total_ear_power_watts() == 0.0`, `total_infra_power_watts() == 0.0`, `Generator::Silence`, max $|x[n]| == 0.0`) | **Control 1a (`ConstantToneControl`):** constant tone ($440\,\mathrm{Hz}$) independent of $U$ fails the Strouhal sweep (`> 5 %` error). **Control 1b (`ZeroFlowNoiseFloorControl`):** injects a non-zero noise floor at $U = 0$ (`> 0.0 W` / non-zero PCM). **Control 1c (`WrongSpeedExponentControl`):** $U^4$ scaling yields $16\times$ instead of $64\times$ on doubling $U$ (`-75 %` error) |
| SA-14-WIND | **Wind, foliage, and bluff-body broadband noise from `WindField` / `MacGrid<T>` (`§5.2`)** | Resolved velocity `MacGrid<T>::sample_velocity_trilinear` and `WindField` drive wind, `FoliageWindSpec` ($U^3$ power scaling, $2^3 = 8\times$ per doubling to `<= 1e-10` rel), and `BluffBodyFlowSpec` ($U^6$ power scaling, $2^6 = 64\times$ per doubling to `<= 1e-10` rel); `CalmWind` and zero-velocity `MacGrid` produce **exact silence** (`0.0 W`, `Generator::Silence`, `0` PCM energy) | **Control 2a (zero-flow noise floor):** non-zero power at $U = 0$ fails exact silence. **Control 2b (speed-independent `U^0`):** flat $1.0\times$ power ratio on doubling $U$ fails $U^3$ and $U^6$ scaling |
| SA-14-FAN | **Fans & vents by ASHRAE specific sound power + BPF tone (`§5.2`)** | `FanNoiseSpec` reproduces $L_W = K_{W,\text{SI}} + 10\log_{10} Q + 20\log_{10} \Delta P$ across all 5 ASHRAE fan types to `<= 1e-6` relative power error (`+3.0103 dB` per $2\times Q$, `+6.0206 dB` per $2\times \Delta P$), FFT spectral peak of `SoundSource::sample_at` resolves $f_{\text{BPF}} = B N / 60$ within `<= 1` FFT bin (`<= 2.0 %`), `from_vent_mac_grid` extracts $Q$ and $\Delta P$ from `MacGrid<T>`, and $Q = 0$, $\Delta P = 0$, or `rpm == 0` (powered fan) yields **exact silence** (`0.0 W`, `Generator::Silence`, `0` PCM) | **Control 3a (constant fan power):** ignores $Q$ and $\Delta P$ (`1.0x` on $2\times Q$ / $2\times \Delta P$). **Control 3b (wrong BPF formula):** omits `/ 60` or blade count $B$. **Control 3c (zero-flow / zero-RPM floor):** non-zero power when $Q = 0$ or `rpm == 0` |
| SA-14-PROUDMAN | **Proudman subgrid isotropic turbulence power (`§5.2`)** | $P_A = \alpha_\epsilon \rho_0 \epsilon M_t^5$ ($\alpha_\epsilon = 0.1$, $M_t = \sqrt{2k}/c_0 = \sqrt{3}\,u'/c_0$) matches $9\sqrt{3}\,\alpha_\epsilon\,\rho_0\,u'^8 / (c_0^5 L)$ to `<= 1e-10` relative error (`2^8 = 256x` on $2\times u'$, $0.5\times$ on $2\times L$, $2^{-5}\times$ on $2\times c_0$); `from_proudman_mac_grid` reads fluid strain rate $|S|$ and integrates $W = \sum P_A h^3$; zero turbulence ($u' = 0$, $\epsilon = 0$, or uniform laminar `MacGrid`) yields **exact silence** (`0.0 W`, `Generator::Silence`, `0` PCM) | **Control 4a (wrong Mach exponent):** $M_t^3$ scaling yields $u'^6$ (`64x` instead of `256x`, `-75 %` error). **Control 4b (zero-turbulence floor):** non-zero acoustic power in uniform laminar `MacGrid` or $u' = 0$ |
| SA-14-CHAIN | **Energy consistency (`SA-15a`, `§4.4`), wire round-trip, `SceneSpec` schema, and hygiene** | Every active aeroacoustic `SoundSource` satisfies `SA-15a` (`<= 1.0 %` total and per-band Parseval power consistency via `measure_octave_band_powers`) and `SA-7` byte-identity; `wire.rs` bit-identically round-trips any new `Generator`; new `SoundEmitterKind` variants in `cav-sim` carry `"x-unit"` on every numeric schema leaf, `0` disagreements in `every_range_in_the_schema_is_the_validators`, and lossless RON round-trip; `bit_exact_source_scan_and_resource_bounds_hold` (`0` forbidden float ops, `0` `unsafe`), `fmt`, workspace `clippy -D warnings`, `wasm32` check, and `xtask` quick tests pass | `PeakInsteadOfRms` (`2.0x` energy) fails `SA-15a`; stripping `"x-unit"` fails schema unit coverage; forbidden float op fails `bit_exact_source_scan_and_resource_bounds_hold` |

## 2. What was built and verified

### 2.1 Components implemented

| Piece | Where |
|---|---|
| `MacGrid<T>` staggered velocity Jacobian (`cell_velocity_jacobian`), symmetric strain-rate magnitude (`cell_strain_rate_mag`), fluid-cell occupancy query (`is_fluid_at`), and trilinear pressure sampling (`sample_pressure_trilinear` sharing `sample_cell_scalar_trilinear` with `sample_theta_trilinear`) | `crates/cav-core/src/fluid/mod.rs`, `crates/cav-core/src/fluid/vis.rs` |
| Combined tonal + broadband generator (`Generator::TonePlusBandNoise`) with invariant validation in `SoundSource::try_new` (finite bounded `noise_power_watts`, positive finite partials whenever tonal power > 0), bin-notched `build_band_noise_table`, shared `eval_multi_tone`/`eval_band_noise_table` helpers, and little-endian wire codec tag `7` | `crates/cav-audio/src/source.rs`, `crates/cav-audio/src/wire.rs` |
| Aeroacoustic source models & builders (`AeolianSpec` with zero-axis rejection, `FoliageWindSpec`, `BluffBodyFlowSpec`, `FanType`, `FanNoiseSpec` with shared `power_breakdown` omitting out-of-band BPF harmonics `>= EAR_BAND_MAX_HZ` and passive-vent BPF suppression, `ProudmanSpec`, controls, `from_aeolian*`, `from_wind_mac_grid`, `from_wind_medium_clipmap`, `from_foliage*`, `from_bluff_body*`, `from_fan_vent*`, `from_vent_mac_grid` using `grid.params.rho0`, un-clamped `loss_coeff >= 0.0`, fluid-cell probe guard and `dp_static > 1e-9 * dp_dyn.max(1.0)`, `from_proudman*`) | `crates/cav-audio/src/aero.rs`, `crates/cav-audio/src/lib.rs` |
| Scene-serialisable aeroacoustic emitter kinds (`FanTypeSpec`, `SoundEmitterKind::{Aeolian, Foliage, BluffBody, Fan, Proudman}`) with `"x-unit"` and schema-matched `validate()` bounds (including `Aeolian` non-zero axis), `every_field()` coverage, and `compile_emitter_source` wiring | `crates/cav-sim/src/audio.rs`, `crates/cav-sim/src/lib.rs`, `crates/cav-sim/src/spec.rs`, `crates/cav-app/src/audio_scene.rs`, `crates/cav/src/audio_cli.rs` |
| Validation case (`validation_sa14_aeolian_strouhal_and_zero_flow_silence`), quantitative aeroacoustic/wire/`MacGrid` unit & integration tests, and updated task/floor tracking | `crates/cav-core/src/fluid/tests.rs`, `crates/cav-audio/src/tests.rs`, `crates/cav-sim/src/audio.rs`, `crates/cav-app/src/audio_scene.rs`, `plan/tasks.yaml`, `xtask/floors.txt` |

### 2.2 Measured verification results

| # | Measured | Criterion | Control arm (measured) |
|---|---|---|---|
| SA-14-AEOLIAN | `validation_sa14_aeolian_strouhal_and_zero_flow_silence` (`0.099 s`): across $U \in \{2,4,6,8,10,14,20\}\,\mathrm{m/s}$ and $d \in \{0.004, 0.008\}\,\mathrm{m}$, worst FFT & model relative frequency error `9.235394726232471e-4` (`0.092 %`); doubling $U$ yields `U^6_ratio = 64.000` (`< 1e-10` rel); Etkin et al. (1957) $0.5\text{-in.}$ cylinder benchmark gives `Etkin_Lw = 79.09 dB`; zero-length `axis` is rejected; $U=0$ and axial flow $\mathbf{u}\parallel\hat{\mathbf{e}}$ give `0.0 W` and `Generator::Silence` | `<= 5.0 %` frequency error, exact $U^6$, exact zero-flow silence | `ConstantToneControl` (`440 Hz`) fails Strouhal sweep (`> 5 %`); `ZeroFlowNoiseFloorControl` yields `1e-10 W > 0`; `WrongSpeedExponentControl` ($U^4$) yields `16.0x` instead of `64.0x` |
| SA-14-WIND | `sa14_wind_foliage_bluff_body_and_mac_grid_coupling` (`0.013 s`) & `mac_grid_strain_rate_and_pressure_sampling_hold` (`0.009 s`): `MacGrid` & `MediumClipmap` agree within `< 2e-4` (matching `c(20 °C) = 343.2117` vs `343.2 m/s` to `< 1e-12`); `FoliageWindSpec` doubles by `8.0x` ($U^3$, `< 1e-10`); `BluffBodyFlowSpec` doubles by `64.0x` ($U^6$, `< 1e-10`); `CalmWind` and zero-velocity `MacGrid` give `0.0 W` and `Generator::Silence` | `U^3` / `U^6` scaling & exact silence | `ZeroFlowNoiseFloorControl` yields `> 0.0 W`; `SpeedIndependentControl` yields flat `1.0x` on doubling $U$ |
| SA-14-FAN | `sa14_fans_vents_ashrae_and_proudman_turbulence` (`0.060 s`): all 5 ASHRAE `FanType`s match $K_{W,\text{SI}}(b) + 10\log_{10} Q + 20\log_{10}\Delta P$ to `< 1e-6 dB`, `2x Q` gives `2.0x` (`+3.0103 dB`), `2x dP` gives `4.0x` (`+6.0206 dB`), high-BPF power matches across in-band harmonics, passive vents suppress BPF tones, FFT resolves $f_{\text{BPF}} = 210\,\mathrm{Hz}$ within `<= 2 %` across all 5 types, `from_vent_mac_grid` quantitatively matches linear static `grid.p` drops, zero-`p` / solid-probe `dP_dyn` fallback (with custom `rho0 = 1.35`, `loss_coeff = 0.4 < 1.0`), and exact `0.0` silence at zero flow/$Q=0$/$\Delta P=0$/`rpm==0` | ASHRAE law `< 1e-6`, BPF within `<= 1` bin, exact silence | `ConstantPowerControl` gives `1.0x` on `2x Q`; `WrongBpfFormulaControl` gives `60x` (`12 600 Hz`); `ZeroFlowNoiseFloorControl` yields `> 0.0 W` |
| SA-14-PROUDMAN | `sa14_fans_vents_ashrae_and_proudman_turbulence` (`0.060 s`): `acoustic_power_density_w_m3` matches $9\sqrt{3}\,\alpha_\epsilon\,\rho_0\,u'^8 / (c_0^5 L)$ (`< 1e-12` rel), `2x u'` gives `256.0x`, `2x L` gives `0.5x`, `2x c_0` gives `1/32x`; `from_proudman_mac_grid` matches the closed-form shear integral to `< 1e-10` rel, matches explicit `dissipation_w_kg` (`2.5`), and gives exact silence (`0.0 W`, `sample_at == 0.0`, `total_infra_power_watts() == 0.0`, `Generator::Silence`) on uniform laminar flow (`|S| == 0`), `eps = 0`, or `u' = 0` | Exact $u'^8 / (c_0^5 L)$ law & exact silence | `WrongMachExponentControl` ($M_t^3$) yields `64.0x` (`u'^6`, `-75 %`); `ZeroTurbulenceFloorControl` yields `> 0.0 W` |
| SA-14-CHAIN | `sa14_sa15a_band_powers_wire_roundtrip_and_sa7_byte_identity` (`2.402 s`), `aeroacoustic_emitters_ron_round_trip_and_validate` (`0.011 s`), `sound_emitter_and_manifest_schemas_have_x_unit_on_every_numeric_field` (`0.012 s`), `every_range_in_the_schema_is_the_validators` (`0.367 s`), `aeroacoustic_scene_emitters_compile_and_zero_flow_silence` (`0.020 s`), `bit_exact_source_scan_and_resource_bounds_hold` (`0.025 s`): all 5 aeroacoustic sources pass `SA-15a` (`<= 1.0 %` band & total), `TonePlusBandNoise` invariants refuse bad partials/excess noise, wire tag `7` round-trips bit-for-bit and refuses truncated/oversized/corrupt payloads, `SA-7` yields `0` differing `f64`/WAV bytes, `0` schema/validator disagreements, `0` forbidden float ops | `<= 1.0 %` `SA-15a`, `0` byte diffs, clean lint/schema | `PeakInsteadOfRms` fails `SA-15a` (`2.0x`); negative `TonePlusBandNoise` / wire tag `7` controls, scanner & schema unit controls active |

### 2.3 Verification suite summary

- Pre-registration §1 commit SHA: `b0f50424` (`docs(S31): pre-register TASK-S31-14 §1 (SA-14)`, §1 unmodified afterwards); merged `origin/main` (`d8942305`, PR #538) at `cfa07a6e`.
- `cargo fmt --all -- --check`: clean.
- `cargo clippy --workspace --all-targets -- -D warnings`: clean (`0` warnings).
- `cargo check --target wasm32-unknown-unknown -p cav-app --no-default-features`: clean.
- `cargo test -p xtask -- --skip slow_`: `71` passed, `0` failed (`2` `slow_` filtered).
- `cargo nextest run -p cav-core -p cav-audio -p cav-sim -p cav-app -E 'not test(slow_) and not test(gpu_)'`: `1 618` passed, `0` failed (`cav-core`: `532`, `cav-audio`: `56`, `cav-sim`: `788`, `cav-app`: `242`).
- `xtask/floors.txt` bumped `+7` quick tests (`2452 -> 2459`, keeping `gpu 257 / slow 97 / oracle 72`), and `plan/tasks.yaml` marks `TASK-S31-14` `status: done`.

