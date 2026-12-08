# Sound: propagation, spatial audio, and a source that also acts on the world

*Research note, 8 December 2026, for the owner's question of the same day (path-traced echo, muffling and attenuation, HRTF panning,
and, in two additions, coupling to the air simulation and sources that physically act on the world). There is no audio in the plan yet
(`plan/REBUILD.md` has none; `plan/IDEAS.md` has one line about tyre sound). This note proposes **slice S31, "Sound"**, and its tasks
(section 10). No engine code; eight small CPU scripts in [`audio/`](audio/) measure the claims that could be measured.*

Markers: **[R]** read in this repository (file given). **[M]** measured by a script in [`audio/`](audio/) (numpy only, seeded; each script
states its pass criteria at its head, **written before the numbers**; its output is `audio/*.out.txt`). **[W]** checked on the web this
session (a page or search result read; what was and was not read is said). **[S]** literature or standard cited from its known content,
**not re-read this session**: a builder confirms the detail it leans on. **[D]** derived here. **[G]** a guess or estimate that a slice must
measure. Every millisecond, byte and ray-rate figure for the 1660 SUPER, the CPU or the web is **[G]**: nothing in this note was run in Rust.

---

## 0. Summary

1. **Recommendation: sound is a CPU, control-rate, deterministic parameter computation plus a small deterministic DSP; it uses no GPU and no
   new world.** The world is traced with the shared voxel ray query (`cav-core` `voxel/ray.rs`) into a handful of *parameters* per source
   (per-band gain, delay, direction, diffraction path) and a world-snapped *probe field* for the room (reverberation time, early-to-late ratio
   per band). A fixed-block DSP (delay lines with cubic interpolation, per-band filters, an FDN reverb, HRTF convolution) turns the
   parameters into samples. The design copies the emitter-light rules (`emissive-light.md`): a value is a **pure function of the world and of
   the tick**, never of the camera path, the thread count or a wall clock; sums that cross threads are **fixed-point integers**.
2. **Quality ladder (section 9):** R0 off; R1 distance, air absorption (ISO 9613-1), Doppler, panning with a Woodworth interaural delay;
   R2 + occlusion and muffling from the walls' real materials, diffraction round edges; R3 + traced reverberation probes, an FDN, echoes;
   R4 full traced propagation with per-path HRTF. R0 to R3 run in the browser; R4 is native. **GPU cost is zero on every rung** [D, by choice].
3. **What was measured (section 6) and changes the plan:**
   - A voxel tracer's decay matches theory, but not Eyring's formula at high absorption: the traced T60 equals the *renewal equation on the
     traced chord lengths* to **0.6 %** at every α from 0.05 to 0.5, while Eyring is 10.5 % below the traced value at α = 0.5 (traced/Eyring 1.119) and Sabine 24 % above it [M]. The test's
     reference is therefore the renewal equation, with Eyring a reported cross-check up to α = 0.2 (4.4 %). **That agreement is partly circular** (the review of PR 422): the renewal equation is evaluated on the tracer's own chords, so it checks the decay bookkeeping, not the bounce physics. The independent anchors are Eyring for α ≤ 0.2, the mean chord ≈ 4V/S (5.115 m against 5.106 m) and the specular-box control (+10.7 %); a control that breaks the bounce law at α = 0.5 (non-Lambert bounces) is **not yet run** and is a requirement of S31-06.
   - **Material data gives the transmission loss but not the absorption.** E, ν, ρ and a thickness give the mass-law loss (concrete 200 mm
     65 dB at 500 Hz) and the coincidence frequency (6 mm glass 1995 Hz, 200 mm concrete 90 Hz) [M]; the half-space impedance mismatch gives an
     absorption 50 to 300 times smaller than measured for concrete, brick and oak [M]. The library needs three new optional fields:
     per-band absorption, scattering and a loss factor (section 2.2).
   - The knife-edge Fresnel function is a good diffraction model in the paraxial case (0.17 dB against a Kirchhoff integral over a wall) and
     Maekawa's formula sits a steady 2.7 to 2.9 dB below it for N ≥ 0.1 [M]. **My first knife-edge code had a √2 error in the Fresnel
     parameter that the Kirchhoff reference exposed** (section 2.3): the reason the criteria compare against an independent integral.
   - **Ambisonics is a poor single intermediate for the direct path:** reconstructing KEMAR's HRIRs from spherical harmonics gives an ITD error of
     171 µs RMS at order 1, 47 µs at order 2 and 9 µs at order 3 (16 channels); the 4 kHz level error stays 3 to 4 dB even at order 5 [M].
     Direct sound uses per-path HRIRs; only the diffuse field goes through a low-order ambisonic bus.
   - **Determinism with a real-time audio thread is achievable** with a fixed internal block and a ring buffer: bit-identical output for
     callback sizes 64, 128, 480, 1000 and a random sequence, while a partitioned FFT convolver at block 128 against 256 differs in the last bits
     and a sum of 64 sources in two orders differs [M]. Bit identity is promised for the **offline** render and for the **live** render when
     every control tick arrives on time; a late tick is logged and the live stream may differ (section 6.1).
   - **What a sound source does to the towers (section 4.3):** an audible tone is invisible: a 94 dB tone at 1 kHz, 3 m from a tower, makes
     ≈ 1 × 10⁻¹² rad; a 120 dB speaker at 1 m ≈ 2 × 10⁻¹¹ rad (4 × 10⁻⁷ of a shot), against one shot's 5 × 10⁻⁵ rad. A 120 dB subwoofer at 40 Hz is 0.2 % of a shot.
     **Only infrasound (≲ 10 Hz) and structural motion matter**: a 1 Pa tone at 1 Hz, 100 m away, is 0.3 shot-noise and at 0.1 Hz 2.4 (the receiver's own local density term included; the first draft left it out and was wrong by factors of 0.06 to 275 in the gradient, section 4.3). The source object
     therefore carries a physics band (0 to 50 Hz) and an ears band (20 Hz to 20 kHz) from one generator.
4. **The air simulation cannot carry sound (fluids §8), and need not.** What it can give the tracer is the *medium*: sound speed from T,
   convection and refraction from the wind, curved rays: indoors negligible (a ray bends 3.5 cm in 20 m at 0.1 K/m), outdoors decisive (a shadow
   zone at about 165 m upwind for a shear of 0.2 s⁻¹) [M, D] (section 5). Aeroacoustic sound is *models driven by resolved flow*, not Lighthill's integral
   of resolved turbulence (which holds no energy above 10 Hz at 5 cm cells). A low-frequency wave solver beside the tracer is worth it only for
   room modes below the Schroeder frequency (about 90 Hz for the 480 m³ test room) and is GPU-only and therefore outside the bit-exact promise.
5. **Licences (section 8, flagged for the owner):** cpal Apache-2.0 [W]; Steam Audio Apache-2.0 since February 2024 [W], but **its default HRTF's
   source and licence are not stated** and no WebAssembly build is documented, so it is a reference, not a dependency; Resonance Audio Apache-2.0
   [W]; Project Acoustics' repository is archived (1 July 2024) [W]; **SADIE II is Apache-2.0 on Zenodo** [W, `LICENSE.txt` not opened], **MIT KEMAR is
   "provided without any usage restrictions", citation requested** [W]; **CIPIC's and HUTUBS's current terms could not be read** [W]: not used.
6. **Eighteen tasks, S31-01 to S31-18 (section 10):** twelve that need only the ray query, the materials and S6, and six that wait for the air, elastic and octree slices; each with a criterion and a control arm.

---

## 1. What exists [R]

| Piece | Where | What it means for sound |
|---|---|---|
| Shared voxel ray query | `crates/cav-core/src/voxel/ray.rs`: hierarchical DDA, exact per-crossing planes, `Occupancy::cast`, `sweep`, `MAX_RAY_STEPS = 2²²` | the occlusion, echo and probe rays; bit-reproducible, no sampling noise of its own |
| Occupancy volume on the GPU | planned, TASK-S21-03 (`emissive-light.md` §1) | not needed by sound; a GPU twin is only a later option for the wave rung |
| Emitter tree and light clipmap | `emissive-light.md` (S21-07..16; built through -10): integer additive summaries, world-snapped clipmap, no history | the template: a **source tree** with the same integer summary and cut; a **probe field** with the same no-flicker rules |
| Materials | `crates/cav-sim/src/materials.rs`, `scenes/materials.ron`: `density`, `young`, `poisson` (optional), `friction`, `restitution`, thermal fields, `glow` | transmission loss and coincidence follow from E, ν, ρ (+ a thickness); **absorption, scattering and damping do not**; `brick` has no E or ν in the library |
| Moving bodies, vehicles | S6 (`vehicles.md`), motion trees, exact positions in closed form | Doppler by an exact retarded-time solve; vehicles are occluders in the same query |
| Elastic solids | S28 (`elastic-solids.md`): Q1 voxel FE with incompatible modes, modal read, `sinc²` weighting | the modes for modal impact sound and for structural excitation |
| Air | S8–S10 (`fluids.md`): incompressible low-Mach, Δt = 0.05 s, **cannot propagate waves shorter than 40 c Δt ≈ 690 m** (§8); 1 Pa is 2.07 mK, ≈ 4 × 10⁻⁵ rad (§3) | the medium (T, u); never the wave field |
| Heat | `s13-heat.md`: temperature in solids and fluids | T field for c and air absorption |
| Instrument | `gradiometer-environment.md`: 2.40 × 10¹⁰ rad per s⁻² (24 rad per eötvös), a shot's noise 5 × 10⁻⁵ rad; infrasound row 19, 3.6 × 10⁻¹⁵ s⁻² per Pa; response `sinc²(πfT)`, T = 0.73 s (1.2 × 10⁻³ at 10 Hz, 7.6 × 10⁻⁵ at 50 Hz, a null at 1.37 Hz) | which sound the towers can see (section 4.3) |
| Web | `web-build-and-pages.md`: single-threaded, **no SharedArrayBuffer** (no COOP/COEP on GitHub Pages) | audio on the web is a separate worklet instance fed by messages |
| Dependency rule | `CLAUDE.md`: "Dependencies only where they earn their place"; each crate states its allowed dependencies in `lib.rs` | one audio-device dependency in the app (section 3.4); none in the DSP crate |

**No ray-rate figure exists in the repository** for the CPU query (searched `performance-plan.md`, `S25.md`, `emissive-light/`). The nearest numbers are for
other engines on other hardware (`voxel-engines.md` §3.2.3: 40–164 MRays/s on a Radeon HD 7970; `s5-world-octree.md`: 38.7–48.3 Mrays/s on Sibenik [R, secondhand]); every ray cost below is **[G]**: S31-05 measures it first.

---

## 2. What to simulate, and what each thing buys

Each item: the model, its cost class, what it buys perceptually, and the measured evidence. "Rung" is the first rung of section 9 that has it.

### 2.1 Direct path (R1)

- **Distance.** Pressure ∝ 1/r from a point source; level falls 6.02 dB per doubling [M, `audio_air.py` A2: exact; control an intensity 1/r law gives 3.01 dB].
  Reference at 1 m; clamp below 0.25 m. Sources have **acoustic power** W (section 4), so p_rms = √(ρcW/4πr²) and the sphere integral of intensity returns W to 6 digits [M, `audio_coupling.py` G4].
- **Air absorption, ISO 9613-1.** Implemented from the standard's equations (frequency, T, relative humidity, pressure). Against the ISO 9613-2 octave table
  (as remembered: **[S] and to be checked against the standard**) it agrees within 1.3 % at 500 Hz and above, at both the 10 °C and the 20 °C rows (63 Hz and 125 Hz differ by
  the table's one-digit rounding) [M, `audio_air.py` A1]: 20 °C, 70 % RH, 1 kHz 4.98 dB/km, 4 kHz 23.1, 8 kHz 77.6; 0 °C 80 %: 4.1 and 49.2. Dropping the nitrogen term moves 4 kHz by −20 %; reading RH as a fraction by −69 % (the control arms).
  *My first script compared the 20 °C code with the 10 °C table row and "failed"; the table rows were mislabelled in my memory, not the code wrong. Both rows are [S]; the builder reads the standard.*
  Over a room (≤ 30 m) this is under 1 dB at 4 kHz; it matters **in the reverberant tail** (section 2.5) and outdoors.
- **Doppler.** The source's position is a closed form of time (S6/S29), so the emission time solves t_e + r(t_e)/c = t by Newton (a handful of iterations); the delay line reads at the fractional delay.
  Interpolation matters: against the exact retarded-time signal for a 20 m/s pass 2 m off the line at 48 kHz, the error is −28.5 dB (nearest sample), −56.2 (linear), −106 (4-point Lagrange) and −74 (16-tap Kaiser sinc) at 1 kHz, and −13.0, −25.2, **−44.4, −71.4** at 6 kHz [M, `audio_signal.py` F1].
  The instantaneous frequency at t = −0.9 s is 1061.69 Hz against f c/(c + v_r) = 1061.52 Hz [M]. **Rule: cubic Lagrange for ordinary sources, 16-tap sinc for the nearest 4 and for tonal vehicles.**

### 2.2 Occlusion and transmission through materials (R2)

- **Occlusion** is "is the straight path blocked", which in a voxel world is a few `Occupancy::cast` rays between the source's and the listener's extents (a fixed pattern of 9: centre and a ring; fixed, so deterministic; the fraction blocked is the occlusion). The result per tick is a *target*; the audio thread ramps to it (section 2.8).
- **Transmission loss from the data (measured).** A limp leaf's normal-incidence loss is TL = 10 lg[1 + (π f m″/ρ₀c)²] with m″ = ρh [D, from the plane-wave transmission coefficient]; it reproduces the rule of thumb 20 lg(f m″) − 42.4 dB to 0.02 dB above 500 Hz [M, `audio_materials.py` C1].
  Per octave (125 … 4000 Hz): 200 mm concrete 53 59 65 71 77 83 dB; 110 mm brick (E and ν assumed: not in the library) 46 52 58 64 70 76; 6 mm glass 23 29 35 41 47 53; 25 mm oak 25 31 37 43 49 55; 3 mm steel 27 33 39 45 51 57.
  The **coincidence frequency** f_c = c²/2π √(m″/B), B = Eh³/12(1 − ν²) from the spec's own `young`, `poisson`, `density`: 6 mm glass 1995 Hz, 200 mm concrete 90 Hz, 25 mm oak 635 Hz, 3 mm steel 4104 Hz [M, C2]
  (both consistent with the textbook values [S]). **Above f_c a limp-mass law is optimistic**: the real loss dips and then rises with the material's loss factor η. So the model is the mass law below f_c/2, and **Sharp's** model
  (the 20 lg rule, a plateau and a rise set by η above f_c; Sharp 1978, Noise Control Eng. 11(2) [S]) above; η is a new optional material field.
  *Control:* the half-space impedance mismatch alone (Z = ρc_L) gives 37 dB for 200 mm concrete at 500 Hz against the mass law's 65: 28 dB wrong [M].
- **What the data cannot give: absorption.** The half-space normal-incidence absorption 4Z₁Z₂/(Z₁ + Z₂)² is 1.9 × 10⁻⁴ (concrete), 3.0 × 10⁻⁴ (brick), 4.5 × 10⁻⁴ (oak), against measured 0.01–0.02, 0.03–0.05, 0.07–0.15 (Parker, in Wikipedia's table, 125 Hz–2 kHz [W])
  : **54 to 330 times too small** [M, C3]. Real absorption is surface roughness, porosity and panel resonance. **So `MaterialSpec` gains optional `absorption` per band (4 or 6 octave bands), `scattering` (0–1), and `loss_factor`;** the defaults for the 16 library materials come from published tables with a `source` string as the other fields have.
  Steam Audio's presets (absorption/scattering/transmission at 400 Hz, 2.5 kHz, 15 kHz; e.g. concrete 0.05/0.07/0.08, 0.05, 0.015/0.002/0.001) [W] are a sanity reference only: their transmission fractions are 18 to 30 dB as intensities
  against the mass law's 63 to 95 dB for 200 mm concrete [M, C4]: they are perceptual occlusion values (the docs say "only used for direct occlusion calculations" [W]), not physics. Cavendish should use physics where it can and say so.
- **Thin walls and flanking.** A voxel wall of one 0.1 m voxel of concrete has m″ = 240 kg/m² and 59 dB at 500 Hz; real buildings leak by flanking and gaps. **Recommended default: the mass law, capped at a per-material `max_tl` (default 60 dB) so a door in a wall is not deaf**, and say it in the docs.

### 2.3 Diffraction (R2 simple, R4 full)

- **Candidates.** UTD (Kouyoumjian & Pathak 1974; Tsingos et al. 2001 for interactive use [S]) is a frequency-domain edge model, accurate away from shadow boundaries with a transition function; **BTM** (Biot–Tolstoy 1957, Medwin 1981; Svensson, Fred & Vanderkooy 1999, JASA 106(5) 2331–2344, "An analytic secondary source model of edge diffraction impulse responses", verified [W]) is the exact time-domain wedge solution, costly per edge-pair;
  Steam Audio-style "cheap" models use the shortest path round edges and a frequency-dependent attenuation by path difference; Schissler, Mehra and Manocha's "High-order diffraction and diffuse reflections for interactive sound propagation in large environments" (SIGGRAPH 2014, verified [W]) is the interactive higher-order UTD route.
- **A cheap tier that can be tested without ears.** For an edge at path difference δ the Fresnel number is N = 2δ/λ and the Fresnel parameter **v = √(2N) = √(4δ/λ)**; the knife-edge loss is A(v) = −20 lg |F(v)| with F(v) = ((1 + j)/2) ∫ᵥ^∞ exp(−jπt²/2) dt (6.02 dB at v = 0).
  Measured against a Fresnel–Kirchhoff integral over a rigid half-plane at 500 Hz [M, `audio_diffraction.py` D2]: at 3 m / 4 m distances the paraxial formula is within 0.87 dB at v = 1.5 (wide angles, as expected); at **30 m / 40 m it is within 0.17 dB out to v = 2.1**.
  *The first draft of my script used v = √N and disagreed with the Kirchhoff integral by 3 dB in deep shadow; the independent integral is why the criterion is "equal to an independent integral", not "equal to the formula I wrote".*
  Maekawa's 10 lg(3 + 20N) [S: Maekawa 1968, Applied Acoustics 1(3)] sits **2.19 to 2.95 dB below** the Fresnel value for N from 0.01 to 100 [M, D3]; which of the two is nearer the true rigid-wedge field in deep shadow is **not settled here** (a BTM check settles it): the first task uses the Fresnel function and records the 3 dB.
- **A gap or a slot.** A 0.7 λ slot gives −6.8 dB on its axis (geometric acoustics says 0 dB: a 6.8 dB error), and a 2.9 λ slot oscillates ±3.5 dB across the geometric light region (Fresnel fringes) [M, D4]. With the nearest-edge model
  the shadow-region error is within 0.4 dB for a 7 λ slot, ≤ 2.1 dB for N > 1 at 2.9 λ, and up to 3.7 dB for a 0.7 λ slot [M]. **Proposed pass criterion: ≤ 3 dB in the shadow beyond one Fresnel zone for slots ≥ 3 λ; slots narrower than λ are reported, not claimed.**
- **Cost.** One shortest-path query round the occluder's edges per source–listener pair (a search over the voxels' corner graph, tens of microseconds each **[G]**); the path's extra length also gives the arrival delay (diffracted sound arrives late).

### 2.4 Early reflections and echoes (R3, R4)

- **Image sources** are exact for flat walls and combinatorial; in a voxel world the six axis planes are *all* the planes there are, so first-order images against **large flat faces** (a 20 m street wall) are cheap to find by a fixed ray fan from the listener; higher orders and curved or stepped surfaces are not.
- **Path tracing with a "diffuse rain"** (an energy sample sent from every bounce to the listener with a visibility ray; Heinz 1993; Schröder 2011 thesis [S]) has no listener sphere, hence no sphere-size variance: it is the recommended statistic for deterministic work.
- **Echoes** (a discrete reflection later than ~50 ms, a canyon, a courtyard): a **fixed fan of 256 rays** (a Fibonacci sphere, the same for every tick) from the listener finds the first-hit distances; peaks in the distance histogram become delay taps at 2d/c with the specular level (1 − α)^½/2d (the image source) and the direction of the hit. The test is closed form (section 6, SA-11).
- **Voxel stair-steps lie.** A sloped wall of 0.1 m voxels has axis-aligned faces: specular reflection about the *stair* normal sends energy to the wrong place. The scattering criterion of a rough surface is k·h_r > 1 (Rayleigh): at 1 kHz with 0.1 m steps k·h_r ≈ 1.8, so the stairs scatter and may be treated as diffuse; at 125 Hz it is 0.23, so the surface is **specular about its true normal**.
  Therefore the reflection direction uses the **coarse node's stored normal** (`lod-transitions.md`: octahedral normal per coarse cell [R]) below ~500 Hz and Lambert's law above. (A test is specified in section 6, SA-2b; **not measured here**.)

### 2.5 Late reverberation (R3)

- **The statistical fits are a check, not the method.** Sabine T₆₀ = 0.161 V/(S ᾱ) and Eyring T₆₀ = 0.161 V/(−S ln(1 − ᾱ)) [W: Wikipedia "Reverberation"; Eyring 1930 JASA 1(2A) 217–241]; Kuttruff's *Room Acoustics* is the reference [W as cited there].
- **Measured on a voxel tracer** (`audio_room.py`: a 10 × 8 × 6 m room, 0.25 m voxels, 20 000 energy rays, Lambert walls, V = 480 m³, S = 376 m², mean free path 4V/S = 5.106 m, traced mean chord 5.115 m):

  | α | traced T₆₀ (total energy) | receiver sphere, Schroeder, T20×3 | Sabine | Eyring | traced/Eyring | renewal equation on the traced chords | traced/renewal |
  |---|---|---|---|---|---|---|---|
  | 0.05 | 4.049 | 4.059 | 4.111 | 4.007 | 1.011 | 4.050 | 1.000 |
  | 0.10 | 1.993 | 1.992 | 2.055 | 1.951 | 1.022 | 1.990 | 1.002 |
  | 0.20 | 0.962 | 0.961 | 1.028 | 0.921 | 1.044 | 0.958 | 1.004 |
  | 0.30 | 0.615 | 0.611 | 0.685 | 0.576 | 1.068 | 0.612 | 1.006 |
  | 0.50 | 0.332 | 0.332 | 0.411 | 0.297 | 1.119 | 0.330 | 1.006 |

  **The tracer is right and Eyring is the approximation:** Eyring takes the time between hits to be its mean; the chord times vary (standard deviation 59 % of the mean) and the exact decay rate γ solves (1 − α) E[e^{γτ}] = 1 (Jensen: slower than Eyring). At α = 0.7: Sabine +45 %, Eyring −15.7 % against the traced value [M].
  *Pass criteria as written before running: B1 "within 5 % of Eyring" holds for α ≤ 0.2 (4.4 %) and **fails for α = 0.3 (6.8 %) and 0.5 (11.9 %)**; the control "Sabine more than 25 % off at α = 0.5" **missed (23.9 %)**; both are reported and the revised criteria (section 6, SA-2) are: within 2 % of the renewal equation at every α, within 5 % of Eyring for α ≤ 0.2, and the Sabine control at α = 0.7.*
  Energy-as-amplitude loss gives −46 % (control); specular-only walls in the same box give +10.7 % against Eyring and 0.1 scattering +5.2 % (the diffuse assumption's cost; B3).
  The voxel pitch (0.5, 0.25, 0.125 m) changes nothing in a box (ratio 1.044 at all three) and a 2 × 2 × 2 m block inside gives 1.048 (B4). **Air absorption:** with ISO's 4 kHz value (m = 0.0053 m⁻¹ in energy) the traced T₆₀ is 1.578 s against Eyring-with-4mV 1.551 s (+1.7 %), without the term 1.951 s [M, B2].
- **The reverberation field** is stored per **world-snapped probe** (cell 2 to 4 m, a clipmap like the light's): for each probe, 4 096 rays (fixed counter-based RNG: hash(probe cell, ray index)) bounce up to 24 times with the per-band α and s; the energy-time histogram in 4 to 6 bands, accumulated in **fixed-point integers** (exact, order-free), gives T₆₀ per band (fit), the early-to-late ratio and the probe's mean free path.
  The listener's parameters are a trilinear mix of eight probes, so they are a pure function of (world, listener position): no history, no flicker, bit-identical on any thread count. Edits dirty probes within a stated radius (T10-style: "relight equals rebuild").
- **The reverb engine** is a feedback delay network (Jot & Chaigne 1991, AES 90th Convention [S]; Schlecht & Habets on time-varying FDNs [S]): N = 8 lines, per-line per-band decay gains from the probe's T₆₀, γ_i = 10^(−3 m_i / (f_s T₆₀)) [D] (60 dB over T₆₀), a Hadamard mixing matrix; one reverb per listener, fed by per-source sends. Cost ≈ 100 flops per sample **[G]**.
- **Schroeder frequency:** f_s = 2000 √(T₆₀/V) (Kuttruff [S]) = 89.5 Hz for the test room at α = 0.2 (T₆₀ = 0.962 s; the earlier 91 Hz needs T₆₀ = 1.0 s): below it the tracer's statistical field is wrong (room modes), which is what the optional wave rung (section 5.3) is for.

### 2.6 Spatialisation (R1 to R4)

- **Datasets and licences (section 8).** Default **SADIE II** (Apache-2.0 on Zenodo [W]; SOFA and WAV at 44.1, 48 and 96 kHz; about 20 subjects; Armstrong, Thresh, Murphy & Kearney 2018, Applied Sciences 8(11) 2029 [W]) or **MIT KEMAR** (the compact set measured here: 710 directions, 128 taps at 44.1 kHz, elevations −40° … 90° [W]; "provided without any usage restrictions", cite Gardner & Martin 1995, JASA 97(6) 3907 [S for the journal reference]).
- **What the dataset's ITD and ILD are (KEMAR compact, elevation 0, ITD by a 1.5 kHz low-passed 16× upsampled cross-correlation)** [M, `audio_hrtf.py` E1, E2]: ITD 293 µs at 30°, 611 µs at 60°, 703 µs at 90°; Woodworth's (a/c)(θ + sin θ) fits with **a = 10.24 cm and 27.5 µs RMS residual** (my criterion "a in 8 to 10 cm" **failed**: the dummy head with pinnae and shoulders has an effective 10.2 cm; the 40 µs RMS criterion passes).
  ILD (near ear louder, dB): at 90° 5.4 (500 Hz), 5.9 (1 kHz), 7.8 (2 kHz), 9.9 (4 kHz), 19.4 (8 kHz). *My criterion "4 kHz ILD grows monotonically to 90°" **failed** (9.8, 12.6, 9.9 dB at 30°, 60°, 90°): a real head's ILD is not monotone; the criterion was wrong.*
- **A rendering test needs no ears:** convolving noise with the HRIR pair gives an output whose ITD is within 1.4 µs (1/16 sample) of the dataset's and whose 4 kHz ILD is within 0.1 dB (0.08 to 0.10) [M, E3]; with the ears swapped the ITD sign is wrong; **with a constant-power panning law the ITD is 0 and the error equals the dataset's whole ITD (293, 611, 703 µs)** [M]: the control arm that separates "HRTF" from "panning".
- **The cheap tier needs no dataset.** Woodworth's delay with a = 10.2 cm tracks KEMAR's ITD to 28 µs RMS [M] and costs a fractional delay per ear; add a first-order head-shadow shelving filter for the level difference (ILD ≈ 6 dB at 90° from 500 Hz to 2 kHz and ≈ 10 to 19 dB above [M, E2]): this is R1's "panning with ITD". The filter shape is not measured here; **S31-03 measures its error against the KEMAR ILD table before accepting it**.
- **Interpolating between measured directions.** A sample-wise blend of two HRIRs (what a crossfade does) is exact enough near but not far: against the measured HRIR at 60°, blending the directions 10°, 30°, 60° and 120° apart gives an ITD error of −1.4, −5.7, −22.7 and −463 µs **and a 4 kHz level error of −0.4, −3.0, −6.5 and −9.4 dB** (comb filtering) [M, E4]: the level error is the larger problem.
  **Rule: nearest-neighbour (≤ 2.5° off on the 5° grid) for reflections and the diffuse bus; for the direct sound of a moving source interpolate time-aligned (remove the ITD, blend the minimum-phase parts, reinsert the ITD) and crossfade over ≥ 30 ms** [S: Kistler & Wightman 1992; the click criterion of 2.8].
- **Ambisonics as the intermediate (measured).** A real-spherical-harmonic least-squares fit of the HRIR set (ridge 10⁻³; the lower hemisphere below −40° is unmeasured, so free) and read at held-out azimuths [M, E5]:

  | order | channels | ITD error RMS (max) | 4 kHz ILD error RMS | relative HRIR error |
  |---|---|---|---|---|
  | 1 | 4 | 171 µs (295) | 3.95 dB | 0.95 |
  | 2 | 9 | 47 µs (79) | 3.63 | 0.91 |
  | 3 | 16 | 9.2 µs (24) | 4.44 | 0.86 |
  | 5 | 36 | 13.3 µs (27) | 2.85 | 0.75 |
  | 7 | 64 | 7.8 µs (18) | 2.06 | 0.68 |

  Time-domain SH fits without time alignment are a poor reconstruction (the literature's fix is time alignment and a diffuseness constraint: Zaunschirm, Schörkhuber & Höldrich 2018, JASA 143 [S], and magnitude least squares); the measured result is a **lower bound on what a naive intermediate gives**. Use: the diffuse reverb bus at order 1 to 2 (diffuse sound does not need an exact direction), per-path HRIRs for direct and early paths.
- **Headphones versus speakers.** Binaural (HRTF) output is for headphones. For stereo speakers, HRTF without crosstalk cancellation (Atal & Schroeder 1966; Cooper & Bauck 1989 [S]) is wrong; the recommendation is an output switch: **Headphones** (HRTF), **Speakers** (constant-power panning with distance and the reverb, no HRTF; measured above to give the ILD but not the ITD, which is what speakers do naturally), and later 5.1 by VBAP (Pulkki 1997, JAES 45(6) [S]).
- **Cost.** Direct 128-tap HRIR convolution is 2 × 128 MACs per sample per path = 12.3 M MAC/s per path at 48 kHz [D]; 32 paths ≈ 0.4 GMAC/s: a fraction of one core with SIMD **[G]**; on the web (wasm without guaranteed SIMD) cap at 8 convolved paths.

### 2.7 What does not belong

Beam tracing (Funkhouser et al. 1998 [S]: exact and costly in dynamic scenes), full BEM or FEM acoustics, and per-source ray-traced reverberation each frame. Radiosity-style acoustic transfer is the "diffuse cache" of Schissler et al. 2014 [W: named in the search summary of the paper]: useful, **not** needed first.

### 2.8 Clicks and the ramp rule (R1 onwards)

Every parameter the control tick produces (gain, occlusion, band gains, delay, HRIR choice) is a **step** unless the audio side smooths it. Measured: a −20 dB gain change on a 1 kHz tone leaks (energy more than 100 Hz away, dB re the carrier, over a 100 ms window) −16.8 dB for a step, −18.0 for a 1 ms ramp, −24.6 for 5 ms, **−53.8 for 20 ms and −69.0 for 50 ms** (raised-cosine ramps) [M, `audio_signal.py` F2].
**Rule: ≥ 30 ms ramps (to be set by the −60 dB criterion, which 20 ms misses); the delay is moved per sample on the exact trajectory (no ramp needed); an HRIR change is a ≥ 30 ms crossfade.**

---

## 3. Methods, sources and costs

### 3.1 Steam Audio

Apache-2.0 since February 2024 ("the entire Steam Audio codebase, including both the SDK and all plugins" [W, Slashdot/GamingOnLinux/AlternativeTo reports, the repository's LICENSE.md read by an agent: "Apache License, Version 2.0"]), version 4.8.1 [W]. A C API ("usable from … Rust" [W: the docs' sentence]; no Rust crate seen). Windows, Linux, macOS, Android, iOS [W: README]; **WebAssembly not mentioned anywhere I read.**
Direct: distance attenuation, air absorption in 3 bands, directivity (weighted dipole), occlusion fraction (raycast or volumetric), transmission in 3 bands (only for the occluded part). Reflections: real-time ray tracing (docs examples: 4096 rays, 16 bounces, 2 s, order 1 for real time; 32768 rays, 64 bounces, order 2 baked), convolution, parametric and hybrid reverb, baked probes; pathing round obstacles on baked probes. Ray-tracer backends: built-in (multithreaded CPU), Embree (x86 CPU), Radeon Rays (OpenCL), custom callbacks [W]. Ambisonic order N has (N + 1)² channels [W].
**Why it is a reference and not a dependency:** (a) its scene is a triangle mesh: a second world to keep in step with the voxel one (edits, LOD, bodies), against the plan's "no second world"; (b) no documented web build; (c) its reflections are stochastic, and whether they are bit-reproducible across thread counts is **not documented** [W: not found]; (d) **the default HRTF's source and licence are not stated** in the pages read: flagged; (e) a native-only comparison oracle is possible (a dev tool, not shipped).

### 3.2 Project Acoustics (Triton)

Precomputed wave simulation on a probe grid, parameters per source–listener pair (occlusion/obstruction, wetness, decay time, arrival direction), played back with a small set of perceptual parameters (Raghuvanshi & Snyder, "Parametric wave field coding for precomputed sound propagation", ACM TOG 33(4), SIGGRAPH 2014, article 38, doi 10.1145/2601097.2601184 [W]; the earlier "Precomputed wave simulation for real-time sound propagation of dynamic sources in complex scenes", SIGGRAPH 2010 [S]).
The repository `microsoft/ProjectAcoustics` is **archived (1 July 2024, read-only)**; its README's latest dated item is 17 November 2022 (version 2022.1); code is MIT, documentation CC-BY-4.0; the runtime and plugins are distributed as downloads whose licence I did not read [W]. A forum post and an Unreal Marketplace listing say downloads end on some channels, **with no official date found** [W: unconfirmed].
**Not an option as a product** (static geometry, cloud bake, archived). **Its interface is the right one**: per-band occlusion, wet level and decay per place: which is what the probe field of section 2.5 computes at run time and incrementally, so an edit does not invalidate a bake.
Adaptive rectangular decomposition (Raghuvanshi, Narain & Lin, "Efficient and accurate sound propagation using adaptive rectangular decomposition", IEEE TVCG 15(5) 2009 [S, venue not confirmed in the search]; "close-to-Nyquist grids, with as few as 3 points per wavelength … 10 to 100 times faster than FDTD" [W]) and FDTD (Hamilton & Bilbao 2017, IEEE/ACM TASLP 25(11) [W]) are the wave-solver candidates (section 5.3).

### 3.3 Resonance Audio, GSound, others

- **Resonance Audio** (Google, March 2018): Apache-2.0, "standalone library and engine plugins, VST, tutorials, examples" [W]; ambisonic encoding/decoding (ACN/SN3D), a shoebox-room reverberation (an analytic Sabine-like model of room size and wall materials, not general geometry [S]), HRTFs included (provenance unverified). A reference for ambisonic bus handling.
- **GSound** (Schissler & Manocha, "GSound: Interactive Sound Propagation for Games", AES 41st International Conference, 2011 [W: the paper is hosted at gamma.cs.unc.edu]): specular and diffuse reflections and diffraction on triangle scenes; the 2014 paper (verified) adds high-order diffraction and a diffuse cache; Schissler & Manocha, "Interactive sound propagation and rendering for large multi-source scenes", ACM TOG 36(4) 2017, DOI 10.1145/3072959.3126830 [S; volume and DOI per the review of PR 422's Crossref check] is the many-source design: the **source clustering** that section 7 re-creates as a source tree.
- **Savioja & Svensson**, "Overview of geometrical room acoustic modeling techniques", JASA 138(2) 708–730, 2015, doi 10.1121/1.4926438 [W]: the survey I used for the method names (image source, ray tracing, beam tracing, radiosity, diffuse rain); not re-read beyond its abstract here.
- **Voxel games.** *Teardown* (Tuxedo Labs): **no documentation of its audio found**; the game's own FAQ says only that the renderer is voxel ray tracing [W]: nothing citable. **Sector's Edge / Vercidium**: "Experimentation with raytraced audio, which sends rays outwards from the player to determine reverb properties and muffles occluded sounds" [W: vercidium.com blog, 25 May 2022]: the same two ideas as R2 and R3 here; a write-up on Igor's Lab ("Raytracing for the ears", via search result, **not read**) and Roblox developer-forum posts (reverb from "the average ray's travel distance, final reflectance coefficient and amount of bounces" [W: search summary only]) show the same family of methods. A Google patent (US10293259B2, "Control of audio effects using volumetric data") describes a "clear-voxel distance" obstruction [W: search summary only]. **I did not find a game that publishes its tracer's error against a closed form; that is what the criteria below add.**

### 3.4 Output, threads and the dependency rule

- **Native: `cpal`** (RustAudio): Apache-2.0; WASAPI by default on Windows, ASIO/JACK optional (ASIO's SDK has separate terms) [W]. It earns its place (the only maintained cross-platform output crate I know of); cpal 0.18 appears to have an **AudioWorklet host** (`src/host/audioworklet`, from a docs.rs source path in the search results [W: path only, **not read**]), which would let one crate cover native and web: **confirm before S31-09**.
  The DSP crate has **no I/O dependency**: it exports `render(state, n0, out)`; `cav-app` owns the device (cpal) and the web glue.
- **Web Audio.** `AudioWorklet` processes 128-frame render quanta ("3 ms at 44.1 kHz" budget per quantum [W: Chrome's AudioWorklet design-pattern article]); a regular Web Audio node works on 128 frames; a Wasm DSP with a different block size needs a ring buffer; messaging has latency and allocation costs, which is why the article recommends a `SharedArrayBuffer` ring, **which Cavendish's pages cannot use** (no cross-origin isolation) [R, `web-build-and-pages.md`]. The 1.1 spec's variable `renderQuantumSize` exists in Emscripten's and cpal's code paths as a feature test with a fall-back to 128 [W].
  Design consequence: the **audio plane** (the DSP) runs in the worklet as its own Wasm instance, compiled synchronously inside the worklet scope or instantiated from bytes passed in `processorOptions` [W]; the **control plane** (the tracer) runs in the main Wasm and **posts a parameter snapshot per tick** (≈ 4 KB per 21 ms for 64 sources: [D] 64 × 16 floats) by `postMessage`. No shared memory is needed: that is the point of keying the stream by tick.
- **Why CPU, not GPU.** (i) The outputs are a few hundred numbers per tick: a GPU readback would cost more than the tracing; (ii) the 1660 SUPER is busy rendering and WebGPU readback is asynchronous; (iii) **integer accumulation is deterministic on a CPU in any order and on a GPU only with integer atomics**: a later GPU probe fill is possible with `atomicAdd` on `u32` fixed-point (commutative, so bit-identical) [D]; it is not needed first.
- **Latency budget [G].** Control tick 1 024 samples = 21.3 ms; DSP block 128 samples = 2.67 ms; WASAPI shared mode ≈ 10 ms; so a *source move* is heard after ≈ 35 to 50 ms and an *event* (an impact) after the next block plus the device buffer ≈ 15 to 25 ms native (the event's sample index is fixed by simulation time, so the *content* is deterministic; only when it plays depends on the device); web: add the browser's output latency (browser-dependent, not measured). Software latency is testable exactly: a unit impulse at input sample n appears at output sample n + L with L an integer the design states (SA-7).

---

## 4. One source, two consumers

The owner's rule: what the listener hears may be traced or faked, but a source still *physically acts*. The design has **one `SoundSource`** and **two consumers that read it, never each other**.

### 4.1 The source object

```
SoundSource {
  id, attach: World | Body(id) | Emitter(id),     // pose from the scene; a body's pose is exact in time
  power: [W per band],       // acoustic power W (watts) in bands: 6 octave bands 63 Hz..2 kHz + 4 kHz, 8 kHz  (the ears band)
  infra: [W per band],       // W in 0.125, 0.25, ..., 32 Hz octaves (the physics band; 0 for most sources)
  directivity: Monopole | Dipole{weight, axis} | Cardioid | Table,        // as the weighted dipole of Steam Audio [W]
  generator: Sample(id) | Tone{f} | Noise{colour} | Modal(body, strike) | Engine{rpm,...} | Wind{...} | ...,   // a PURE FUNCTION of the sample index
  gain_law: Free | Ground,   // free field or a source on the ground (an image doubles the pressure: +6 dB, a measured fact of acoustics [S])
}
```

The generator gives the waveform at 48 kHz, **normalised so its band powers equal `power`** (a unit test, SA-15a). Both consumers take their power from that one object:

### 4.2 Consumer A: the perceptual renderer for ears

20 Hz to 20 kHz: sections 2 and 9. Needs the *fine structure* (phase), the full-rate waveform, directions, delays.

### 4.3 Consumer B: the physical coupling

Needs only what the world and the towers can respond to: the *low-frequency band-limited pressure* (0 to 50 Hz at 200 Hz sampling) and, for structure, the *force* a source puts on its support. Three effects, in order of size.

**(a) Density perturbation of the air, δρ = p/c².** For an adiabatic perturbation of an ideal gas the derivative of the isentrope ρ(p) = ρ₀(p/p₀)^(1/γ) at 1 Pa is 8.4875 × 10⁻⁶ kg m⁻³ and 1/c² with c = √(γp₀/ρ₀) = 343.25 m/s is 8.4875 × 10⁻⁶: agreement to 1 × 10⁻⁸ [M, `audio_coupling.py` G1]; 1 Pa is 7.05 × 10⁻⁶ of ρ₀, which at constant pressure is **2.07 mK**, the fluids note's number [R, M]. The isothermal law (Newton's wrong c) is a factor γ = 1.4 off (the control).
**Newtonian noise of a point source, exactly.** The outgoing spherical wave p = (A/r) cos(ωt − kr) makes a spherically symmetric δρ, so the shell theorem gives the acceleration at distance d **exactly**: g = G M(<d)/d², M(<d) = (4π/c²) ∫₀ᵈ p r² dr, and the field gradient **including the local density at the receiver** (the first draft left this term out, which the review of PR 422 found): radially T_rr = dg_r/dd = 2GM/d³ − 4πGρ(d), transversely T_tt = −GM/d³, with T_rr + 2T_tt = −4πGρ (Poisson). A central finite difference of the shell field equals T_rr to ≤ 5 × 10⁻⁶ of its amplitude and the trace identity holds to 10⁻¹⁷; the draft's 2GM/d³ alone is wrong by 0.35 to 16 of the amplitude at the phases tested [M, G2b]. An independent integration centred on the receiver (2-D quadrature in r′ and polar angle) agrees to within 0.23 % of the amplitude (0.003 % to 0.23 %) at d = 3λ, λ/4 and λ [M, G2]; a constant (DC) pressure offset would make M grow as d³ (ratio 8.0 for d = 20 m vs 10 m: the control, which is *not* what a wave does).
The tower pair differences two accelerations 5 m apart: that is the gradient times 5 m only while k·5 m ≪ 1, so for audible tones the phase is also bounded by 2|g|·k_eff T² (the 2|g| column) and the smaller of the two is used. The table gives the larger of the radial and transverse gradients (the instrument's own component depends on the geometry). Through the instrument (2.40 × 10¹⁰ rad per s⁻²; weight `sinc²(πfT)`, the envelope 1/(πfT)² above 1/T since the nulls at multiples of 1.37 Hz are an artefact of a tone sitting exactly on one) [M, G3]:

| source | f | d | p_rms | gradient T_rr, T_tt | phase before weight (min of gradient and 2\|g\| bound) | weight | **phase** | **/ one shot (5 × 10⁻⁵ rad)** |
|---|---|---|---|---|---|---|---|---|
| 94 dB tone | 1 kHz | 3 m | 1 Pa | 1.0 × 10⁻¹⁴, 1.9 × 10⁻¹⁶ s⁻² | 5.4 × 10⁻⁶ (bound; gradient 2.4 × 10⁻⁴) | 1.9 × 10⁻⁷ | 1.0 × 10⁻¹² | 2 × 10⁻⁸ |
| 94 dB tone | 50 Hz | 3 m | 1 Pa | 8.0 × 10⁻¹⁵, 4.1 × 10⁻¹⁵ | 1.2 × 10⁻⁴ (bound) | 7.6 × 10⁻⁵ | 8.9 × 10⁻⁹ | 2 × 10⁻⁴ |
| 120 dB speaker | 1 kHz | 1 m | 20 Pa | 2.0 × 10⁻¹³, 1.1 × 10⁻¹⁴ | 1.1 × 10⁻⁴ (bound; gradient 4.9 × 10⁻³) | 1.9 × 10⁻⁷ | 2.1 × 10⁻¹¹ | 4 × 10⁻⁷ |
| 120 dB subwoofer | 40 Hz | 1 m | 20 Pa | 4.9 × 10⁻¹⁴, 9.9 × 10⁻¹⁴ | 9.5 × 10⁻⁴ (bound) | 1.2 × 10⁻⁴ | 1.1 × 10⁻⁷ | **2 × 10⁻³** |
| lorry, L_W 110 dB [G] | 63 Hz | 10 m | 0.18 Pa | 1.8 × 10⁻¹⁵, 1.7 × 10⁻¹⁶ | 1.6 × 10⁻⁵ (bound) | 4.8 × 10⁻⁵ | 7.8 × 10⁻¹⁰ | 2 × 10⁻⁵ |
| aircraft overhead, L_W 140 dB [G] | 100 Hz | 300 m | 0.19 Pa | 1.9 × 10⁻¹⁵, 3.5 × 10⁻¹⁸ | 1.0 × 10⁻⁵ (bound) | 1.9 × 10⁻⁵ | 1.9 × 10⁻¹⁰ | 4 × 10⁻⁶ |
| infrasound | 1 Hz | 100 m | 1 Pa | 5.8 × 10⁻¹⁵, 4.6 × 10⁻¹⁵ | 1.4 × 10⁻⁴ | 0.11 | 1.5 × 10⁻⁵ | **0.30** |
| infrasound | 0.1 Hz | 100 m | 1 Pa | 6.1 × 10⁻¹⁶, 5.0 × 10⁻¹⁵ | 1.2 × 10⁻⁴ | 1.0 | 1.2 × 10⁻⁴ | **2.4** (radial alone: 0.3) |

(The lorry and aircraft power levels are my assumptions [G]; replace them with measured data before quoting. The plane-wave reference of `gradiometer-environment.md` row 19, 3.6 × 10⁻¹⁵ s⁻² per Pa = 8.6 × 10⁻⁵ rad per Pa unweighted, is within a factor 3 of the spherical-wave entries at 1 Hz: consistent.
Harms 2015, Living Rev. Relativ. 18:3 (Terrestrial gravity fluctuations; Eq. 143, 171 for the infrasound term) [R: read per `gradiometer-environment.md`]; Fiorucci, Harms, Barsuglia, Fiori & Paoletti 2018, Phys. Rev. D 97, 062003 (arXiv 1801.04564) [W: abstract via search]; Junca et al. 2019 [R]; Carlton et al. 2024, arXiv 2412.05379 on atmospheric NN [R: abstract]; Saulson 1984, PRD 30, 732; Creighton 2008, CQG 25, 125011 [S].)
**Conclusion:** the physical consumer matters for **infrasound sources and for low-frequency structure**, not for anything audible above ≈ 50 Hz, where the 94 to 120 dB audible cases are 10⁻⁸ to 2 × 10⁻³ of a shot (the 40 Hz subwoofer the largest; without the 2|g| bound the 1 kHz cases rise by 20 to 45 times, still ≤ 2 × 10⁻⁵ of a shot). It must still *be there*: the owner's rule, a measured null result, and a path for wind, explosions, large machinery and aircraft infrasound. The default: **physics on for sources with non-zero `infra` power or a structural force; the audible bands carry no physics cost.**

**(b) Structural excitation.** One acoustic power, W, chains to a force: the radiated power of a small source W = ρω²Q²/(4πc) (Q the rms volume velocity) gives Q, the cone excursion Q/(ωS_d) and the reaction force m_c ω² x. For a subwoofer with S_d = 0.05 m², m_c = 0.1 kg: **W = 1 W at 40 Hz is 109.1 dB at 1 m, a 26.8 mm excursion and a 169 N force on the floor** (W = 10 mW: 16.9 N) [M, G5b]. A thick floor's point mobility (Cremer, infinite plate, Y = 1/(8√(B m″)) [S]) is 1.25 × 10⁻⁶ (m/s)/N for 200 mm concrete, so 100 N gives 1.25 × 10⁻⁴ m/s and a 0.5 µm displacement at 40 Hz; power into the floor is 1.8 % of W (an upper bound for a cabinet with no isolation) [M].
The gradient of the flexural wave's surface layers is bounded by Γ ≈ 2πGρu (h/ℓ)/ℓ with ℓ = λ_b/2π: **1.2 × 10⁻¹³ s⁻², 2.9 × 10⁻³ rad before the weight; 3.4 × 10⁻⁷ rad (0.7 % of a shot) at 40 Hz, 5.5 × 10⁻⁶ (11 %) at 10 Hz, 2.2 × 10⁻⁵ (44 %) at 5 Hz** for 100 N [M, G5; D, an order of magnitude only]. A speaker does not radiate at 5 Hz, but footfalls and machinery put force there: this is where the S28 modes (elastic-solids.md §§ on the modal read [R]) take over: the force enters as a harmonic load on the FE floor, the modal read gives the towers' phase through the existing `δa = GΣρΔV[u − 3(e·u)e]/|r−r₀|³` (Harms 2019 Eq. 45 as quoted in `elastic-solids.md` [R]). No new physics beyond S28.
**(c) The reverse direction: vibration makes sound.** A struck object radiates from its modes (van den Doel & Pai 1998, "The sounds of physical shapes", Presence 7(4) [S]; James, Barbič & Pai 2006, "Precomputed acoustic transfer: output-sensitive, accurate sound generation for geometrically complex vibration sources", ACM TOG 25(3) 987–995 [W: verified; modes linked to equivalent multipole sources]; Zheng & James 2010, "Rigid-body fracture sound with precomputed soundbanks", ACM TOG 29(4) [W: verified; the review of PR 422 corrected 29(3), a slip of mine]; Zheng & James 2011, "Toward high-quality modal contact sound", ACM TOG 30(4) [S: not confirmed in this session's searches]; Chadwick, An & James 2009 "Harmonic shells" [S: appears in the search results' titles only]).
With the S28 modes (ω_k, φ_k, a damping ratio per mode), a contact impulse J at a node excites q̇_k(0) = φ_k(s) J: the **completeness** Σ_k φ_k(s)² = (M⁻¹)_ss holds to 4 × 10⁻¹⁶ [M, `audio_modal.py` H4], so the modal energy never exceeds ½ J²(M⁻¹)_ss: a built-in energy bound (control: unlimited mode amplitudes).
Radiated power per mode, W_k = ρ c σ_k S ⟨v_k²⟩ (radiation efficiency σ_k; ≈ 1 above the coincidence frequency, small below for a plate [S: Cremer & Heckl, *Structure-Borne Sound*]), makes each modal source a `SoundSource` with a band `power`: **the same object, the same two consumers.**

**What the stand-in measures (a 0.6 × 0.4 × 0.002 m steel plate, 5-point finite differences of the biharmonic operator, a stand-in for the voxel FE K, M)** [M, `audio_modal.py`]:
H1 the first ten modes against the closed form f_mn = (π/2)√(D/m″)((m/a)² + (n/b)²): **−0.17 % for (1,1) up to −1.75 % for (1,3)** at dx = 2 cm (my criterion "1 %" **failed** for modes 7 to 10), −0.44 % at dx = 1 cm (error falls 4.0×: second order); a 10 % thickness error moves mode 1 by +9.8 % (control). H2 synthesis against Newmark time integration of the same system: **−56.6 dB** over the first 0.1 s after a 2 kHz low-pass (my first run read −21.9 dB because the reference was stepped at the audio rate: the integrator's period elongation, not the synthesis; the reference now runs at 8× rate); a three-mode synthesis is −13.8 dB (control).
H3 spectral peaks sit within one 1 Hz bin of the *discrete* eigenfrequencies; a strike on the nodal line x = a/2 removes every even-m mode by 71 to 116 dB (generic strike: −6 to −73 dB). H4 above. *The test pattern the S31 task uses; the engine's FE modes replace the finite-difference ones.*

### 4.4 Energy consistency

The two consumers share W: **(i)** the generator is normalised to `power`; **(ii)** B's pressure is p_rms = √(ρcW/4πr²)·directivity, and the sphere integral returns W [M, G4, 6 digits; control: peak instead of rms is 2× energy]; **(iii)** the force on the support comes from the same W through Q (section 4.3b) and is checked against the floor's power budget; **(iv)** a modal source's W_k comes from the mode's own energy.
Bands: ears 20 Hz to 20 kHz; physics 0 to 50 Hz; they overlap at 20 to 50 Hz, where the tower weight is 1.2 × 10⁻³ at 10 Hz and 7.6 × 10⁻⁵ at 50 Hz [R]. The generator is band-split once; each band's power is spent once.
**"Physics off" must be a strict no-op:** the coupled density sidecar and the structural load are absent, and the readings are *bit-identical* to a build that has no audio (SA-15d). The default for audible-band sources is *off* because the measured effect is below 10⁻⁶ of a shot.

---

## 5. Coupling to the air simulation (later rungs, after S8–S10 and S13)

The air solver is incompressible low-Mach at Δt = 0.05 s: it holds no waves shorter than 40 c Δt ≈ 690 m and has a Nyquist frequency of 10 Hz [R, `fluids.md` §8]. So **the solver is the medium, not the field.**

### 5.1 What the tracer takes from the air

- **Sound speed** c = 331.3 √(1 + T/273.15): 343.21 m/s at 20 °C, **0.585 m/s per kelvin** [M, `audio_air.py` A3]. A 5 K hot plume across a 20 m path shifts arrival by Δt = dΔc/c² ≈ 0.5 ms: ITD-sized [D].
- **Convection:** in a moving medium the effective speed along a ray is c + u·n (valid for u ≪ c): 5 m/s of wind over 100 m moves arrival by 4 ms [D].
- **Refraction.** Rays bend toward lower effective speed (Snell: d θ/ds = −(dc/dz) cos θ / c); in a linear profile every ray is a circle of radius c₀/|g|. My eikonal stepper (RK4, 0.25 m) lands within **5 × 10⁻¹³ m** of the closed-form arc at 300 m for g = ±0.5 s⁻¹ and within 4 × 10⁻¹² m at 1 km for g = 0.05 s⁻¹ [M, A4]. Sizes [M, A5]:

  | gradient | R = c/g | bend over 20 m | bend over 500 m |
  |---|---|---|---|
  | 1 K/m (an extreme plume) | 572 m | 35 cm | ~ 220 m (not small: the arc formula z ≈ L²/2R is only indicative here) |
  | 0.1 K/m (a stratified hall) | 5.7 km | **3.5 cm** | 22 m |
  | wind shear 0.2 s⁻¹ (windy day near ground) | 1.7 km | 12 cm | **73 m** |
  | wind shear 0.02 s⁻¹ | 17 km | 1.2 cm | 7 m |

  **Indoors, refraction is below a voxel (10 cm) and not worth tracing.** Outdoors upwind, rays curve up and leave a **shadow zone** beyond d ≈ √(2R)(√h_s + √h_r) (source and receiver heights h_s, h_r) [D, standard geometry of an arc over flat ground]: **165 m** for R = 1.7 km and 2 m heights, a clearly audible effect beyond it. Downwind the rays curve down and reinforce.
- **Absorption** needs T, relative humidity and pressure. The air sim has T; humidity is not a field (S13's moist air is not planned), so use a scene constant RH and p. Over 0 to 35 °C the 1 kHz absorption spans 4.1 to 7.4 dB/km and 4 kHz 23 to 49 dB/km [M]: inside a probe's reverb it moves T₆₀ by up to 20 % at 4 kHz [M, B2].
- **Sharing structures.** The tracer never reads the fluid octree directly. It reads a **medium clipmap**: a world-snapped, listener-centred 64³ × (T, u, v, w) in `f16` (2 MB a level) at 1 to 2 m cells, resampled from the adaptive fluid grid every few simulation steps, a pure function of the fluid state at the tick (the light clipmap's rules). Solid cells and materials still come from the world octree's occupancy via the shared ray query. **There is no second world:** one occupancy, one palette, one medium sampled from the one solver.
- **Cost.** A curved ray steps at ≥ ½ voxel with a trilinear fetch (≈ 20× a DDA step) and is used only for rays longer than ~100 m and only when the clipmap's gradient exceeds a threshold; otherwise the straight DDA runs. Switched off (uniform T, u = 0) the curved path must reduce to the straight one **bit for bit** (SA-13).

### 5.2 Aeroacoustic sources from the flow

- **Lighthill's analogy** (Lighthill 1952, Proc. R. Soc. A 211, 564; Curle 1955; Ffowcs Williams & Hawkings 1969 [S]) turns the *resolved* Reynolds stress ρu_iu_j into a quadrupole source. At 5 cm cells and Δt = 0.05 s the resolved flow has **no energy above 10 Hz**, so integrating it gives no sound. The jet law I ∝ ρ₀U⁸D²/(c⁵r²) [S] shows the scale: a 0.3 m vent at 5 m/s has M = 0.015 and a radiated power ≈ ρU³D² × 10⁻⁴ × M⁵ ≈ 10⁻¹² W (L_W ≈ 0 dB) [D, K = 10⁻⁴ is a textbook guess]: **inaudible**; real vent noise is the fan and the grille, not the jet.
- **Subgrid turbulence:** Proudman's isotropic-turbulence result gives the acoustic power per unit volume as P = α ρ ε M_t⁵ with α ≈ 13 [S: Proudman 1952] from the solver's own ε and k: for a strong indoor turbulence (u′ = 0.3 m/s, ε = 0.01 m²/s³) it is 10⁻¹⁶ W/m³ (inaudible); for a 10 m/s wind (u′ = 1 m/s) 5 × 10⁻¹² W/m³ and ≈ 5 µW over 10⁶ m³ (L_W ≈ 67 dB) [D]. **Wind noise at the ear is mostly the *local* hydrodynamic pressure on the listener, not radiated sound.**
- **Recommended: models keyed by resolved flow, none by Lighthill integral.** (i) *Aeolian tones:* a thin obstacle (a pole, a wire, an edge of the voxel body) of width d in a local flow U sounds at f = St U/d, St ≈ 0.2 for Re ≈ 300 to 10⁵ [S: Strouhal; Williamson 1996 review] (a 0.1 m pole at 10 m/s: 20 Hz; a 3 mm wire: 670 Hz); the amplitude scales as a dipole ∝ ρU²·d·(span/r)… (the constant is not verified here: S31-14 fits it to a published case). (ii) *Wind noise* as broadband noise shaped by the local U and u′ at the listener. (iii) *Fans and vents* from the specific sound power law L_W = K_W + 10 lg Q + 20 lg Δp [S: the standard fan-noise rule, constants not verified] with the flow rate Q read from the solver. (iv) *Flames, water* are sample or procedural sources keyed to the S10/S13 state.
- **Pass criteria (later):** the tone frequency equals St U/d within 5 % over a sweep of U; **zero flow gives silence exactly** (control: a noise floor leaks); the source's W lands in `power` and the energy chain of section 4.4 holds.

### 5.3 Is a separate low-frequency wave solver worth it?

Room modes below the Schroeder frequency (about 90 Hz for the test room), bass build-up in corners and diffraction of long waves round building corners are *not* statistical; ray tracing cannot give them.
**FDTD sizing [D, G].** Leapfrog stability dt ≤ h/(c√3); at f_max = 250 Hz and 10 points per wavelength h = 0.137 m, dt = 0.23 ms, 4.3 k steps/s. A listener-local box of 128³ cells (17.5 m a side) is 2.1 M cells: ≈ 30 flops a cell → 2.7 × 10¹¹ flop/s and ≈ 12 B a cell ≈ 108 GB/s of traffic, a third of the 1660 SUPER's 336 GB/s peak [S: from memory, not checked]; **at the town scale it is not affordable**. ARD (3 points per wavelength) lowers the cell count by ~ 40 [W: "10 to 100 times faster than FDTD"] but is an FFT scheme on rectangular partitions, a heavier build.
**Recommendation:** not in the first slice. A **listener-local clipmap box** (the same world-snapped rules) with FDTD on the GPU, boundaries from the same occupancy plus a per-band frequency-independent admittance from `absorption`, handling ≤ 250 Hz, crossing over to the tracer at f_s with a stated level continuity. **It breaks the bit-exact promise across devices** (GPU float stencils), so it is flagged for the owner: allowed only as an optional rung with a same-device determinism test and a CPU reference on a small grid. Project Acoustics' bake is the alternative for *static* worlds and is wrong for an editable one (section 3.2).
**Criteria (later):** the first six modes of a box room within 1 % of f = (c/2)√(Σ(n_i/L_i)²); a crossover continuity of ±1.5 dB across the crossover band (control: no crossover, ±6 dB); bit-identical on the same device across two runs.

### 5.4 The physical source coupling into the grid

For the physical consumer the infrasound field is smooth over tens of metres (λ ≥ 7 m at 50 Hz); it needs no 5 cm grid. Two routes: (1) **kinematic**, the closed-form free-field and ground-image fields at the towers (Harms's own approach: "not a single simulation of Newtonian noise has been carried out that could not have been done with a kinematic simulation", quoted in `elastic-solids.md` §1 [R]); (2) a coarse FDTD box (1 to 2 m cells, dt = 3 ms, 10⁶ cells, ≈ 10 GFLOP/s [D]) feeding δρ = p/c² into the octree's mass moments as a signed sidecar (the Summary's absolute moments already bound signed sums [R, `voxel/summary.rs`]). **Route 1 first.**

---

## 6. Determinism and tests without ears

### 6.1 The real-time thread and the rules

1. **The sound stream is a pure function of (scene, event log, listener track, sample index).** Every parameter is computed on the **control tick** (1 024 samples) from the world at that tick's simulation time; the audio thread consumes a snapshot *keyed by tick index*.
2. **A fixed internal block (128 samples) and a ring buffer** between the DSP and the device callback. Measured: the same bytes for device callback sizes 64, 128, 480, 1 000 and a random sequence of 40 sizes in 1…1 500, **and identical twice** [M, `audio_signal.py` F3 (a), (b)]. Controls: a partitioned FFT convolver at block 128 against 256 is *not* bit-identical (max difference 2 × 10⁻¹⁴); float32 against float64 differs by 6 × 10⁻⁸; a sum of 64 sources in two orders is not bit-identical (3 × 10⁻¹⁴) [M, (c), (d), (e)]: so the **internal block is a constant of the design, the source sum has a fixed order, and cross-thread sums are fixed-point integers.**
3. **Work budgets are in work units, never milliseconds.** The tracer's per-tick budget is a ray count; refinement of a probe uses a fixed schedule (probe at level k uses rays [0, n₀ 2ᵏ), a pure function of the world and k).
4. **Counter-based randomness** (hash of probe cell and ray index), never a shared stream.
5. **Arithmetic:** `+ − × ÷ √` only on the sound path where bit identity across native and Wasm is promised (as T14 of the emitter note); `sin`, `cos`, `exp` come from the project's own polynomial or table routines, because libm differs by platform.
6. **What is promised:** bit-identical **offline** render (`cav audio render`, writes a WAV) on any thread count, between native and Wasm; and the **live** stream is identical to it *when every tick arrived on time*. A late tick (the control plane overran) holds the last parameters, is **logged as an event**, and the live output may then differ; that is the one place a real-time device may depart from the log.

### 6.2 Criteria and control arms

Each criterion was written before measuring. *Status:* **M** measured here (numbers cited above); **new** specified, to be measured by the task named.

| # | Property | Pass criterion | Control arm (must fail) | Status |
|---|---|---|---|---|
| SA-1 | **Free field and air absorption** | level at 10 distances 1 to 200 m equals 20 lg(r₀/r) − αr to 0.05 dB; band α within 3 % or 0.05 dB/km of ISO 9613-1 at 63 … 8 000 Hz for 0, 10, 20, 35 °C and 30, 70 % RH | intensity-law 1/r (3.01 dB per doubling); no nitrogen term (−20 % at 4 kHz); RH as a fraction (−69 %) | M (A1–A3) |
| SA-2 | **Closed-room decay** | traced T₆₀ within 2 % of the renewal equation on the traced chords at α ∈ {0.05, 0.1, 0.2, 0.3, 0.5} (measured 0.0 to 0.6 %) and within 5 % of Eyring for α ≤ 0.2 (measured 1.1, 2.2, 4.4 %); a receiver-sphere Schroeder T20 × 3 within 1 % of the total-energy value (measured ≤ 0.7 %) | Sabine at α = 0.7 off by > 25 % (measured +45 %); energy-as-amplitude (−46 %); a specular-only empty box (+10.7 %) must differ from the diffuse value by > 5 %; at S31-06 also non-Lambert bounces at α = 0.5 must differ from the Lambert value by > 5 % | M (B1–B4) |
| SA-2b | **Stair-step normals** | a 30° sloped wall of 0.1 m voxels: at 125 Hz the reflected energy peaks within 5° of the mirror direction about the true normal; at 2 kHz it is spread (scattering ≥ 0.5) | reflecting about the stair normal: energy at ±60° from the mirror direction | new (S31-06) |
| SA-3 | **A wall of known transmission loss** | the transmitted band level through a slab of known m″ below f_c/2 equals the mass law (E, ν, ρ, h) within 0.5 dB per band; f_c within 2 % of c²/2π √(m″/B) | half-space impedance only (28 dB off for 200 mm concrete at 500 Hz); the `max_tl` cap absent (a thick wall must not exceed 60 dB: a door opened must raise the level by ≥ 30 dB) | M for the formulas (C1–C3) |
| SA-4 | **Diffraction** | the engine's edge loss equals A(v) within 0.2 dB paraxially (measured 0.17 dB) and within 3 dB of an independent Kirchhoff integral for slots ≥ 3 λ beyond one Fresnel zone (measured ≤ 2.1 dB); arrival delay equals the path difference over c | no diffraction (geometric: −∞ clamped); the √N parameter (3 dB off) | M for the reference (D1–D5), new for the engine (S31-05) |
| SA-5 | **HRTF reproduces the dataset's ITD and ILD** | noise rendered through the pair: ITD within 1/16 sample (1.4 µs), 4 kHz ILD within 0.1 dB (measured 1.4 µs and 0.08 to 0.10 dB); ITD vs azimuth within 30 µs of the dataset | ears swapped (sign error); constant-power panning (ITD error 293 to 703 µs); the HRIR set with the 4 kHz ILD > 1 dB wrong | M (E1–E4) |
| SA-5b | **Ambisonic bus** | order-3 binaural decode of a point source: ITD within 15 µs of the direct HRIR, order 1 ITD error > 100 µs (measured 171 µs RMS) so the test can tell them apart | an order-1 direct path | M (E5), new for the engine |
| SA-6 | **No clicks** | a −20 dB gain change leaks ≤ −60 dB (energy > 100 Hz from a 1 kHz tone, 100 ms window) with ramps ≥ 30 ms (measured −69 dB at 50 ms); a source swept through all HRIR directions at 360°/s: same bound | a step (−16.8 dB); a 20 ms ramp (−53.8 dB) fails; nearest-sample delay | M (F2), new for HRIR |
| SA-7 | **Bit identity and latency** | byte-identical for callback sizes 1 … 1 500, two runs, 1, 2, 6 threads; offline equals live-on-time; an impulse at sample n appears at n + L (L stated) | partitioned FFT convolver blocks 128/256 (not identical); unordered source sum; float32 vs float64 | M (F3) |
| SA-8 | **Doppler** | f_obs = f c/(c + v_r) within 0.2 Hz; delay-line error ≤ −60 dB at 1 kHz and ≤ −40 dB at 6 kHz with cubic interpolation (measured −106, −44) | nearest-sample (−28.5/−13.0), linear at 6 kHz (−25.2) | M (F1) |
| SA-9 | **Probe field is a pure function** | the probe values equal the values from any other build order and thread count, bit for bit; the listener's reverb parameters at a position equal those from any path to it; after 100 random edits the field equals a fresh build | a probe field that depends on the previous listener position; float atomic accumulation in thread order | new (S31-06) |
| SA-10 | **FDN reverb decay** | the FDN's measured T₆₀ per band within 5 % of the target (Schroeder integral, T20 × 3) | line gains not matched to the line lengths (> 20 % off) | new (S31-06) |
| SA-11 | **Echo** | a flat wall at 40 m: a tap at 2d/c = 233 ms ± 1 sample, level within 1 dB of the image source 20 lg(1/(2d)) + 10 lg(1 − α); direction within 3° | the tracer without the fan (no tap) | new (S31-07) |
| SA-12 | **Source tree** | flux sums of the integer summaries equal the leaf sums exactly through every level; the cut's unshadowed level within ε of the all-leaf sum, including two equal sources at opposite corners of a node; the cut is a pure function | summary averaged in float (order-dependent); geometric-centre summary (error ∝ s/d, not (s/d)²) | new (S31-08) |
| SA-13 | **Medium coupling** | RK4 ray in a linear c(z) lands within 10⁻⁹ m of the closed-form arc (measured 5 × 10⁻¹³ m); the shadow-zone distance equals √(2R)(√h_s + √h_r) within 3 %; c(T) within 10⁻⁴ of 331.3 √(1 + T/273.15); coupling off (uniform T, u = 0) is **bit-identical** to the uncoupled tracer | a straight ray in a gradient (69 m off after 300 m at g = 0.5); the sign of the Snell bending flipped | M (A3–A5), new for the engine (S31-13) |
| SA-14 | **Aeroacoustic** | Aeolian tone f = St U/d within 5 % over U ∈ [2, 20] m/s; zero flow gives exact silence | a constant tone independent of U; a noise floor at zero flow | new (S31-14) |
| SA-15 | **Source and world agree** | (a) the generator's band powers equal `power` to 1 %; (b) δρ of a plane wave = p/c² to 10⁻⁸ (measured 1 × 10⁻⁸); the sphere integral of intensity = W to 10⁻⁶ (measured 6 digits); (c) the engine's gradient read (it reads a gradient, not g: name the component, T_rr = 2GM/d³ − 4πGρ(d) or T_tt = −GM/d³, including the local-density term) of the δρ field of a monopole equals the shell-theorem value within its ledger (the shell vs receiver-centred integrals agree to 0.23 % of amplitude; the FD gradient check to 5 × 10⁻⁶); (d) **with physics switched off the readings are bit-identical to a build without audio** | isothermal c (40 % off); peak instead of rms (2× energy); the gradient without the local-density term (wrong by 0.35 to 16 of amplitude); a coupling that leaves a residue when off | M for (b) and the references, new for (a), (c), (d) (S31-15) |
| SA-16 | **Structural excitation** | the floor's response to the force of a source of power W (W → Q → x → F chain) equals the S28 harmonic FE solve of the same slab within 5 %; the power into the floor ≤ W | a force from the peak instead of rms; a force not derived from W | M for the chain (G5b), new for the FE (S31-16) |
| SA-17 | **Modal sound = FE modes** | partial frequencies within 1 FFT bin of the FE eigenfrequencies; the sum Σφ² = (M⁻¹)ₛₛ to 10⁻⁹; synthesis against time integration ≤ −40 dB; a nodal-line strike removes the symmetric-excluded modes by ≥ 60 dB; the modal energy ≤ ½ J²(M⁻¹)ₛₛ | thickness 10 % wrong (+9.8 %); three modes only (−13.8 dB); unbounded amplitudes | M on a stand-in (H1–H4: H1's 1 % criterion fails at modes 7–10; the engine's FE takes its own bound), new for the engine (S31-16) |
| SA-18 | **Wave rung** (optional) | first six box modes within 1 %; crossover continuity ±1.5 dB; two runs on the same device identical | no crossover (±6 dB); a boundary of rigid walls only (modes too sharp) | new (S31-17) |
| SA-19 | **Sonification** | an audified line at f₀ with a time compression s appears at s f₀ within one bin; replay deterministic | a uniform tone independent of the data | new (S31-12) |
| SA-20 | **Native = Wasm** | the offline render's bytes equal between a native and a Wasm build | libm `sin` in the sound path (differs by platform) | new (S31-09) |

---

## 7. Level of detail, streaming, editing; sonification

- **Coarse geometry.** The wavelength sets the needed resolution: 1 kHz is 0.34 m, so a node with cells ≤ 0.1 m (λ/3 at 1 kHz) is already finer than 1 kHz sound needs; **coarse LOD nodes (levels ≥ 1, cell 0.2 to 0.4 m) serve ≤ 1 kHz without loss, and above that the stair-step rule (section 2.4) turns roughness into scattering.** So far geometry for sound comes from the same octree cut at a *coarser tolerance than the picture* (`lod-transitions.md`'s fraction-based cells with stored normals [R]): thin features (a wire) vanish for sound earlier than for the eye, which is right for λ ≫ the feature.
- **A source tree.** Sources aggregate like emitters (section 3.1 of the light note [R]): an integer summary of band power (fixed point) and first and second moments of power about the node corner; a cut chosen by the gate "node subtends < 10° of the listener's view, and its band level is within ε of the sum of its children". The minimum audible angle is about 1° in front (Mills 1958 [S]); a crowd, a forest or a stream of traffic is *not* localised below ~10°, so the gate is perceptually safe but is a design choice to be tuned. Far sources collapse to area sources of their node; far unloaded sources are still heard because coarse nodes of the world's source tree are always resident.
- **Audibility culling:** a source whose per-band level at the listener (power, distance, air absorption, occlusion lower bound) is below the absolute threshold in every band, or below a masking floor set by the loudest sum (a fixed rule on integers), is not rendered; fewer sources is also what fits the web.
- **Streaming.** Probes exist for resident chunks; a probe whose rays leave the resident volume ends them in "open air" (a stated absorption-free sink) and is marked *provisional*; it refines when the neighbours arrive (a fixed refinement schedule, a pure function of the world at the time).
- **Editing.** An edit dirties the probes within the stated reach (the mean free path times a few) and the six neighbours of the changed cell, as in T10 of the emitter note; the result of "edit then relight" equals "build fresh" bit for bit (SA-9). Dynamic bodies (vehicles) are occluders in the query for occlusion and echoes; probes ignore them (they are small against the room) unless a body is flagged *architectural*.
- **Sonification of readings and events (the science side).** **Worth offering, small, separate, and clearly labelled as not physical.** Two forms: *audification* of a tower's phase signal by time compression (a 0.5 Hz-sampled series played s = 200 to 2 000 × faster lands its 0.01 to 0.25 Hz band at 2 Hz … 500 Hz: audible; Hermann, Hunt & Neuhoff, *The Sonification Handbook*, 2011, open access [S]) and *earcons* for events (a shot, a threshold crossing, a detection). It sits on its own bus *beside* world sound (no HRTF, no propagation; optionally panned by tower position), with its own volume and a visible badge "time-compressed ×s". It reuses the DSP and its deterministic block; the test is SA-19. It has no place in the physical consumer: it does not act on the world. Priority: after the world sound, a small task (S31-12).

---

## 8. Sources of sound, synthesis and licences

| Source | What the engine already has | Sound | Synthesis or sample |
|---|---|---|---|
| Impacts and contacts | S7 contact events (J, material pair, speed), S28 modes | modal synthesis (section 4.3c); until S28 a closed-form free-free bar or plate mode set from the body's bounding dimensions (f_n = (β_n²/2π)√(EI/ρAL⁴), β₁L = 4.730 [S]) with the damping ratio from `loss_factor` | **procedural**; no samples |
| Footsteps | S6 walkers, contact events | impulse into a ground-material modal bank | procedural |
| Vehicles and tyres | S6 vehicles; **TASK-S6-24's note that a scrubbing tyre's sound number is `ψ̇ d`** (`plan/IDEAS.md`, tandem scrub) [R] | engine orders from rpm (firing frequency = rpm/60 × cylinders/2 for a four-stroke [S]), exhaust and intake as pulse trains, **tyre rolling noise broadband with level ∝ 30 to 40 lg v** (the usual speed law, CNOSSOS / Sandberg & Ejsmont [S, constants not verified]), horn and brakes as samples | procedural parametric, with a recorded-sample hook |
| Wind and flow | S8+ air fields | section 5.2 | procedural |
| Machinery, fans, speakers | user-placed emitters, scenes | tone, noise-shaped, or a sample | procedural and samples |
| Impacts of the *instrument* (a launch) | cadence events | optional earcons | procedural |
| Speech, music | none | out of scope | — |

**Recommendation: synthesis is in scope as small *parametric* generators tied to physical state, and the repository ships no recordings.** They need no licences, cannot drift from the physics and are deterministic (a pure function of the sample index). Recorded samples are a *hook* (`Sample(id)`): only **CC0** files with a manifest of source and licence per file, like the material `source` string. **Not bundled:** *Sonniss GDC* packs and similar "royalty-free" libraries (their own terms, not open [S: not read]).

**Licences (flagged for the owner).**

| Item | Licence as read | Status |
|---|---|---|
| `cpal` | Apache-2.0 [W: GitHub, docs.rs] | fine; ASIO SDK has its own terms (not used) |
| Steam Audio | Apache-2.0 (LICENSE.md read) [W] | fine to read and compare; **default HRTF source and licence not stated** |
| Resonance Audio | Apache-2.0 [W: Google blog] | fine; HRTF provenance not verified |
| Project Acoustics | repository MIT code + CC-BY-4.0 docs; archived 1 Jul 2024; the runtime plugin licence **not read** [W] | not used |
| SADIE II | "Apache License 2.0" in the Zenodo record's Rights section [W]; `LICENSE.txt` in the file list **not opened**; cite Armstrong et al. 2018 | **recommended default**; confirm `LICENSE.txt` |
| MIT KEMAR | "Copyright 1994 by the MIT Media Lab. It is provided without any usage restrictions. We request that you cite the authors when using this data for research or commercial applications" [W: hrtfdoc.txt]; **redistribution not addressed** | allowed with citation; owner to confirm repackaging a converted copy |
| CIPIC | the UC Davis page returns **410 Gone**; a 2001 paper says "public domain subset … non-commercial" in a search summary [W: unverified] | **not used** |
| HUTUBS (96 subjects) | no licence on the SOFA index page [W]; Brinkmann et al. 2019, JAES 67(9) [S] | **not used until read** |
| ISO 9613-1 | the standard is copyrighted; the **equations are implemented, no text copied**; ANSI's preview page returned 403 | owner: fine (formulas of a standard are not copyrightable text; I am not a lawyer) |
| `libmysofa`, a Rust SOFA crate | **not verified** (the crates.io fetch returned nothing) | **avoided:** a one-off Python converter in `scripts/` writes a compact binary (2 ears × 128 taps × ~700 directions × f32 ≈ 0.7 MB); the runtime has no SOFA dependency |

---

## 9. Recommended design

### 9.1 Structure

A new crate **`cav-audio`**, "the sound of the world as a pure function of the world": `SoundSource`, the acoustic material table, the tracer (occlusion, diffraction, echo fan, probe field, source tree), the DSP (delay line, bands, FDN, HRIR convolution, ramps, the fixed block and ring), the offline render. **Allowed dependencies:** `cav-core` (rays, octree, units) and `cav-sim` (materials, bodies, motion); **no I/O dependency**. `cav-app` owns the output device (`cpal`) and the web worklet glue; `cav` (the CLI) gains `cav audio render <scene> <out.wav>` for the offline path used by tests and demos. **`cav-engine` (S29) owns the journal, event log, live motion and `Time`** (its `lib.rs` allows `cav-core` and `cav-sim` only, nothing that draws). `cav-audio` therefore takes **plain data** and does not depend on the engine: `cav-app` and `cav` build the per-tick input (a scene snapshot, the events since the last tick from the engine's event log, the listener track, the sample index) and hand it in; the stream stays a pure function of that data. The **control tick is 1 024 samples (21.3 ms) and is not tied to the engine's `Time`**: the engine's fluid step is Δt = 0.05 s = 2 400 samples at 48 kHz, so ticks do not align with solver steps; audio keeps its own sample clock and the engine samples the world at the tick's time (interpolating motion), which S31-02 states and tests (a tick at a time between two engine steps reads the interpolated pose).
*Alternative considered:* the DSP inside `cav-sim`. Rejected: it would drag the device-neutral DSP into the physics crate, and it would break the rule that `cav-sim` has no real-time constraints.

### 9.2 Quality ladder

| Rung | What it has | CPU cost [G] | Web | Data it needs |
|---|---|---|---|---|
| **R0 Off** | nothing; no device opened | 0 | yes | — |
| **R1 Distance and panning** | distance law, ISO air absorption (4 bands), Doppler (cubic), equal-power or Woodworth-ITD panning, no occlusion | ≤ 0.05 ms/tick for 64 sources | yes, 64 sources | none new |
| **R2 Occlusion and muffling** | R1 + 9-ray occlusion, mass-law transmission per band from material data (+ `max_tl`), nearest-edge Fresnel diffraction, ≥ 30 ms ramps | 32 sources × 9 rays ≈ 0.3 ms/tick (1 µs a ray [G]) + paths: 1 to 2 % of a core | yes, 16 sources | `absorption` (not needed yet), E, ν, ρ, thickness |
| **R3 Early reflections and reverb** | R2 + probe-field reverberation (4 to 6 bands), FDN, echo fan (256 rays), HRTF for the nearest 8 paths, an order-1 diffuse bus | probes: 4 096 rays × 24 bounces ≈ 100 k segments ≈ 3 to 10 ms a probe [G], a 5 × 5 × 2 hall = 50 probes in 0.15 to 0.5 s of one core, once, progressive; echo fan 2 k segments a tick | yes: FDN and probes (≤ 50, spread), 8 HRTF paths | `absorption`, `scattering`, `loss_factor`, the HRIR set |
| **R4 Full traced propagation** | R3 + per-source specular early paths with diffraction (UTD-class), per-path HRIR with time-aligned interpolation, order-2 diffuse bus | 1 to 2 cores of a desktop [G] | **no** (native only) | as R3 |
| *(optional)* **R5** low-frequency wave box | FDTD ≤ 250 Hz in a listener-local box, crossover with the tracer | GPU ~ 1/3 of memory bandwidth in the box [D] | no | S21-03 occupancy |

**Budget, 1660 SUPER and desktop (24 GB):** GPU time **0 ms** on R0 to R4 (R5: a fraction of the frame's bandwidth, to be measured); memory ≈ 16 MB at R3 (HRIR 0.7 MB, 5 000 probes × 64 B ≈ 0.3 MB, delay lines 64 sources × 0.5 s × 4 B × 48 000 ≈ 6 MB, FDN, scratch) [G]; CPU: R3 ≈ 3 to 6 % of one core in steady state plus the probe fill [G]. **Web:** ≤ R3 with the caps above; the audio plane in the worklet must finish a 128-frame quantum in < 2.67 ms, and R3's DSP is ≈ (64 × 40 + 8 × 256 + 100) ≈ 5 k MACs a sample → 0.25 GMAC/s: **too close for wasm without SIMD**; cap the web at 16 sources and 4 convolved paths until measured **[G]**.

### 9.3 Pieces reused, not rebuilt

The ray query (`voxel/ray.rs`), the clipmap and dirty-brick machinery of the light (S21-10, -13), the emitter summary's integer additivity (S21-08) for the source tree, the S6 motion trees for exact Doppler, S28 for modes, the S25 octree cut for coarse geometry, the validation report (`cargo xtask validate --report`) for the cases of section 6.2.

---

## 10. Task split: proposed slice S31 "Sound" and its tasks

**Next free slice number: S31** (`plan/REBUILD.md` §9 and `tasks.yaml` use S0 to S30).

**Proposed §9 row (for the owner; I have not edited `REBUILD.md`):**

> | S31 | **Sound** | Walk the world and hear it. Sources (speakers, engines and tyres, impacts, wind, user emitters) with a physical power spectrum; distance, air absorption (ISO 9613-1) and Doppler; occlusion and muffling through the walls' real materials; diffraction round edges; echoes and room reverberation traced through the voxels; binaural over headphones with a public HRTF; a quality ladder from off to full path tracing, each rung measured; the same source object acts on the world: its infrasound as a density perturbation read by the towers, its force on a floor through the S28 modes, and a struck body sounding its own modes; the air solver's temperature and wind as the medium for the tracer (after S8–S10) | closed-room decay within 2 % of the renewal equation (Eyring ≤ 5 % for α ≤ 0.2); a wall's loss by the mass law; edge loss within 0.2 dB of the Fresnel function and 3 dB of a Kirchhoff integral; HRTF ITD/ILD within 1.4 µs and 0.1 dB; no click above −60 dB; bit-identical output for any callback size; with physics off the readings unchanged to the bit |

**Order.** The first half (S31-01 to -12) needs only the ray query, the materials and S6's motion: it can run after S21 and S6. The second half (S31-13 to -17) waits for the air slices (S8 to S10), S28 and S25's octree sidecar. S31-12 (sonification) is optional.

Tasks are added to `plan/tasks.yaml` with ids `TASK-S31-01` … `TASK-S31-18`; each title carries its pass criteria and control arms (the file's convention).

| Id | Task | After | Tests (section 6.2) |
|---|---|---|---|
| TASK-S31-01 | Acoustic material data: `absorption` per band, `scattering`, `loss_factor` (optional) in `MaterialSpec`, schema, library values with a `source` per entry, the mass-law and coincidence functions; brick's missing E and ν filled or the function refuses | S19 materials | SA-3 |
| TASK-S31-02 | `cav-audio` core: `SoundSource`, the fixed-block ring, delay line (cubic and sinc), ramps, one-pole bands; the offline render and the byte-identity harness | S0 | SA-6, SA-7, SA-8 |
| TASK-S31-03 | R1: distance, ISO 9613-1, Doppler on the exact trajectory, Woodworth-ITD panning, cpal output in `cav-app`, `cav audio render`; the head-shadow shelf measured against the KEMAR ILD table | -01, -02 | SA-1, SA-6, SA-8 |
| TASK-S31-04 | HRTF: the SOFA→compact converter in `scripts/` (Python, as the other scripts; `tools/` holds only `sampler`) that also **resamples 44.1 kHz KEMAR to the engine's 48 kHz** (the 1.4 µs and 0.1 dB criteria were measured at 44.1 kHz and are re-measured after the resample), loader, direct convolution, nearest and time-aligned interpolation, the order-1/2 diffuse bus; the licences recorded | -03 | SA-5, SA-5b |
| TASK-S31-05 | R2: occlusion (9 rays), per-band transmission from the materials with `max_tl`, nearest-edge Fresnel diffraction with a corner-graph path search; the **first** measured ray cost (the ray query is CPU: the CPU, and the GPU twin only if S21-03 has landed) | -01, -03; S25 ray query | SA-3, SA-4 |
| TASK-S31-06 | R3 reverb: the probe field (counter-based rays, fixed-point integer histograms, trilinear mix), incremental edits, the FDN, stair-step normals from coarse nodes | -05; S25 LOD | SA-2, SA-2b, SA-9, SA-10 |
| TASK-S31-07 | Echoes and early reflections: the 256-ray fan, delay taps with image-source level, per-tap HRIR; R4's diffraction paths behind a flag | -04, -06 | SA-11 |
| TASK-S31-08 | The source tree: integer summaries on the octree, the cut, audibility culling | S21-08 pattern | SA-12 |
| TASK-S31-09 | Web: the AudioWorklet host (control plane / audio plane split, parameter snapshots by tick, Wasm instance in the worklet), native = Wasm bytes; the cpal AudioWorklet host checked | -02; S17 | SA-7, SA-20 |
| TASK-S31-10 | Sources: contact impacts, footsteps, vehicles (engine orders, tyre rolling), wind noise, user emitters; the CC0 sample manifest | -03; S6, S7 | SA-15a |
| TASK-S31-11 | The app: a quality setting with per-rung badges and caps, listener and source debug overlays (rays, probes), output mode (Headphones/Speakers), the demo, screenshots, ARCHITECTURE and `docs/extending/` recipe, the validation report regenerated | -03..-08 | the slice's exits |
| TASK-S31-12 | Sonification of readings and events (optional): audification by time compression, earcons, a separate bus and badge | -02; S11 | SA-19 |
| TASK-S31-13 | **After S8:** the medium clipmap (T, u) from the air solver; curved rays in the moving medium; switch-off bit-identity | S8, -05 | SA-13 |
| TASK-S31-14 | **After S8–S9:** aeroacoustic sources from resolved flow (Aeolian tone, wind, fans and vents by specific sound power); constants fitted to a published case | -13, -10 | SA-14 |
| TASK-S31-15 | **After S25 and S29:** the physical coupling's first half: the source's `infra` band as a signed δρ = p/c² sidecar in the mass tree (kinematic route), the switch-off bit-identity | -02; S25 octree | SA-15 |
| TASK-S31-16 | **After S28:** structural excitation (a source's force as a harmonic load on the FE floor) and modal sound from the FE modes (impacts → modes → `SoundSource`) | -15, -10; S28 | SA-16, SA-17 |
| TASK-S31-17 | **Optional, after S21-03:** the low-frequency wave rung, FDTD on a listener-local clipmap box, crossover with the tracer | -06 | SA-18 |
| TASK-S31-18 | The record: validation report against the previous tag, the controls' runs, the budgets measured (replacing every [G]), ARCHITECTURE and extending recipes true | all | the slice's exits |

---

## 11. What I could not verify, calls for the owner, questions left

**Not verified (so a builder confirms):** the ISO 9613-2 table values (remembered, both rows); the SADIE II `LICENSE.txt`; the cpal AudioWorklet host (a source path in search results only); CIPIC's and HUTUBS's current licences; Steam Audio's default HRTF provenance and its reproducibility across threads; any Teardown audio documentation (none found); Igor's Lab article, Roblox forum summaries and the Google patent (search summaries only); Schissler & Manocha TOG 2017, Zheng & James 2011, Chadwick et al. 2009, Raghuvanshi et al. 2009's venue, Kuttruff's formulas (cited as quoted on Wikipedia), Sharp 1978, Zaunschirm 2018, Pulkki 1997, Mills 1958, Proudman 1952, Lighthill 1952, Williamson 1996 (all [S]); that Project Acoustics' bake runs on Azure (not read); Maekawa's formula against the true rigid wedge (the 3 dB question); every ray, byte and millisecond figure for this machine and the browser **[G]**: nothing was run in Rust, and the ray costs are not measured.
**Failures recorded, not hidden:** my criteria that did not hold as first written: B1 within 5 % of Eyring (fails for α ≥ 0.3), the Sabine control at α = 0.5 (23.9 % against 25 %), the Woodworth radius in 8 to 10 cm (10.24 cm), the 4 kHz ILD monotone (it is not), D2's 0.2 dB (holds paraxially only), H1's 1 % (1.75 % for mode 10 at dx = 2 cm), my first Fresnel parameter, my first mislabelled ISO table row. Each is in section 2 or the table above with the revised criterion and its reason; none was met by moving a tolerance.
**Calls worth a second look (the owner's):** (a) a new crate `cav-audio` rather than a module of `cav-sim`; (b) `cpal` as the one new dependency (and its AudioWorklet host for the web); (c) **SADIE II as the default HRTF** (Apache-2.0 per Zenodo) with KEMAR (no restriction, cite) as the fallback; (d) **no GPU, no Steam Audio dependency**, Steam Audio kept as a native comparison oracle only; (e) the **offline render is bit-exact, the live stream only when on time** (section 6.1); (f) physics coupling **on only for sources with infrasound or a structural force**, a measured null elsewhere; (g) the wave rung as an optional rung that **cannot be bit-exact across devices**; (h) the web capped at R3 and 16 sources; (i) no recorded audio in the repository; (j) the material fields `absorption`, `scattering`, `loss_factor` (a schema change to the library).
**Nothing here needs money, contacting anyone, publishing or a decision that cannot be undone;** the licence flags above are for the owner's attention before S31-04 and -10.
**Further questions (left, not chased):** a Rust ray-rate measurement on the voxel query for short, many, incoherent rays (the first thing S31-05 does); BTM against Fresnel for the 3 dB; time-aligned HRIR interpolation measured against KEMAR; the head-shadow ILD filter's error; a measured Schroeder-frequency boundary where the tracer's statistics fail; humidity as a field (moist air) if S13 grows one; GPU probe fill with integer atomics; occupancy-aware ambient (outdoor) sound beds; speakers with crosstalk cancellation; whether a pressure sensor or microphone *in the scene* (the engine's own measuring instrument for sound) should read the same field.

---

## Sources

**In this repository:** `plan/REBUILD.md` §3.1, §5, §9; `plan/tasks.yaml`; `plan/IDEAS.md` (tandem scrub); `CLAUDE.md`; `docs/research/emissive-light.md` and its report; `docs/research/fluids.md` §§1–3, 8; `docs/research/gradiometer-environment.md` (rows 19, 20; the 24 rad per eötvös line; infrasound bullet); `docs/research/elastic-solids.md` (the `sinc²` table; Harms Eq. 45; §1 on kinematic Newtonian noise); `docs/research/lod-transitions.md`; `docs/research/web-build-and-pages.md`; `docs/research/vehicles.md`; `crates/cav-sim/src/materials.rs`; `scenes/materials.ron`; `crates/cav-core/src/voxel/ray.rs`, `summary.rs`; `crates/cav-core/src/forward.rs` (k_eff).
**The scripts** (all in [`audio/`](audio/), run with `python3 -I`; `audio_hrtf.py` takes the directory of the extracted KEMAR compact set): `audio_air.py`, `audio_room.py`, `audio_materials.py`, `audio_diffraction.py`, `audio_hrtf.py`, `audio_signal.py`, `audio_coupling.py`, `audio_modal.py`, with their `*.out.txt`.
**Web [W]:** [Steam Audio on GitHub](https://github.com/ValveSoftware/steam-audio) and its [C API docs](https://valvesoftware.github.io/steam-audio/doc/capi/) (README, LICENSE.md, scene, simulation, hrtf, types pages read by an agent; the guide's tail was model-summarised); [Valve open-sources Steam Audio under Apache 2.0 (Slashdot report)](https://news.slashdot.org/story/24/02/20/2122208/valve-makes-all-steam-audio-sdk-source-code-available-under-apache-20-license); [Project Acoustics on GitHub (archived 1 July 2024)](https://github.com/microsoft/ProjectAcoustics); [Raghuvanshi & Snyder 2014 (Microsoft Research)](https://www.microsoft.com/en-us/research/publication/parametric-wave-field-coding-precomputed-sound-propagation/); [Schissler, Mehra & Manocha 2014](https://gamma.cs.unc.edu/HIGHDIFF); [GSound 2011](https://gamma.cs.unc.edu/GSOUND/gsound_aes41st.pdf); [James, Barbič & Pai 2006](https://www.graphics.cornell.edu/pubs/2006/JBP06.pdf); [Zheng & James 2010](https://research.cs.cornell.edu/FractureSound); [Svensson, Fred & Vanderkooy 1999 (record)](https://experts.mcmaster.ca/scholarly-works/3628753); [Savioja & Svensson 2015](https://acris.aalto.fi/ws/portalfiles/portal/6761044/Overview_of_geometrical.pdf); [Fiorucci et al. 2018, arXiv 1801.04564](https://arxiv.org/pdf/1801.04564); [Hamilton & Bilbao 2017](https://www.pure.ed.ac.uk/ws/files/11222001/TASL2256897.pdf); [Raghuvanshi, Narain & Lin, adaptive rectangular decomposition](https://www.microsoft.com/en-us/research/?p=309119); [Resonance Audio open-sourced (Google)](https://developers.googleblog.com/en/open-sourcing-resonance-audio/); [SADIE II on Zenodo](https://zenodo.org/records/12092466); [Armstrong et al. 2018, Applied Sciences 8(11) 2029](https://eprints.whiterose.ac.uk/137829/); [MIT KEMAR page](https://sound.media.mit.edu/resources/KEMAR.html) and [its usage text](https://sound.media.mit.edu/resources/KEMAR/hrtfdoc.txt); [the SOFA database index](https://sofacoustics.org/data/database/); [CIPIC paper (2001)](https://www.ece.ucdavis.edu/cipic/wp-content/uploads/sites/12/2015/04/cipic_WASSAP_2001_143.pdf); [cpal](https://github.com/RustAudio/cpal) and [its 0.18 AudioWorklet host source path](https://docs.rs/crate/cpal/0.18.0/source/src/host/audioworklet/mod.rs) (path seen, not read); [Chrome, Audio worklet design pattern](https://developer.chrome.com/blog/audio-worklet-design-pattern); [Vercidium, Sector's Edge engine](https://vercidium.com/blog/sectors-edge-game-engine/); [Wikipedia: Reverberation](https://en.wikipedia.org/wiki/Reverberation) and [Absorption (acoustics)](https://en.wikipedia.org/wiki/Absorption_(acoustics)); [ANSI preview of ISO 9613-1](https://webstore.ansi.org/preview-pages/ISO/preview_ISO+9613-1-1993.pdf) (403 to an automated fetch: not read).
**[S] (from known content, not re-read):** ISO 9613-1:1993 and 9613-2; Bass et al. 1995, JASA 97(1) 680; Sabine 1922; Eyring 1930; Kuttruff, *Room Acoustics*; Schroeder 1965, JASA 37(3) 409; Jot & Chaigne 1991, AES 90th Convention; Maekawa 1968; Kurze & Anderson 1971; Sharp 1978; Cremer & Heckl, *Structure-Borne Sound*; Biot & Tolstoy 1957; Medwin 1981; Kouyoumjian & Pathak 1974; Tsingos et al. 2001; Funkhouser et al. 1998; Heinz 1993; Schröder 2011; Schissler & Manocha 2017; Zheng & James 2011; Chadwick, An & James 2009; van den Doel & Pai 1998; Gardner & Martin 1995; Algazi et al. 2001; Brinkmann et al. 2019; Zaunschirm et al. 2018; Kistler & Wightman 1992; Atal & Schroeder 1966; Cooper & Bauck 1989; Pulkki 1997; Mills 1958; Saulson 1984; Creighton 2008; Harms 2015 (Living Rev. Relativ. 18:3; read by earlier notes); Lighthill 1952; Curle 1955; Ffowcs Williams & Hawkings 1969; Proudman 1952; Williamson 1996; Hermann, Hunt & Neuhoff 2011.
