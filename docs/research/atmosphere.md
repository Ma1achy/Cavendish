# Sky and atmosphere research note — physically based sun, sky, moon, stars, twilight, clouds, haze and weather, and how each meets the tone curve, bloom and the lamps

> Research note for slice S21 (the look), TASK-S21-26 onward. Method note, not a slice brief; no engine code was written and no GPU was
> available. Written 9 Dec 2026 on branch `claude/fog-sky-blending-wcwl0y` (the owner's name for it was `research/atmosphere`; the session
> was told to push to the former). Scripts, outputs and the criteria are in [`atmosphere/`](atmosphere/);
> [`CRITERIA.md`](atmosphere/CRITERIA.md) was committed **before** `m1` to `m6` ran (commit `c214334`), and its M7 row before `m7_moon.py`
> was written (commit `db78db5`). Every number below that is not quoted from a source is the output of one of those scripts.
>
> **Tags.** **[R]** read in the paper or page named, by me, in this session. **[M]** measured by a script in `atmosphere/`.
> **[D]** derived here by arithmetic from tagged inputs. **[N]** recalled from memory and **not opened**: a builder must confirm it.
> **[G]** a guess that a slice must measure. Nothing is tagged [R] that I did not open.
>
> **The owner's trigger.** PR 437 (TASK-S21-02) drew a distance fog that blended to one flat sky colour; the town at 400 m was washed to a
> pastel and the owner switched the fog off by default. The owner then widened the question to everything in the sky, "all done properly
> and physically based". Section 1 answers the first part with numbers; the rest of the note is the wider answer.

---

## 0. One-page summary

| Question | Answer | Where |
|---|---|---|
| Why was the fog milky? | Its density, 0.0015 per metre, is a meteorological visibility of **2.6 km** (thick mist). Clear air has 1.7 % extinction in the blue at 400 m, not 45 %. The fog also blended to a *bright, constant* colour, but in-scattered light along a short path is `(1 - T)` times the sky's brightness *in that direction*, a small number. Separately, the shipped ambient is about **five times** a clear sky's. | §1 [M] |
| One model for sky, twilight and aerial perspective? | **Yes: Hillaire 2020's lookup-table atmosphere** (transmittance, multiple-scattering, sky-view and aerial-perspective tables, all small compute passes). It handles a sun below the horizon, ozone, the Earth's shadow, aerial perspective and any medium as data. 0.31 ms at 720p on a GTX 1080 for the paper; 1 ms for Fortnite on an iPhone 6s [R]. | §4 |
| Hosek–Wilkie as a rung? | **No**, as a rendering rung. Ground view only, sun above the horizon only, no aerial perspective, and it overestimated the measured sky (RMSE 41.5 against Bruneton's 11.3 [R, Bruneton 2017]). Use its BSD-3 reference code as an **independent validation oracle** for the daytime sky. | §4.3 |
| The Sun and Moon positions? | Two published low-order series (USNO's, Jensen 2001's) reproduce astropy to **0.010° and 0.013°** for the Sun and **0.097°** for the Moon over a whole year at the site [M]. One shared function, with S14-01 (physics) as its owner. | §3 |
| The site's sky through the year? | At 51.76° N the Sun never goes below −18° from **22 May to 21 July (61 nights)**, and on the solstice it bottoms out at **−14.8°**, so there is no true night but nautical twilight (below −12°) does occur every night of the year. A summer sky has no astronomical night. | §3.3 [M] |
| The dynamic range? | The sun disc's centre is **5.7×10⁴** in the look's units (1.0 = white lit by the sun), a moonlit white is **2.6×10⁻⁶**, a moonless sky about **10⁻⁸**: 42 stops. `rgba16float` holds 30 and **flushes the moonless sky to zero**. A night frame needs **pre-exposure of the light**, not only a final-pass multiply. | §2 [M] |
| Clouds? | Rungs: none → a 2D layer (the web rung) → a volumetric layer in the manner of Schneider 2015 and Hillaire 2016 (shape and erosion noise, six light samples in a cone, Wrenninge's multiple-scattering octaves, a dual-lobe phase function, energy-conserving integration) → shells on a planet. Their **ground shadows are a 2D transmittance map**. The papers rely on **temporal reprojection**, which `bloom-and-post.md` forbids; a **cloud dome** (re-marched at a budget into a lat-long texture, no history) is the proposed fit. | §6 |
| Weather? | One `WeatherSpec`: visibility (Koschmieder), cloud cover and type, ground fog scale height, precipitation. Clear, hazy, overcast and fog are the same medium with different numbers; rain is a later rung. | §7 |
| Order of work | Time and site → pre-exposure and units → LUT atmosphere → aerial perspective (replaces the fog) → sun and Moon discs → twilight and night → stars and Milky Way → clouds → weather → the whole day against the tone curve → validation. TASK-S21-26 to -41. | §10 |

**Calls worth a second look (owner).** (a) Exposure range ±8 EV (S21-18) is too small for a day–night cycle (§2). (b) `bloom-and-post.md`'s
"no TAA" rule against the cloud papers' temporal integration (§6.3). (c) Which aerosol default is "clear": the three papers I read use
visibilities of about 110 km, 180 km and (the real UK) 20 to 40 km [M, R, N] (§1.3). (d) Licences of star and Moon data (§11).

---

## 1. The fog the owner saw, with numbers

### 1.1 What PR 437 drew

`colour = mix(colour, horizon, 1 - exp(-rho d))`, `rho` = 0.0015 per metre, `horizon` = (0.62, 0.72, 0.85), no dependence on direction, height
or wavelength (`docs/slices/S21/TASK-S21-02-report.md`) [R, repository]. At 400 m that is 45.1 % of the horizon colour. [M `m1_fog.py`]

### 1.2 The physics of the same distance

Koschmieder's visibility is `V = 3.912 / rho` (2 % contrast threshold) [N; the constant is standard, the formula is used by Wilkie et al.'s
"visibility" axis [R]]. `rho = 0.0015` is **V = 2.6 km**, which a meteorologist calls mist. For Hillaire's clear-air medium (Table 1 of
Hillaire 2020 [R]: Rayleigh scattering (5.802, 13.558, 33.1)×10⁻⁶ per m at (680, 550, 440) nm; Mie scattering 3.996×10⁻⁶ and absorption
4.40×10⁻⁶; ozone absorption (0.650, 1.881, 0.085)×10⁻⁶ at 25 km):

| Medium | Visibility | Extinction fraction at 400 m (R, G, B) [M] |
|---|---|---|
| PR 437's fog | 2.6 km | 0.451 |
| Hillaire's default, sea level | 178 km | 0.006, 0.009, 0.016 |
| Mie scale ×7.7 | 50 km | 0.028, 0.031, 0.038 |
| Mie scale ×13.9 | 30 km | 0.048, 0.051, 0.058 |
| Mie scale ×21.7 | 20 km | 0.072, 0.075, 0.082 |
| Mie scale ×91.6 | 5 km | 0.266, 0.269, 0.274 |
| Mie scale ×231 | 2 km | 0.541, 0.543, 0.546 |

**Criterion M1: met** (V under 5 km, clean-air optical depth to 400 m under 0.05 in every channel, PR 437's fraction over 0.4). The
control as written ("a 30 km visibility gives a fraction under 5 % at 400 m") **missed by a hair: 5.08 %**; the criterion was not moved
and the point stands with V = 50 km (3.1 %). **Clear air at 400 m takes 0.6 to 1.7 % of a surface's colour in Hillaire's default and up to 3.8 % (blue) at the recommended 50 km, not 45 %.**

### 1.3 The aerosol default is a decision

Three defaults appear in the papers I read: Hillaire's σ_s(Mie) = 3.996×10⁻⁶ (V ≈ 178 km in the table above [M]); Bruneton 2008's CIE
validation uses β_s(Mie) = 2×10⁻⁵, β_s/β_e = 0.9, g = 0.76 [R] (V ≈ 110 km [D]); Hosek–Wilkie's turbidity 3 is "a clear sky in a temperate
climate", 6 "a warm, moist day", 10 "a slightly hazy day" [R]. The real UK is often 20 to 40 km [N]. **Recommendation:** the look's
parameter is **visibility in metres**, default **50 km** (Mie ×7.7), and `weather.visibility` converts it with `k(V) = (3.912/V − σ_R,550) / σ_M,e`
(`m1_fog.py`). A clear-sky look and a Hillaire look are the same data with a different `V`.

### 1.4 The ambient was the second half of the milky look

[M `m6_skyshare.py`; single scattering plus Hillaire's isotropic multiple scattering, ground albedo 0.3, 100 km atmosphere; the control
(scattering off) gives 0, Rayleigh ×10 gives 1.08, doubling directions and steps changes the answer by 0.04 %.] The horizontal sky irradiance
over the **direct normal** irradiance, per channel:

| Sun elevation | Albedo | Single scattering (R, G, B) | Multiple scattering adds | Total (G) |
|---|---|---|---|---|
| 60° | 0.3 | 0.026, 0.052, 0.112 | +53 %, +63 %, +85 % | **0.085** |
| 60° | 0 | same | +9 %, +19 %, +42 % | 0.062 |
| 30° | 0.3 | 0.026, 0.053, 0.119 | +34 %, +45 %, +68 % | 0.077 |
| 10° | 0.3 | 0.027, 0.064, 0.195 | +18 %, +28 %, +52 % | 0.082 |

The ratio is nearly **constant, 0.06 to 0.09 in the green, whatever the sun's elevation** (the sky share of *global horizontal* light rises
at low sun only because the direct part on a flat surface falls with sin h). The shipped look has sun (1, 0.92, 0.78) and sky
(0.26, 0.36, 0.55): ambient over sun in the green **0.39**, about **4.6 times** the clear sky's. It is the right number for a low sun
under a hazy sky, wrong for a clear noon; shadows are about four times too bright, which flattens the picture whatever the fog does. [D]

**Criteria for M6.** Sky over direct 0.05 to 0.25 at 60°: **met** (0.085, G). Multiple scattering adding 5 to 40 % in the blue at 60°:
**missed** (85 % with albedo 0.3, 42 % with albedo 0). I cannot tell from here whether that is Hillaire's isotropic approximation, my
implementation, or the physics. A back-of-envelope check agrees with the *ground* part (a bounce of 0.3 of the global light, a backscatter
fraction of about 0.06 in green, gives +32 % of the single-scattered sky [D]), and Hosek–Wilkie's observation that a bright ground "can
almost double sky dome brightness" [R] is consistent with 3× the albedo giving about +100 %. **[not verified]** against an order-by-order
reference; S21-28's brief must include one (§10).

---

## 2. Units, the photometric ladder, exposure and `rgba16float`

### 2.1 The look's unit

`emissive-light.md` §2 fixes **1.0 = the radiance of a perfect white diffuse surface lit by the look's sun at normal incidence**, with
no exposure model; `bloom-and-post.md` §3 keeps that and applies one `2^EV` before the curve. Call it a *unit white* `W = E_sun/π`. With
E_sun = 10⁵ lux (Hillaire 2016 quotes 100 000 to 120 000 [R, Hillaire 2016 §4.1]), `W` = 3.18×10⁴ cd/m². [M `m4_ladder.py`]

### 2.2 The ladder

| Source | In unit whites | Route and caveat |
|---|---|---|
| Sun disc, uniform | **4.57×10⁴ to 4.62×10⁴** (`π/Ω`) | Ω from Hillaire 2016's 0.527° to 0.545° diameters [R] and from the IAU solar radius over the orbit [N]: the routes agree to **1.1 %**. A 10 % error in the diameter moves it 14.5 % (the control). |
| Sun disc centre | **5.7×10⁴** | with the limb law as printed in Hillaire 2016 App. B (Neckel 1996, G channel): centre/mean 1.25, edge 0 (§5.1). |
| Full-Moon disc | **0.115** | `E/Ω` = 0.26 lx / 7.11×10⁻⁵ sr = 3 657 cd/m² (Hillaire 2016 §4.2 [R]); a second route (geometric albedo 0.12, Lambert, 1361 W/m² at 93.7 lm/W [N]) gives 0.153: **33 % apart**, so the M4 "within 5 %" criterion is **missed for the Moon**; the disc is uncertain to a factor of 1.5 until ROLO or Jensen's BRDF fixes it (§5.2). |
| A white lit by the full Moon | **2.6×10⁻⁶** (−18.6 EV) | 0.26 lx over 10⁵ lx. |
| Moonless sky | **about 10⁻⁸** (−26.6 EV) | about 1 mlx [N]; Jensen 2001's components are airglow, zodiacal light, integrated starlight (3×10⁻⁸ W/m²) and galactic light [R, §6]. Hillaire 2016 §4.3 prints `E_stars = 3×10⁻² W/m²`, citing Jensen: **six orders more than Jensen's 3×10⁻⁸** [R, both]; Jensen's was used. |

**Corrections after review (PR 441).**
- *Moon solid angle.* Hillaire 2016 §4.2 pairs a 0.568° diameter with 7.11×10⁻⁵ sr, but 0.568° is π(0.284°)² = 7.7×10⁻⁵ sr, and 7.11×10⁻⁵ is the Sun's value. For the Moon's mean 0.52° the solid angle is 6.5×10⁻⁵ sr [D], which makes the disc 0.26 lx / 6.5×10⁻⁵ sr = 4 000 cd/m² = **0.126 unit-whites**, nearer route B's 0.153. So part of the 33 % gap is a source inconsistency; the Moon scale stays [not verified] until S21-30 settles it against ROLO or Jensen's BRDF.
- *Moonless sky.* The 10⁻⁸ figure comes from "about 1 mlx [N]", not from Jensen. Jensen's components are radiometric (W/m²: starlight 3×10⁻⁸, airglow 5.1×10⁻⁸, zodiacal about 1.2×10⁻⁷ [R, the reviewer's reading of Jensen's Fig. 2, not rechecked by me]), so comparing them with a photometric unit white needs the luminous efficacy of each component (about 683 lm/W at 555 nm, less for broadband) [N]. S21-31's "within a factor 2 of Jensen's sum" must state that conversion in its brief before the run; until then 10⁻⁸ is a [G] order of magnitude, and the Moon/Sun ratio is 2.6×10⁻⁶ here against 1.6×10⁻⁶ from Jensen's figure.
- *Limb darkening.* The 1.25 centre/mean and the 5.7×10⁴ centre radiance use the Neckel law with u = 1 (zero at the edge), which §5.1 does not recommend. The polynomial recommended there has not been measured; S21-30's "centre/mean 1.25" is therefore a placeholder to be re-measured for the polynomial, and with the cap of §8.2 at 6×10⁴ the margin is only 5 %, so the cap value is set after that measurement.

### 2.3 What `rgba16float` does with it [M]

Largest value 65 504; smallest normal 6.1×10⁻⁵; smallest subnormal 6.0×10⁻⁸.

- The sun's centre (5.4×10⁴) survives at EV 0 with 0.03 % error and **overflows to infinity at EV +1**. Two lines of the bloom pyramid then add
  `inf`. A cap, or a pre-exposed sun, is needed (§8.2).
- A moonlit white (2.6×10⁻⁶) is a **subnormal with steps of 2.3 %** (5.4 bits): after +18.6 EV of final-pass gain the sky gradient shows
  stairs 2.3 % apart. The moonless sky (10⁻⁸) is **zero**.
- Sun centre to moonless sky is **42.3 stops**; the format's normal range is **30.0 stops**.

**Consequence.** S21-18 as written applies `2^EV` in the final pass with a range of ±8 stops (`tasks.yaml`): too small for a day (a sunlit
street to a moonlit one is 18.6 stops) and the multiply comes too late for night (the precision is already lost at the f16 store). The
fix is to make the light carry the exposure: **pre-exposure** `P = 2^e_p`, a pure function of the sky state (not of the pixels), multiplies
the sun, sky, Moon and every glow in the uniforms; the final pass's `EV` then trims by a few stops and the automatic meter (S21-24) acts on
that residual. Because `e_p` depends on time and weather only, a still is a pure function of the scene. This changes one sentence of S21-18
and one field of S21-21; S21-27 carries it.

### 2.4 Colour: three samples, and white

Bruneton 2017 [R, §14.2] shows that using three wavelength samples **directly as RGB** with a constant solar spectrum loses accuracy, and
gives the cure: `c_i = k_i L(λ_i)` with `λ = (680, 550, 440) nm` and constants `k_i` that integrate the colour-matching functions against the
solar spectrum times `λ^-α` (they used α = 3), reaching about 40 dB PSNR against 40 wavelengths and a **1 mW/(m² sr nm) RMSE** penalty when
reconstructing spectra. The same paper's perceptual study (25 participants) found a pair of images preferred when white-balanced by dividing out the
extraterrestrial-sun colour [R]. Recommendation: compute the three `k_i` once in a script (a build-time constant, not a runtime cost) and treat
the **white balance as data** (`post.white_balance`: `none` | `sun_zenith`, default the latter, so noon is neutral and sunsets stay warm).

---

## 3. Time, date, site, the Sun and the Moon

### 3.1 The site

`reference/milestones/M17-site-and-baseline.md` names the building: the **Beecroft Building, Oxford**. The repository holds **no latitude or
longitude**. The nearest number is `docs/research/gradiometer-environment.md` §2.3's `Ω cos φ = 4.5×10⁻⁵ rad/s`, which gives φ = 51.89° [D].
The defaults used here are **51.76° N, 1.26° W, 60 m** [N, from memory; to confirm with George, §11]. The frame is x east, y north, z up
(`docs/ARCHITECTURE.md`), so an azimuth from north clockwise is `atan2(east, north)`.

### 3.2 The Sun

Two series, hourly over 2026 at the site, against astropy's apparent position, refraction off [M `m2_sun.py`]:

| Series | max error, altitude | max error, azimuth × cos alt |
|---|---|---|
| USNO "Computing approximate solar coordinates" (1′ claimed within two centuries of 2000 [R, the page]) | **0.0098°** | 0.0087° |
| Jensen 2001 appendix (1′ within five centuries [R]) | **0.0135°** | 0.0134° |
| control: USNO without `1.915 sin g` | 1.67° | 1.91° |

Criterion M2 (0.05°): **met**. The Sun's radius is 0.27°, so either series places the disc to about 4 % of its radius. Refraction (about
0.57° at the horizon, Bennett's formula [N]) is separate and optional: it lifts the disc and flattens it by about 0.2° near the horizon.

### 3.3 The year at the site [M `m3_year.py`]

Solstice noon altitude 61.68° (= 90 − φ + 23.44, criterion met; control: φ+1° moves it −1.0°). Lowest solar altitude of the year −61.68°.
At midsummer midnight the Sun is at **−14.8°**.

| Day | Sun above 0° | civil (0 to −6°) | nautical (−6 to −12°) | astronomical (−12 to −18°) | night (< −18°) |
|---|---|---|---|---|---|
| 21 Jun | 987 min | 111 | 153 | 189 | **0** |
| 20 Mar | 719 | 78 | 80 | 82 | 481 |
| 21 Dec | 453 | 96 | 86 | 82 | 723 |
| year mean | 724 | 89 | 96 | 117 | 413 |

**No astronomical night from 22 May to 21 July (61 days).** On the solstice the Sun's lowest altitude is −14.8°, so that night is nautical-to-astronomical twilight throughout and never reaches the −18° of true night. The minutes close to 1 440 each day. So a "summer night" at the site is a twilight sky; stars and the Milky Way appear only after about 20 July and before about 22 May. (This is
also what Oxford's skyglow does to the real night; §5.4.)

### 3.4 The Moon

Jensen's series (λ, β, parallax π′, 13 + 7 + 7 terms, 8′ claimed [R]) against astropy's topocentric Moon [M `m7_moon.py`]:
max altitude error **0.097°**, azimuth 0.095°, illuminated fraction within **0.0037** over the year; the control (no parallax) is 1.11°
off. Criterion M7 (0.25°, 0.01): **met** after I fixed a sign in *my* azimuth convention (the first run said 179°; the series was fine).
The Moon's diameter is about 0.52°, so the series places it to a fifth of a diameter. Libration (the Moon's face) is ignored by the series
and visible only in a texture.

### 3.5 One source of truth

TASK-S14-01 ("Frames from the Sun to the tower, two-part time") and S14-02 (tides) already need the Sun and Moon, with a different
accuracy (tide-grade). **Rendering must call the same module**, with a documented accuracy ("rendering grade: 0.02° Sun, 0.1° Moon") so
that a later, better ephemeris improves both, and so that the sky, the tide and the shadow-casting sun can never disagree about the time.
Time is the two-part Julian date of S14-01; UTC is the user-facing clock; ΔT (about 69 s in 2026 [N]) is below the series' accuracy and
may be fixed. The Sun's direction replaces `daylight.sun` when the look has `sky.time`; a manual direction stays as a data override.

---

## 4. The atmosphere

### 4.1 The candidates, with what each paper says about itself [R unless marked]

| Model | What it is | Limits (paper's own words or my reading) | Cost | Validation in the paper |
|---|---|---|---|---|
| **Preetham 1999** (turbidity T = 2 to 6) | Perez formula, linear fits to Nishita 1993 | sunsets at high T "a uniform orange-yellow", negative values (Zotti 2007) [as reported by Hosek 2012, which I read; Zotti not opened] | O(1) | against its source model |
| **Hosek–Wilkie 2012** | Preetham's idea refitted to a spectral path tracer: 11 bands, T = 1 to 10, albedo 0 to 1 (two end tables, linear in between), Bézier in `x = (η/(π/2))^(1/3)`, circumsolar term χ, a `cos^½θ` zenith term | **sun elevation ≥ 0 only; ground observer; no aerial perspective; no sun disc in the sky model**; worst fit SNR 12.2 dB at T = 10, α = 0, η = 5°45′ | O(1) per pixel per band; tables of 10×2×9×6 per band | SNR 15 to 26 dB average against its own path tracer |
| **Bruneton & Neyret 2008** | 4D table of single-scattering radiance and an iterated 4D table for multiple scattering (5 orders in 5 s on an 8800 GTS); aerial perspective by `S(x) − T(x,xs) S(xs)`; ground shadows and light shafts by shadow volumes | aerosols constant "depending only on altitude"; no clouds; (no ozone in its model) | 32×128×32×8 table = 8 MB at fp16; 125 fps at 1024×768 in 2008 | the **CIE clear sky** (Fig. 6, 7) |
| **Hillaire 2020** | the same medium (Rayleigh, Mie, **ozone**) but with four small 2D/3D LUTs and a **multiple-scattering LUT** (`Ψ_ms = L_2nd/(1 − f_ms)`, isotropic phase after order 2, one 2D table 32×32) instead of iterated 4D tables | the multiple-scattering factor loses hue in very dense atmospheres and with strong forward Mie (g = 0.8 RMSE 0.039 against 0.0058 at g = 0); no precomputed shadow from terrain | PC (1080): 0.01 + 0.05 + 0.04 + 0.07 ms for the four LUTs, 0.14 ms to apply, **0.31 ms** total at 720p; iPhone 6s with smaller LUTs; **1 ms** for Fortnite there | RMSE against a path tracer (day 0.94, 1.74, 5.07 ×10⁻³; space views 0.6 to 2 ×10⁻³), CPU twin = open source (MIT) |
| **Wilkie et al. 2021** ("Prague") | tensor-decomposed fits of a spectral path tracer: post-sunset to −4.2°, observer altitude to 15 km, finite-distance in-scatter, polarisation, visibility 20 to 131 km | **283 MB per dataset** (410 with polarisation), 2.4 GB for the whole altitude range; not for the web | pre-computed lookup per pixel | against real HDR sky measurements (Kider 2014) and their path tracer |

Quantitative cross-check, Bruneton 2017 against Kider et al.'s **measured** clear sky (RMSE in mW/(m² sr nm), summed over 17 times, 81
directions, 360 to 720 nm) [R, Table 3]: Nishita 1993 26.6, Nishita 1996 18.3, **Preetham 88.1**, O'Neil 49.5, Haber 14.7, **Bruneton 11.3**,
Elek 11.3, **Hosek 41.5**. His conclusion: "the less simplifications and approximations are used to solve the physical equations, the more
accurate are the results", and no model is perfect (aerosol phase function and neglected absorption are the suspects) [R]. The perceptual
study found users do *not* always prefer the most accurate image (white balance and tone mapping matter) [R].

### 4.2 Recommendation: Hillaire's LUTs, built from the Bruneton medium, with a CPU twin

What I would build, and why:

1. **A medium as data**: `AtmosphereSpec { planet_radius, top, rayleigh, mie (scale from visibility, g), ozone, ground_albedo }` with units, defaults
   from Hillaire's Table 1 [R], validated like `MaterialSpec`.
2. **Four passes** (compute shaders, WGSL, wgpu): the **transmittance LUT** (256×64, Bruneton's 2008 §4 parameterisation); the **multiple-scattering LUT**
   (32×32, 64 directions, 20 steps); the **sky-view LUT** (200×100 desktop, 96×50 low; the non-linear latitude `v = 0.5 + 0.5 sign(l) √(|l|/(π/2))`
   concentrates texels at the horizon) and the **aerial-perspective froxel volume** (32×32×32 over 32 km; in-scatter in RGB and the mean
   transmittance in A) [all R]. The sun disc is **not** in the sky-view LUT (composited after) [R].
3. **A CPU twin** in `f32` for each LUT as the project does for the daylight arithmetic (`daylight.rs`), compared texel by texel; the
   transmittance LUT against a 4 096-step integral; the multiple-scattering factor against an **order-by-order reference** (Bruneton's
   iteration, 5 to 40 orders), because M6 above could not settle whether the 85 % blue gain is the approximation or my code.
4. **Why not Bruneton 2008's 4D table?** It is the right choice for **ground-to-space views and a planet** (Hillaire says his sky-view LUT
   "becomes less accurate" from space and switches to ray marching there [R §7]), which is S24's. Hillaire's ray-march path covers it
   without a second table; the 4D table is kept as a *reference* (and cited for the parameterisation).
5. **Terrain shadow in the air (light shafts)** is the one capability the LUTs do not give: Hillaire recommends ray marching with jittered
   samples and cascaded shadow maps (32 samples, 1 ms), and warns that shadow volumes cannot represent **soft shadows from clouds** [R].
   Cavendish's sun shadows already traverse a coarse occupancy volume (S21-03); shafts are a later rung that marches the same volume.

### 4.3 Hosek–Wilkie's role

Not a rung. Reasons: sun ≥ 0 only (the Sun is below the horizon for half the day), ground views only, no aerial perspective, **and it
overshoots measurement** [R, Bruneton 2017]. Its reference code (3-clause BSD [R, the file header]) is small and exact: use it **as an
oracle**: a fixture of 200 (elevation, turbidity, albedo, direction) values generated offline and checked in, compared with the LUT
atmosphere at the matching visibility **within the tolerance Bruneton 2017's Table 3 implies (RMSE of both against measurement 11 and 41
units; the two should differ by no more than the larger)** [D, weak]. It is a sanity floor, not a gate; write it in the brief as such.

### 4.4 Twilight

- Bruneton 2008 [R §1, §6]: multiple scattering "is important to correctly render twilight, or the shadow of the Earth inside the atmosphere";
  its figure 8 shows the Earth's shadow and shafts.
- Hillaire 2020 [R §4]: **ozone** "is key to achieving sky-blue colors when the sun is at the horizon" (his citation: Kutz 2013, a blog); the
  "Earth shadow" at sunset is in his Figure 9 and his model matches it with the path tracer.
- Measured here [M `m5_transmittance.py`, the 100 km spherical atmosphere with Hillaire's coefficients]: the direct sun's transmittance

| Elevation | T (R, G, B) | B/R | G/B with / without ozone |
|---|---|---|---|
| 90° | 0.936, 0.864, 0.759 | 0.81 | 1.14 / 1.17 |
| 30° | 0.877, 0.747, 0.577 | 0.66 | 1.30 / 1.37 |
| 10° | 0.694, 0.447, 0.216 | 0.31 | 2.07 / 2.38 |
| 5° | 0.516, 0.237, 0.060 | 0.12 | 3.92 / 4.88 |
| 2° | 0.293, 0.076, 0.0055 | 0.019 | 13.8 / 18.5 |
| 0° | 0.069, 0.0062, 3×10⁻⁵ | 0.0005 | 184 / 251 |

  Monotone, B/R at 2° is 0.019 (criterion < 0.5), ozone changes G/B at 5° by **24 %** (criterion > 5 %); the control, a flat-slab air mass `1/sin h`,
  is **80 % off** in G at 2°. All met. The sun at 2° is 7.6 % in green and 0.5 % in blue of its zenith colour: a sunset is a *transmittance*
  effect, which the LUT atmosphere gets by integrating a spherical shell. (Earlier, an iterated or LUT scheme with no ozone gets twilight blues
  too weak or too green.)
- Hosek–Wilkie "exclusion of dusk conditions" [R §5.2]: because a dark crescent (the Earth's shadow) appears below the horizon, they did not
  fit below 0°; Wilkie 2021 reaches −4.2° only [R]. The LUT route is the only one in the ladder covering **0° to −18°**.
- Below −18° the sky is the night sky (§5.4), added as emission. The transition must be **continuous**: S21-31 sweeps the Sun in 0.1°
  steps and asserts no luminance step over 2 % (§10).

### 4.5 Aerial perspective replaces the fog

The aerial-perspective froxel volume (in-scattered luminance and transmittance to a depth along each pixel) is applied to opaque surfaces
after lighting: `colour = colour × T + L_inscatter` [R, Hillaire 2020 §5.4]. It gives the correct colour (blue-shifted in-scatter, warm
extinction), correct *direction dependence* (brighter toward the sun) and, with the visibility parameter, the PR 437 look *if the user asks
for it* at a physical meaning. Depth range: Hillaire's 32 km default is for an open world; Cavendish scenes run from a few metres to a few
hundred, with the far march to the world's edge: use **exponentially spaced slices** from 1 m to the far plane [G]. The near meshes and the far
march must both apply it (the seam test, S21-29). The old `fog_density` stays as an artist override that multiplies the Mie scale.

---

## 5. Sun disc, Moon, stars, night sky

### 5.1 The Sun disc and limb darkening

- Angular diameter **0.527° to 0.545°** by season [R, Hillaire 2016 §4.1]. The disc has a uniform-disc radiance of `π/Ω` unit-whites
  (§2.2) *before* the atmosphere; the limb law makes the centre **1.25×** the mean [M, the law as printed]. At the horizon the disc is dimmed
  by the transmittance of §4.4 (to 0.5 % in blue at 2°): the disc turns red and the *bloom* then does the rest.
- **Limb darkening** (Hillaire 2016 App. B [R]): Neckel 1996 gives `factor = 1 − u(1 − μ^a)`, `μ = √(1 − r²)` with `u = 1`,
  `a = (0.397, 0.503, 0.652)` at (680, 550, 440) nm; the other listing is the P5 polynomial `Σ aₖ μᵏ` with a₀ … a₅ per channel, cited to Hestroffer &
  Magnan 1998 *but linked to Neckel & Labs 1994* (an inconsistency in the document). **With `u = 1` the law gives zero at the edge** (not
  physical; the real edge is a few tenths of the centre [N]); the polynomial has a nonzero edge (a₀ = 0.347, 0.261, 0.152). Recommendation: the polynomial,
  as a 3-channel table in the data, with the centre/mean normalisation computed once. **Papers wanted:** Neckel & Labs 1994 and Hestroffer & Magnan 1998.
- **Drawing**: analytic coverage of the disc per pixel (an exact circle–pixel area, not a texture); after the LUTs; the disc is an emitter of
  flux `L_centre × Ω` and the bloom sees it through **S21-20's splat rule** (a sub-6 px emitter feeds a bilinear splat of its exact flux). At 35° vertical
  field of view and 1 080 lines the disc is 16 px across (F ≈ 9.7×10⁶ pixel-whites [D]): with S21-19's default strength 0.03 and a power-law
  point spread, the bloom's radiance is above 1 out to a radius of order 50 to 150 px [D, rough]. That is the glare of a camera pointed at the sun,
  and it will hide the picture. The note therefore asks for a separate **`sun_glare`** strength (default a tenth of the lamp strength) and for
  the cap of §8.2, and for the owner to look at a picture (S21-30).
- **Corona/aureole** is the Mie forward lobe, so it comes with the LUT (Cornette–Shanks g ≈ 0.8). Hosek–Wilkie's `χ` term is the analytic
  form of the same lobe [R].

### 5.2 The Moon

Position and phase: §3.4. Disc and light:

- **Shape and BRDF** (Jensen 2001 §4 [R]): a lit sphere with albedo and elevation maps, **Hapke–Lommel–Seeliger**
  `f = (2/3π) B(φ,g) S(φ) / (1 + cosθ_r/cosθ_i)`, `g = 0.6` (0.4 for rays, 0.8 for craters), `t = 0.1`, average albedo 0.072, a spectral ramp from 70 % at 340 nm to
  135 % at 740 nm ("distinctly redder"); **no limb darkening** (the full disc is as bright at the edge as at the centre).
- **Earthshine**: Jensen's Eq. 1 `E_em = 0.19 · 0.5 [1 − sin((π−φ)/2) tan((π−φ)/2) ln(cot((π−φ)/4))]` W/m² with φ the Moon's phase angle, the Earth
  taken as a second light on the Moon [R]. Earthshine matters in a thin crescent, when the Earth is nearly full as seen from the Moon.
- **Light on the scene**: Jensen's Eq. 5 gives the Moon's irradiance at phase φ from the Lommel–Seeliger integral [R]; Hillaire 2016's
  numbers (0.26 lx, 3 658 cd/m², 7.11×10⁻⁵ sr [R]) anchor the full Moon. The full-Moon disc is **0.115 unit-whites** (§2.2); the two routes
  differ by 33 %, so the slice must check the albedo normalisation against the lunar irradiance models of Kieffer & Stone (ROLO) or Krisciunas &
  Schaefer **(papers wanted)**.
- In the atmosphere the Moon is a **second directional light** [R, Hillaire 2020 §3: "a set of N_light directional lights, e.g. a sun and a
  moon"], using the same LUTs with its own illuminance; twilight-plus-moon is then free.
- **Data**: an albedo map and elevation. NASA's lunar maps are US-government work [N]; confirm and record the licence (§11).

### 5.3 Stars

- **Catalogue**: Jensen used the Yale Bright Star Catalog (about 9 000 stars, about 6 000 to the naked eye, J2000 with proper motion; negligible
  within five centuries) [R]. Hipparcos or the HYG compilation are alternatives **(licences to check; HYG is CC BY-SA, a share-alike licence, so it needs the owner's call)**.
- **Brightness**: `E = 10^(0.4(−m_v − 19)) W/m²` (Jensen Eq. 6; the Sun −26.7, the full Moon −12.2, Sirius −1.6); because we simulate the
  atmosphere, discount its 0.4 mag: `E′ = 10^(0.4(−m_v − 19 + 0.4))` [R]. Naked-eye limit about m = 6 [R]. **Colour**: from B − V to an effective
  temperature to a normalised Planck spectrum, scaled to the irradiance [R].
- **Drawing**: a star is a sub-pixel emitter of a known flux. `bloom-and-post.md` shows that *rasterised* sub-pixel emitters flicker by
  330 to 390 % under a panning camera [R, the repository's note] and that the **splat rule** cures it; stars use the same rule, with an Airy-like
  point-spread (Jensen used the Spencer et al. glare filter [R]). Atmospheric extinction multiplies each star by the LUT's transmittance along the
  line of sight (a star at 5° elevation is dimmed by about 0.4 mag more [D, from the transmittance column of §4.4]).
- **Milky Way, cheap rung**: Jensen used Mellinger's 14400×7200 mosaic with bright stars removed [R]; Mellinger's 2009 mosaic is 648 Mpixel at
  36″/pixel, with light pollution, airglow and zodiacal light subtracted [R, abstract] and "the large-scale galactic and extragalactic
  background … preserved". **Licence unknown to me**; the NASA SVS "Deep Star Maps" are public domain [N, not opened]. A 4 096×2 048 half-float
  octahedral or equirectangular map, scaled so its mean equals the integrated starlight plus galactic light (Jensen: 3×10⁻⁸ and
  1×10⁻⁸ W/m² [R]), is the cheap rung; the catalogue stars are drawn on top, with the catalogue's stars removed from the map so that none counts twice.
- **Width of the rung**: 300 KB for 9 000 stars as float32 (position and flux) [D]; the map 33 MB at 4 096×2 048×RGBA16 (compress or reduce
  for the web).

### 5.4 The night sky background

Jensen 2001 [R, §6]: **airglow** is "the principal source of light in the night sky on moonless nights": emission lines 557.7 nm (O I),
630.0 nm, and the 589.0/589.6 nm Na doublet, at about 110 km in the text and an **80 km** layer in his implementation (the paper is
inconsistent), 5.1×10⁻⁸ W/m²; **zodiacal light** from a table of measured values in ecliptic coordinates (Leinert 1998, not opened);
**integrated starlight** 3×10⁻⁸; **galactic and cosmic light** 1×10⁻⁸. His closing remark: *"the sky is never completely black"*, and
"for a daylight simulation it is less noticeable if the sky intensity is wrong by a factor two, but in the night sky all of the components
have to work together". Recommendation: a **night-sky emission term** added when a ray leaves the atmosphere, built from those
numbers, each component its own data field (so airglow can be turned down). **Light pollution** is deliberately a later rung: Oxford is a lit
city, so a real night there is dominated by skyglow [N]; aggregating the emitter tree's flux into a skyglow term (S21-08's sidecar already holds
the totals) is a good fit but a different task. **Papers wanted:** Leinert et al. 1998; Noll et al. 2012.

### 5.5 Night vision

Jensen: "our scenes are at scotopic viewing levels (rod vision)": he used Ward Larson et al.'s histogram adjustment (rod and cone, loss of
acuity) and a **blue shift** for XYZV images [R]. The bloom note already has the automatic exposure of S21-24. A *Purkinje* shift is a final-pass
data field (`post.scotopic`: off | blue_shift) applied below about 3 cd/m² after exposure; **off in the data look**. **Papers wanted:** Ward Larson
et al. 1997; Kirk & O'Brien 2011.

---

## 6. Clouds

### 6.1 What the two cloud papers say [R, both read in full]

**Schneider & Vos 2015** (Guerrilla; slides; the GPU Pro 7 chapter is the longer account and was **not** opened):

- Two kinds: low **volumetric** layer at **1 500 to 4 000 m** (stratus, cumulus, stratocumulus) and **2D** alto and cirro textures above
  4 000 m, scrolling, cheap. Marched through a **spherical** shell so clouds "descend into the horizon" (and the scale of the scene can
  be forced by shrinking the planet's radius).
- Shape from a **128³ four-channel texture** (Perlin–Worley plus three Worley octaves) and **erosion** from a 32³ three-channel Worley texture, distorted by a
  128² curl texture; **three height-gradient presets** for the cloud types, a coverage value, and a precipitation control; weather as a 2D map
  (R coverage, G precipitation, B type). Drawn within a 35 km radius; 20 MB of memory and about 2 ms on a PlayStation 4.
- March: **64 to 128 potential samples**, the cheap (low-detail) sampler until a cloud is hit, a step back, then the full sampler; stop at α = 1;
  after several empty samples fall back to cheap.
- Light: **six samples in a cone** toward the sun, the last far away for distant shadows; Beer's law `e^{−d}`, a Henyey–Greenstein phase term, and a
  "**powder sugar**" term (the dark rims) as an *ad hoc* darkening with depth (Beer–powder). Rain clouds darkened by raised absorption.
- 20 ms without temporal tricks; **10× faster** with a quarter-resolution buffer updating 1 pixel in 16 and **reprojection**.
- Sky colour of the cloud: ambient rising with height, direct dominated by the sun colour, attenuated by the atmosphere with depth.

**Hillaire 2016** (Frostbite) turns that into a physically based, energy-conserving model [R §5]:

- **Material**: a single participating medium with absorption, scattering and a dual-lobe phase function; extinction 0.04 to 0.06 per m (stratus)
  and 0.05 to 0.12 (cumulus) at 550 nm, albedo ≈ 1 (Hess, Koepke & Schult 1998, via Hillaire).
- **Dual-lobe Henyey–Greenstein** `p = lerp(p_hg(θ,g₀), p_hg(θ,g₁), w)` so that a strong forward lobe does not leave the sun-behind-the-camera side
  dull.
- **Multiple scattering** by **Wrenninge's octaves** [WKL13]: sum `N` copies of the single scattering with `σ_s′ = σ_s aⁿ`, `σ_e′ = σ_e bⁿ`,
  `p′ = p(θ cⁿ)`; energy conservation requires **a ≤ b**; the method "does not represent … side or backward scattering, no cone spread" but
  "works very well in practice". N = 2 or 3 in his figures.
- **Integration**: the analytic `∫₀^d e^{−σ_t x} S dx = (S − S e^{−σ_t d})/σ_t` per step (the Frostbite 2015 course): with the usual
  S-before-T loop 512 samples are needed to converge a thick cloud, with the analytic step **21** [R, Fig. 37]. Clamp σ_t at a tiny ε.
- **Cost**: 0.91 ms at 720p, 1.60 ms at 1080p on an Xbox One (main view); temporal integration with an exponential moving average, jittered samples,
  reprojection.
- **Interactions**: cloud shadow as a **2D texture of transmittance projected onto the world** (a flat-ground assumption near the
  camera), sampled by every opaque and transparent surface, particles and the GI; **aerial perspective applied to the cloud** using the
  transmittance-weighted mean depth `D = Σ T_r(x_n) Depth(x_n) / Σ T_r(x_n)` (Eq. 21); and **clouds affecting aerial perspective**
  (`L_AP = L_AP T_cloud + L_cloud`, Eq. 22): under a thick layer the in-scatter falls and the cloud's own light replaces it.

**Not read:** a later cloud paper by Hillaire. I know of the Frostbite course and the Unreal Engine volumetric cloud and sky work built on it
but could not name a later paper that I could then open: **the owner may have a specific one in mind; please supply it** (Papers wanted).

### 6.2 Rungs

| Rung | What | Cost class | When |
|---|---|---|---|
| **C0** | none; sky from the LUT | 0 | now |
| **C1** | a **2D layer**: a scrolling, tiled coverage texture on a plane (or a shell) at a stated altitude, lit by `T_sun × sun + sky`, an optical thickness `τ` from the texture, a phase function for the silver lining, a **ground shadow** by projecting the same texture along the sun direction (an offset of `h/tan(elevation)`) | a texture fetch per pixel | web and phones; S21-34 |
| **C2** | a **volumetric layer** in the manner of Schneider 2015 and Hillaire 2016 (§6.1): the three noise textures, a coverage and type map, the cheap/full sampler, six cone light samples, octaves of multiple scattering, a dual-lobe phase, the analytic integration | 1 to 2 ms at 720p on 2015 hardware [R]; measure on the 1660 SUPER | S21-35 |
| **C3** | cloud **shadow map**, **aerial-perspective coupling** and the weather (S14-03) as the source of coverage and type | a 2D pass | S21-37 |
| **C4** | cumulonimbus, anvils, cirrus as 2D with lighting, thin-cloud *optical-depth* sun transmission, planets | later | IDEAS |

**Overcast** is C1 with coverage 1, or a CIE-style analytic overcast (the ISO/CIE standard sky set includes "16 different models … from clear
sky to overcast" [R, Hosek 2012 §2.1]); a thick layer lets through only a fraction of the sun, roughly `T ≈ 1/(1 + 0.75 (1 − g) τ)` for the diffuse
transmittance of a conservatively scattering layer (a two-stream result [N]); S21-38 validates it against the volumetric layer.

### 6.3 The temporal-reprojection conflict

Both papers get their speed from **history**: Schneider's one-in-sixteen update with reprojection (10×), Hillaire's jitter and exponential
average. `bloom-and-post.md` §1 lists **TAA as "never for the interactive look"**, and the project rule for emitters is "the same bytes whatever camera
path led to a cell". So a cloud renderer cannot copy the papers. The options:

1. **Cloud dome** (proposed): march the clouds into a low-resolution **latitude–longitude texture** about the camera (as Hillaire's sky-view LUT is a
   function of direction only), with a *fixed* blue-noise per texel and a time-slice cadence: the displayed result is a **pure function of
   (parameters, K)**, where K is the number of slices accumulated (K = 1 interactive, K large for stills); the dome is re-marched when the
   camera moves further than a fraction of the cloud base height. Parallax from a few metres is nil for clouds a kilometre up; for overhead clouds it matters, hence
   the re-march rule. Cost: the march at 512×256 instead of at the screen. Guerrilla's early skydome attempt failed for lack of evolution and pass-overhead
   [R, slides], but a dome that is *re-rendered from the same procedural volume* has neither problem.
2. History-free sparse sampling (a stochastic per-pixel march with a spatial filter), noisier and more expensive.
3. Allow history **only in still-capture mode**, converging to the same image (an accumulation of N jittered frames), and say so in the badge.

I recommend (1) with (3) for screenshots, to be decided by the measurement in S21-36 ("cloud cost and the history-free rule"): this
conflicts with a plan statement, so **the owner should confirm**.

### 6.4 Shadows on the ground

The cloud shadow is `T_c(x, y) = exp(−∫ σ_t dl)` along the sun ray from the ground point to the layer top, stored as a 2D map around the camera
[R, Hillaire 2016 §5.9]. It multiplies the direct sun term of every surface (and, for clouds below the camera, nothing). In Cavendish it
combines with the occupancy-volume sun shadows of S21-03 by a product, and it must **not** enter the data look. Gravity is untouched
(`§7`: these are optical clouds; the *mass* of air and cloud is S14-04's Newtonian-noise business and a different quantity).

---

## 7. Haze and weather

One struct, `WeatherSpec`, read by the sky, the clouds and (later) the sound: `visibility_m`, `ground_fog { height_scale_m, visibility_m }`,
`cloud { coverage, type, layer_base_m, layer_top_m, wind }`, `precipitation { rate_mm_h }`, `ground_wetness`. S14-03 ("Weather — pressure
systems, fronts, clouds, rain") is the physical source; until then the values are authored. **One source of truth**: if the simulation grows
an atmospheric density field, the renderer reads it; it must never keep a second weather.

| State | Medium | Notes |
|---|---|---|
| **Clear** | Mie ×7.7 (V = 50 km), cloud coverage 0 to 0.3 | the default |
| **Hazy** | Mie ×22 (V = 20 km) to ×45 (10 km), more Mie multiple scattering and ground albedo matters (HW: albedo "can almost double sky dome brightness" at turbidity > 6) [R] | the sky desaturates and the horizon brightens; the sun disc's aureole grows |
| **Overcast** | C1 or C2 at coverage 1, the sun term × `T_c`, the sky ambient from the cloud base's scattered light (a CIE-overcast shape [N]) | the sun disc is hidden; the sun-shadow term fades with `T_c`; the look is diffuse |
| **Fog** | an exponential **height** profile with a scale height of 100 to 500 m [G], extinction `3.912/V`, grey-white because droplets scatter with an albedo near 1 and strongly forward (HW use Eldridge 1961 droplet distributions and a turbidity ≈ 60 for dense fog [R]) | replaces PR 437's fog *when asked for*; the colour is the medium's, not a constant |
| **Rain** (later) | extinction from the drop-size distribution (Marshall–Palmer [N]), streaks in screen space, `ground_wetness` darkening albedo and adding a specular layer, a rainbow needs the Mie phase spectrum (Sadeghi et al. 2012 [N]) | **Papers wanted**; coupling to the sound slice's rain source |

The visibility-to-Mie conversion is `k(V)` of §1.3. Each state is a **preset**; the look's badge says `sky: clear, 50 km, sun +32°`.

---

## 8. Meeting the tone curve, bloom, exposure and the lamps

### 8.1 The curve

The shipped Khronos PBR Neutral curve (identity less 0.04 below its knee, strictly increasing, hue-preserving) compresses the sun disc to
white; it cannot show the aureole or the limb (the disc is white 1 000 times over). That is correct for a camera. Nothing in the sky changes
the curve; **the exposure and the pre-exposure (§2.3) decide what lands below the knee**.

### 8.2 The brightest things

The sun disc (5.7×10⁴) and the Moon at night exposure (0.115 × 2^18.6 = 4.4×10⁴) are the two emitters in the scene whose flux is 4 to 5 orders
above anything else. Rules:

1. **Pre-exposed uniforms** (§2.3) so that f16 holds the whole frame; the **disc is clamped to a cap of 6×10⁴** (just under the format's maximum) *only
   at the framebuffer*, while its flux is delivered to the bloom **analytically by the splat rule** (S21-20): the clamp does not lose energy where it
   matters. A test makes sure that EV 0 to +3 does not produce `inf` or `NaN` anywhere in the chain.
2. **`sun_glare`** as its own strength, because at 0.03 a sun in the frame whites out a patch of order 100 px (§5.1). A look decision for the
   owner (default a tenth).
3. The **automatic exposure** (S21-24) already rejects emitters by a 50 to 95 % percentile window [R, bloom note]; the sun's few hundred pixels
   fall outside it.

### 8.3 Lamps at night

The emissive note's lamp radiance is "relative to the reference white" (`radiance: 40` in its example). At night, exposure is +18.6 EV
(Moon-lit), a lamp at 40 is **40 × 2^18.6 = 1.5×10⁷** white: a blinding source, which is right for a bare LED and wrong for a frosted
lantern. Real values: a bare LED lamp 10⁶ to 10⁷ cd/m² (about 30 to 300 unit-whites) and a road surface lit to 5 to 20 lux about 1.6×10⁻⁴ to 6×10⁻⁴
unit-whites [N]. So:
- the glow data should carry **cd/m² or lux** as the *authored* unit with the reference white **defined in lux** (10⁵ lx by default) so both
  agree; S21-07's relative unit stays, with `1.0 ≡ E_sun/π` written in the schema's description; **owner: confirm**.
- With a street lamp in the frame the auto-exposure follows the lit road (a few stops above moonlight), and **the Moon and the stars vanish**
  from the picture, as they do to the eye under street lights. That is a consequence, not a bug; a test for the *moon-only* night uses a scene
  with no lamps in the metering window.

### 8.4 Banding

A sky gradient at 8 bits shows stairs unless dithered. The final pass should add a **fixed** (spatial, not temporal) ±0.5 LSB blue-noise
or hash dither before the sRGB encode: not "film grain" (`bloom-and-post.md` says never: noise that changes in time); a fixed pattern is the same
bytes every frame [D]. S21-40 tests the gradient's number of distinct codes and the absence of a temporal change.

### 8.5 The data look

The data look **never** draws any of this: flat sky colour, no LUT, no stars, no clouds, no exposure, as `a-look-layer.md` and
`bloom-and-post.md` §4.1 require. A control: the same bytes with `sky.*` set on and a data look.

---

## 9. What the literature validates against

- **CIE clear sky**: Bruneton 2008 (Fig. 6, 7) shows the model against the CIE standard clear sky (`F_CIE`, Eq. 2 of Hosek) with `ᾱ = 0.1,
  β_M = 2×10⁻⁵, g = 0.76, H_M = 1.2 km` [R].
- **Measured skies**: Kider et al. 2014 (HDR captures of one clear day, 17 times, 81 directions) as used by Bruneton 2017 [R] and Wilkie 2021 [R, Fig. 7].
  **Papers wanted:** Kider et al. 2014; the dataset's licence.
- **Path-traced truth**: Hillaire 2020 compares against a delta-/ratio-tracing path tracer (daytime RMSE 0.94, 1.74, 5.07 ×10⁻³, sunset, 150° views with the
  Earth's shadow, a Mars-like and a thick-atmosphere planet) [R]; Hosek 2012 against a brute-force path tracer and fisheye photographs (a
  hazy sunrise at T = 9) [R].
- **Furnace and conservation** (my own, no paper needed): a non-absorbing medium and albedo 1 returns what it receives; a slab of albedo 1
  conserves energy (`R + T = 1` within the integrator's tolerance); transmittance LUT against a 4 096-step integral.
- **The data in this note**: M2, M3 and M7 against astropy; M5's transmittance against a flat-slab control.

---

## 10. Recommendation as a ladder, and the tasks

The order is by *what changes the picture most for the least risk*; each task has a CPU twin and a control arm, and none touches the data
look. Numbers in the tasks are the ones measured above; tolerances for new GPU work are written *before* the first run in each brief
(the repository's rule).

| Task | What | After |
|---|---|---|
| **S21-26** | Time, site and the astronomical series as data (`SkyClock`: UTC two-part JD, latitude, longitude, height; Sun by the USNO series, Moon by Jensen's; shared with S14-01) | S21-02 |
| **S21-27** | Photometric unit and **pre-exposure** (the unit white in lux, the f16 pre-exposure from the sky state, the exposure range, the cap and the bloom-safe sun) | S21-17, S21-18, S21-26 |
| **S21-28** | The **LUT atmosphere** on the CPU twin and the GPU: `AtmosphereSpec`, the four LUTs, the order-by-order and path-traced references, the visibility conversion | S21-26 |
| **S21-29** | **Aerial perspective replaces the fog**: the froxel volume on near and far, the seam test, the picture test at 400 m | S21-28, S21-04 |
| **S21-30** | **Sun and Moon discs**: coverage, limb darkening, phase, earthshine, flux into the bloom by the splat rule | S21-28, S21-20, S21-26 |
| **S21-31** | **Twilight and the night sky**: the Moon as a light, the emission terms (airglow, zodiacal, starlight, galactic), the continuous sweep from +10° to −20° | S21-28, S21-30 |
| **S21-32** | **Stars** from a catalogue with colour, extinction and the splat rule | S21-31, S21-20 |
| **S21-33** | **Milky Way** map (the cheap rung) and the star-removal bookkeeping | S21-32 |
| **S21-34** | **Clouds C1**: the 2D layer, its ground shadow and overcast | S21-28 |
| **S21-35** | **Clouds C2**: the volumetric layer (noise, march, octaves, dual lobe, analytic integration) | S21-34 |
| **S21-36** | **Cloud cost and the history-free rule**: the dome against the screen-space march, measured | S21-35 |
| **S21-37** | **Cloud shadow map and the aerial-perspective coupling** | S21-35, S21-29, S21-03 |
| **S21-38** | **Haze and weather presets** (`WeatherSpec`; clear, hazy, overcast, fog) | S21-29, S21-34 |
| **S21-39** | **Rain and wetness** (later; extinction, streaks, wet albedo; rainbow optional) | S21-38 |
| **S21-40** | **The day against the tone curve, bloom and lamps**: a 24-hour sweep, night exposure, banding, the white balance, the scotopic option | S21-31, S21-27, S21-24 |
| **S21-41** | **The sky panel and the record**: `SkySpec` schema and panel, presets, screenshots at six times and four weathers, the validation cases, `ARCHITECTURE.md`, the extending recipe | all |

**Plan change.** S21-04's title pairs the analytic gradient with a Hillaire atmosphere "with the planet world" (S24). The gradient half stays with S21-04; the atmosphere for a ground observer moves to S21-28 to -31, and the planet and space view stay with S24. S21-04 has no seam test of its own: the seam test is new in S21-29. (The atmosphere half is carried by S21-28 to -31 because the ladder is useful on a
flat patch too; the planet and the space view stay with S24.)

---

## 11. What I could not verify, Papers wanted, questions

### 11.1 Read in full, with the version I read

- Bruneton & Neyret, *Precomputed Atmospheric Scattering*, Computer Graphics Forum 27(4), 1079–1086, 2008 (EGSR 2008). HAL copy
  `inria.hal.science/inria-00288758` (the authors' manuscript), 9 pages, **all read**.
- Hillaire, *A Scalable and Production Ready Sky and Atmosphere Rendering Technique*, Computer Graphics Forum 39(4), 2020 (EGSR 2020).
  `sebh.github.io/publications/egsr2020.pdf` (the author's copy), **all read**.
- Hosek & Wilkie, *An Analytic Model for Full Spectral Sky-Dome Radiance*, ACM Transactions on Graphics 31(4), 95, 2012. The **SIGGRAPH 2012
  preprint** ("To appear in ACM TOG 31(4)") at `cgg.mff.cuni.cz/projects/SkylightModelling/`, **all read**; I did not have the published
  typeset version. The 3-clause BSD C source (v1.4a) was opened for its licence header only.
- Also read: Schneider & Vos 2015 (the slides, all 99 pages' text; **not** the GPU Pro chapter); Hillaire 2016 (Frostbite course, sections 4 and 5
  and Appendices B and C; the rest skimmed); Jensen et al. 2001 (all sections used above, with the Appendix series); Bruneton 2017 (the
  abstract, §12 and §14, Table 3 and the conclusion; the rest skimmed); Wilkie et al. 2021 (abstract, introduction, §3 to §5, the dataset
  sizes; polarisation, tensor decomposition and the renderer left unread); Wilkie & Hošek 2013 (the limb-darkening remark only); Mellinger
  2009 (abstract); USNO's "Approximate solar coordinates" page.
- Skimmed, not relied on: Preetham et al. 1999 (turbidity and the model's range, via Hosek 2012's account of it).

### 11.2 Could not open (all listed in the text above as [N] or "wanted")

The NREL Solar Position Algorithm report (the host was refused by the session's proxy: not needed at rendering grade; M2 shows a 1′ series is
enough); Hillaire's 2015 Frostbite volumetric course (404 at the address I tried); Wrenninge et al.'s 2013 talk (host refused); Neckel & Labs
1994 (ADS answered 502); Leinert et al. 1998 and Hess et al. 1998 (403); Sadeghi et al. 2012 (404).

### 11.3 Papers wanted (full references; owner, please supply what you have)

1. M. Wrenninge, C. Kulla, V. Lundqvist, "Oz: The Great and Volumetric", ACM SIGGRAPH 2013 Talks, 46:1. doi 10.1145/2504459.2504518. (the multiple-scattering octaves)
2. S. Hillaire, "Physically Based and Unified Volumetric Rendering in Frostbite", SIGGRAPH 2015 Course *Advances in Real-Time Rendering, Part I*. doi 10.1145/2776880.2787701. (the analytic scattering integration)
3. A. Schneider, "Real-Time Volumetric Cloudscapes", in W. Engel (ed.), *GPU Pro 7*, CRC Press, 2016, pp. 97–127. (the full account of the 2015 talk)
4. A. Schneider, "Nubis: Authoring Real-Time Volumetric Cloudscapes with the Decima Engine", SIGGRAPH 2017 Advances in Real-Time Rendering (and any later Nubis talk). (Hillaire's *later* cloud work, if the owner meant something else, name it.)
5. A. Bouthors, F. Neyret, N. Max, É. Bruneton, C. Crassin, "Interactive Multiple Anisotropic Scattering in Clouds", I3D 2008, 173–182. (a high-quality reference for the cloud phase function and collectors)
6. H. Neckel, D. Labs, "Solar limb darkening 1986–1990 (λλ 303 to 1099 nm)", Solar Physics 153, 91–114, 1994; H. Neckel, "On the wavelength dependency of solar limb darkening (λλ 303 to 1099 nm)", Solar Physics 167, 9–23, 1996; D. Hestroffer, C. Magnan, "Wavelength dependency of the solar limb darkening", Astronomy & Astrophysics 333, 338–342, 1998.
7. M. Hess, P. Koepke, I. Schult, "Optical Properties of Aerosols and Clouds: The Software Package OPAC", Bulletin of the AMS 79(5), 831–844, 1998.
8. C. Leinert et al., "The 1997 reference of diffuse night sky brightness", Astronomy & Astrophysics Supplement 127, 1–99, 1998; S. Noll et al., "An atmospheric radiation model for Cerro Paranal", Astronomy & Astrophysics 543, A92, 2012.
9. H. H. Kieffer, T. C. Stone, "The Spectral Irradiance of the Moon", The Astronomical Journal 129, 2887–2901, 2005 (ROLO); K. Krisciunas, B. E. Schaefer, "A model of the brightness of moonlight", PASP 103, 1033–1039, 1991.
10. G. Ward Larson, H. Rushmeier, C. Piatko, "A Visibility Matching Tone Reproduction Operator for High Dynamic Range Scenes", IEEE TVCG 3(4), 291–306, 1997; R. Kirk, J. O'Brien, "Perceptually Based Tone Mapping for Low-Light Conditions", ACM TOG 30(4), 42, 2011.
11. J. Kider, D. Knowlton, J. Newlin, Y. Li, D. Greenberg, "A Framework for the Experimental Comparison of Solar and Skydome Illumination", ACM TOG 33(6), 180, 2014 (the measured sky).
12. CIE S 011/E:2003 / ISO 15469:2004, *Spatial distribution of daylight — CIE standard general sky* (the clear and overcast formulas).
13. R. Reda, A. Andreas, "Solar position algorithm for solar radiation applications", Solar Energy 76(5), 577–589, 2004 (NREL/TP-560-34302), and J. Meeus, *Astronomical Algorithms*, 2nd ed., Willmann-Bell, 1998 (if an arcsecond ephemeris is ever wanted for rendering).
14. A. Sadeghi, A. Muñoz, P. Laven, W. Jarosz, F. Seron, D. Gutierrez, H. W. Jensen, "Physically-based simulation of rainbows", ACM TOG 31(1), 3, 2012; J. S. Marshall, W. M. K. Palmer, "The distribution of raindrops with size", J. Meteorology 5, 165–166, 1948; K. Garg, S. Nayar, "Photorealistic rendering of rain streaks", ACM TOG 25(3), 996–1002, 2006. (rain)
15. A. Mellinger, "A color all-sky panorama image of the Milky Way", PASP 121, 1180–1187, 2009 (the data's licence, not the paper).
16. J. Haber, M. Magnor, H.-P. Seidel, "Physically-based simulation of twilight phenomena", ACM TOG 24(4), 1353–1373, 2005; O. Elek, P. Kmoch, "Real-time spectral scattering in large-scale natural participating media", SCCG 2010. (twilight alternatives, optional)

### 11.4 Not verified

- The M6 multiple-scattering numbers against an order-by-order reference (§1.4); the multiple-scattering octave values `a, b, c` for clouds (I give none: Hillaire's
  figures use N = 2 to 3 and the values are the builder's to tune against a path-traced slab).
- The Moon's absolute scale (§2.2), the moonless sky's illuminance, and every [N] (Koschmieder's 3.912, Bennett refraction, the two-stream overcast, bare-LED
  luminance, the lamp-lit road).
- That the bloom of the sun is too strong at 0.03 (§5.1 is arithmetic, not a picture).
- Anything on a GPU: all costs for the new passes are **[G]** until S21-28 measures them on the 1660 SUPER and in the browser. Hillaire's
  numbers are from a GTX 1080 and an iPhone 6s.
- The site's coordinates (§3.1).

### 11.5 For George / the owner

1. **For George:** the AION-10 site's latitude, longitude and height (the repository has "the Beecroft Building, Oxford" and nothing numeric); until
   answered the note uses 51.76° N, 1.26° W, 60 m [N].
2. **Owner:** the cloud history rule (§6.3): cloud dome and a still-mode accumulation, or an exception to the "no TAA" rule for the sky only.
3. **Owner:** the default visibility (50 km proposed) and whether the *clear* look should use Hillaire's very clean default instead.
4. **Owner (licences, your call):** the Milky Way map and star catalogue to ship (Mellinger's mosaic licence unknown to me; NASA SVS Deep Star
   Maps [N]; Yale BSC or Hipparcos), the Moon maps, and **code reuse**: Hillaire's reference code is MIT, Bruneton's BSD-style (both `raw.githubusercontent.com`
   `LICENSE` files, opened), Hosek–Wilkie's 3-clause BSD [R]. The plan here is to *implement from the papers* and to use the codes only as test
   oracles, with the attribution in the tests' headers.
5. **Owner:** which "later Hillaire cloud work" you meant (§6.1).
6. **Owner:** `sun_glare` and the default white balance are look decisions; I would like to see a picture before choosing.

### 11.6 Further questions (not chased)

Polarisation (blue-sky polarisation, a possible optical-filter look); refraction's flattening of the setting sun; moon libration; a lunar eclipse
(Jensen could not do it either); the Earth's shine on the Moon's night side; planets and bright comets as emitters; aurora; a 3D (froxel) weather volume
for localised showers; sky from a flat patch with a finite world (horizon masking by the world's edge); the sound and the sky's weather in one struct;
lightning as an emitter (S21-08's tree); city skyglow from the emitter tree; HDR display output (a wider tone range would change §8).

---

## Sources

- Bruneton, E., Neyret, F., *Precomputed Atmospheric Scattering*, CGF 27(4):1079–1086, 2008 — https://inria.hal.science/inria-00288758
- Hillaire, S., *A Scalable and Production Ready Sky and Atmosphere Rendering Technique*, CGF 39(4), 2020 — https://sebh.github.io/publications/egsr2020.pdf (code: https://github.com/sebh/UnrealEngineSkyAtmosphere, MIT)
- Hosek, L., Wilkie, A., *An Analytic Model for Full Spectral Sky-Dome Radiance*, ACM TOG 31(4):95, 2012 — https://cgg.mff.cuni.cz/projects/SkylightModelling/ (preprint and BSD-3 C source)
- Wilkie, A., Vevoda, P., Bashford-Rogers, T., Hošek, L., Iser, T., Kolářová, M., Rittig, T., Křivánek, J., *A Fitted Radiance and Attenuation Model for Realistic Atmospheres*, ACM TOG 40(4):135, 2021 — https://cgg.mff.cuni.cz/publications/skymodel-2021/
- Bruneton, E., *A Qualitative and Quantitative Evaluation of 8 Clear Sky Models*, IEEE TVCG, 2016/2017 — https://arxiv.org/abs/1612.04336
- Schneider, A., Vos, N., *The Real-time Volumetric Cloudscapes of Horizon: Zero Dawn*, SIGGRAPH 2015 Advances in Real-Time Rendering — https://advances.realtimerendering.com/s2015/
- Hillaire, S., *Physically Based Sky, Atmosphere and Cloud Rendering in Frostbite*, SIGGRAPH 2016 Course — https://media.contentapi.ea.com/content/dam/eacom/frostbite/files/s2016-pbs-frostbite-sky-clouds-new.pdf
- Jensen, H. W., Durand, F., Dorsey, J., Stark, M. M., Shirley, P., Premože, S., *A Physically-Based Night Sky Model*, SIGGRAPH 2001 — https://graphics.stanford.edu/~henrik/papers/nightsky/nightsky.pdf
- Preetham, A. J., Shirley, P., Smits, B., *A Practical Analytic Model for Daylight*, SIGGRAPH 1999 (skimmed)
- Wilkie, A., Hošek, L., *Predicting Sky Dome Appearance on Earth-like Extrasolar Worlds*, SCCG 2013 (limb-darkening remark only)
- Mellinger, A., *A Color All-Sky Panorama Image of the Milky Way*, arXiv:0908.4360 (abstract)
- U.S. Naval Observatory, *Approximate Solar Coordinates* — https://aa.usno.navy.mil/faq/sun_approx
- Repository: `docs/research/bloom-and-post.md`, `docs/research/emissive-light.md`, `docs/slices/S21/TASK-S21-02-report.md`, `docs/research/gradiometer-environment.md` §2.3, `reference/milestones/M17-site-and-baseline.md`, `plan/tasks.yaml`
- Measurements: `docs/research/atmosphere/` (`CRITERIA.md`, `m1_fog.py` … `m7_moon.py`, `atmo.py`, `common.py` and the `*.out` files)
