# Bloom, an HDR pipeline and the other post effects: design, measurements and a task split

*Research note, 8 December 2026, for the owner's request of the same day (bloom and similar effects). Belongs to slice S21 (the look).
Continues `docs/research/voxel-lighting.md` (tone curve, looks as data) and `docs/research/emissive-light.md` (glow radiance above 1,
relative to a reference white, no exposure model). No engine code was written and no GPU was available; the measurements are CPU scripts in
[`bloom-and-post/`](bloom-and-post/).*

Markers: **[R]** read in this repository. **[M]** measured by a script in `bloom-and-post/` (numpy, seeded, criteria written at the head of each script
before the numbers; logs `*.out.txt`). **[W]** read on the web this session (what was read is said in the sources). **[S]** from the literature as I know it,
not re-read; a builder confirms the detail it leans on. **[D]** derived here. **[G]** a guess or estimate that a slice must measure: every
millisecond figure for the 1660 SUPER or the web is [G].

---

## 0. Summary

1. **Do it, as a small pipeline that exists only in the beauty look.** The recommended chain is: world pass into a `rgba16float` 4x multisampled
   linear target → a custom resolve that gives the bloom its plain linear average → a **dual-filter pyramid** (Jimenez's 13-tap down, 3x3 tent up, six levels) whose
   **per-level weights are data and sum to 1** → a **final pass** that adds the bloom by `lerp(scene, bloom, k)`, applies exposure and the tone curve **per MSAA sample**
   (so that the picture is anti-aliased exactly as today's is), averages in linear light and encodes to the pane's sRGB8 target. When no post effect is on, the pane
   **skips the whole route** and draws as it does today, so "bloom off is bit identical" is true by construction, not by luck (section 1.3).
2. **Energy.** The normalised chain conserves energy: sum(bloom)/sum(input) = 1.000000000 at 1024² for the 13-tap, the box and the dual-Kawase chains [M].
   The article-style additive chain (every level added with weight 1) multiplies the energy by the number of levels (6.00 for six) [M]: that is a trap to avoid.
   The **Karis average does not conserve energy** (0.98 for a unit pixel, **0.63 for a pixel of flux 40**) [M] and is left out. A **threshold** makes the total
   energy depend on where a sub-pixel emitter sits (5 to 15 % peak to peak, against 0.001 % without at exact coverage; the rasteriser adds its own, item 4) [M] and is left out of the default.
3. **The shape of the glow is data.** Fitting the six level weights to a target by non-negative least squares gives the realised 50 % and 90 % energy radii within
   4.7 % and 12.0 % of a Gaussian target and 2.2 % and 0.4 % of a power-law one [M]; uniform weights miss the 90 % radius by a factor of 2 to 3.4 (43.6 px against 12.9 and 20.9) [M]. So "an emitter's bloom radius follows the chosen point spread function"
   is a test that can be written, with a control.
4. **Stability under motion is decided by the rasteriser, not by the filter.** A 0.2 px emitter of constant flux panned at sub-pixel steps, drawn with 4x MSAA, makes the bloom
   flicker by **330 to 390 %** (and its total energy by 457 %) *whatever filter follows*; drawn at exact coverage the same filters flicker 3 to 15 % [M]. **A one-pixel minimum footprint is not enough** (the first version of this note said it was; the review of PR 429 found the contradiction and a sweep confirmed it): the flux that 4x MSAA delivers varies by 45 % peak to peak at 1.3 px, 16 % at 3.3 px, 9 % at 5.7 px and at most 8.4 % at 6 px and above; only whole-pixel sides, a special case of the rotated grid, give 0 [M]. The fix is a **flux splat**: an emitter under about 6 px across feeds the bloom a bilinear splat of its exact flux (radiance times area) at its centre, which is smooth in position (flicker 0.2 to 1.7 %, delivered flux constant to 0.001 %, at every size tried) [M]. The filter's own shift variance (swim) is 5.6 % for the 13-tap, 3.7 to 4.4 % with a full-resolution binomial prefilter, and 47 % for the naive 2x2 box [M]: the
   pre-registered 5 % criterion is missed by the plain 13-tap (section 3.4).
5. **Format.** `rgba16float` for the scene target (renderable and blendable in core WebGPU, 8 bytes a pixel [W]). `rg11b10ufloat` is half the size but needs an optional feature on the web and shifts 36 % of
   colours by at least one sRGB code, against 2 % for `rgba16float` [M]: it fails the byte-compatibility test and is not worth the saving (section 1.1).
6. **Memory and cost [G]:** a 1080p pane goes from 39.6 MiB to about 92 MiB of targets (+53 MiB) when the route is on, and the chain costs an estimated 0.3 to 0.6 ms on the 1660 SUPER. Four panes: 370 MiB.
7. **Recommendations, one line each (section 5):** exposure as a fixed value, **now**; bloom, **now**; haze from the light volume, **later**, and it is the right way to get shafts of light; automatic exposure, **later**;
   glare streaks by an FFT kernel, **later, reference tier only**; vignette, **later, default off**; depth of field, **later, screenshots only**;
   lens flare and ghosts, film grain, motion blur, chromatic aberration, TAA: **never** for the interactive look, each for a reason that is a rule of this project.
8. **Eight tasks, TASK-S21-17 to 24** (section 7), each with a pass criterion and a control arm. Three pre-registered criteria were missed and are reported as missed (sections 1.1, 3.3, 3.4).

---

## 1. The HDR pipeline it needs

### 1.1 What exists, and the target format

[R] Each pane is `Rgba8UnormSrgb` (`COLOUR_FORMAT`, `crates/cav-render/src/renderer.rs`), rendered at 4 samples (`SAMPLES = 4`) into a multisampled `Rgba8UnormSrgb` target and resolved in hardware, with
`Depth32Float(Stencil8)` and a conservative `R32Float` resolved depth beside it. Shaders sum in linear light and the target encodes. **The code has no tone curve yet**: TASK-S21-02 is not built, so the
"tone curve in the same fragment shader" is the plan, and the glow palette of S21-07 is uploaded to a buffer no shader reads yet. Everything below is therefore a design for what S21-02 will leave behind, and
the first recommendation is to ask S21-02 to leave the curve as **one WGSL function in its own include file**, which the final pass then reuses without copying.

WebGPU's texture-format table, read from the specification source (`gpuweb/spec/index.bs`, main, 8 Dec 2026) [W]:

| Format | Render attachment, blending | Storage (write-only) | Bytes a pixel | Note |
|---|---|---|---|---|
| `rgba16float` | yes, blendable (table row: render attachment and blendable ticked; the multisample and resolve cells carry the compatibility-mode condition "if `core-features-and-limits`") | yes | 8 | sampled as filterable float |
| `rg11b10ufloat` | **only if the feature `rg11b10ufloat-renderable` is enabled**; that feature also allows blending, multisampling and resolve; `texture-formats-tier1` enables it | with `texture-formats-tier1` | 4 | 6, 6 and 5 mantissa bits |
| `rgba32float` | render attachment yes; **blending only with `float32-blendable`** | yes | 16 | not needed |

The feature `rg11b10ufloat-renderable` was reported by 99 % of 807 devices in the last 30 days and `float32-blendable` by 87 % (webgpu.report, as returned by a search; not opened) [W]. wgpu 30.0.2 is pinned in `Cargo.lock` [R];
the wgpu docs for 31.0.1 list `RG11B10UFLOAT_RENDERABLE` and `FLOAT32_BLENDABLE` among `Features` [W]; confirm the names against 30.0.2.

**Measured round trip** ([M] `hdr_formats.py`; 400 000 colours, an 8-bit sRGB albedo times a light of 0.02 to 1.5 and 20 % of them at 1 to 8, through the Khronos PBR Neutral curve to an 8-bit sRGB code):

| Intermediate | colours whose code differs | by 2 codes or more | worst |
|---|---|---|---|
| `rgba16float` | **1.98 %** | 0 % | 1 |
| `rg11b10ufloat`, round to nearest | 36.1 % | 0.19 % | 2 |
| `rg11b10ufloat`, truncate | 54.4 % | 4.2 % | 4 |
| control: 8-bit unorm, linear | 88.6 % | 50.9 % | 155 |

*The pre-registered criterion for `rgba16float` ("at most one code in at most 1 % of colours") is missed: 1.98 % differ by one code.* So **a forced HDR route cannot be called bit identical to today's picture**; it
is within one code, and the claim "bloom off is bit identical" must rest on skipping the route (section 1.3), which is what the design does. `rg11b10ufloat` fails any byte-compatibility test and its blue channel steps at 1.6 % of the value; it
is not recommended even though it halves the 4x MSAA colour target. **Recommendation: `rgba16float` for the scene and the whole bloom chain, one format everywhere.** The adapter's `get_texture_format_features` check at
start-up gates the route (badge "post: unavailable" on failure, never a panic).

### 1.2 Where the tone curve moves to, and what that does to MSAA

The Khronos curve is **not the identity** below its knee: it subtracts 0.04 from base colours in 0.08 to 0.8 (its README gives, in LaTeX, c_out = c_in − F90 for all input colours with 0.08 ≤ R, G, B ≤ 0.8, F90 = 0.04; a paraphrase, not a quotation) [W]. So "the tone curve moved to a
final pass gives the same bytes as today" has a precise meaning only against *the same curve run in the fragment shader*, not against the picture before S21-02. The test of S21-17 is stated that way.

The subtle part is the resolve. Today the curve (when S21-02 lands) would run per sample and the hardware would average the encoded results in linear light. If the HDR samples are resolved by a plain average first and the
curve runs after, a bright emitter's edge loses its anti-aliasing: an edge pixel with one of four samples at radiance 10 over a 0.2 background is 163 today and 252 after averaging first, **a difference of 89 codes**; the
Karis-weighted resolve (1/(1+luma)) is still 23 to 47 codes away for radiance 10 or more [M] (`hdr_formats.py`, the criterion of 2 codes for E ≤ 1 is also missed: 5 to 9 codes already at E = 1). So:

- the final pass **reads the multisampled HDR texture** (`texture_multisampled_2d`, `textureLoad` per sample, as `depth_resolve.wgsl` already does for depth [R]), adds the bloom and the exposure to **each sample**, applies the curve, averages the
  four results in linear light and writes the sRGB8 pane. With the bloom off this reproduces today's resolve (to the rounding of the encode, which is why the claim is "within one code" for the forced route and "equal" only for the skipped route);
- the bloom's own input is a **plain linear average** of the samples (a separate small resolve pass into a 1x `rgba16float`), because light is linear and energy must be conserved; the anti-aliasing of the displayed image does not come from it.

Reading 4 samples of an 8-byte target at 1080p is 66 MB, about 0.2 ms at the 336 GB/s of the card [D, G].

### 1.3 Two routes, one of them today's

A pane's look decides the route; the route is a property of the pane's targets, built when the look changes:

- **Display route (today):** world pass → `Rgba8UnormSrgb` 4x → hardware resolve. Used by the data look always, and by the beauty look when exposure is 0 and bloom is off. No new pass runs, so the bytes cannot change.
- **HDR route:** world pass → `rgba16float` 4x (+ depth) → bloom resolve → chain → final pass → the same `Rgba8UnormSrgb` pane texture the rest of the app reads.

The fragment shaders write linear light in both routes; the only difference is the target format and where the curve and the encode happen. A data pane is **never given** the final pass; it
is refused at the look (section 4.1), so "the data look's bytes are unchanged with every effect on" is a refusal plus a test, not a hope.

### 1.4 Exposure

The emissive note fixes glow in units of a reference white, with no exposure model. Keep that meaning: **exposure is one multiplier, `2^EV`, applied before the curve in the final pass; EV 0 is the identity** and leaves every glow figure in the
note true. It is a `LookSpec` field (section 4.1), fixed per look. **Automatic exposure is later**, for these reasons:

- It is a function of history unless made otherwise. Adaptation `e ← e + (target − e)(1 − exp(−dt τ))` (Tardif's formula, with τ about 1.1 [W]) depends on wall-clock `dt`, so two runs of the same camera path produce different frames. The project's rules (no flicker, a cell's bytes a
  function of the world and not of the camera's history) say how to fit it: the **target** is a pure function of the current frame's histogram (integer atomics, order independent); screenshots and tests use the **instant** mode (no adaptation); the interactive mode low-passes in EV space on a **fixed 1/60 s virtual step**
  per presented frame, and the badge shows the current EV. This is S21-24.
- The meter must reject emitters. A geometric-mean meter without rejection moves 0.13 EV when a lamp of radiance 2000 covers 1 % of a 1080p frame and 1.33 EV at 10 % [M]; a 50 to 95 % percentile window does not move at all until
  the lamp covers 5 % of the frame [M]. Tardif's own histogram has 256 bins over log2 luminance −10 to +2 and drops only the near-black bin [W]; the high-end rejection is the addition.
- A sub-pixel emitter cannot flicker an average meter: 2 pixels of 2000 move the geometric mean by 1e-5 EV [M].

---

## 2. Bloom methods

| Method | What it is, source | Cost (per frame, 1080p) | Energy | Stable under motion |
|---|---|---|---|---|
| Naive mip chain (2x2 box down, bilinear up) | the baseline | lowest | conserved when normalised | **no**: swim 47 % [M]; Bjørge's talk shows the same blocky failure with a bright pixel in a block [W, slides read] |
| Kawase blur | iterated four-tap with growing offsets at (partial) resolution; described in Bjørge's talk as "sampling four corners at increasing distance … ping-ponging between two equally sized textures" [W] (Kawase's own GDC 2003 slides could not be fetched: [S]) | five full-resolution passes here | conserved, 1.000000000 [M] | **yes**: swim 0.000 % at full resolution [M] (shift invariant), but five full-resolution passes and a short reach |
| Dual filter / dual Kawase | Bjørge, "Bandwidth-efficient rendering", SIGGRAPH 2015: downsample by sampling "four pixels covering the target pixel" plus "four samples on the corners" (5 samples, with bilinear in between), a different upsample kernel, "the sampling distance is constant"; he reports it "equivalent to the output from the Kawase filter, but at much less cost" and needing 7 % of the linear-sampling bandwidth [W, slides read; the kernel weights are the commonly reproduced ones, [S]] | 5 + 8 taps a pixel, on a pyramid (a third of the pixels in total) | conserved [M] | swim 6.8 % (3.7 % with a binomial prefilter) [M] |
| Call of Duty: AW (Jimenez 2014) | a 13-tap downsample (weights 0.125 centre, 0.03125 corners, 0.0625 edges, 0.125 for each of four inner taps, as printed in the LearnOpenGL article) and a 3x3 tent upsample, applied pyramid-wise; "a pyramidal filter hierarchy that improves temporal stability and robustness" [W: the iryoku page and the LearnOpenGL article read; the talk's slides are a 408 MB file the fetcher refused, **not read**] | 13 bilinear taps down (36 texel reads), 9 up, per pixel of a pyramid that holds a third of the pixels | conserved when normalised [M] | swim 5.6 % [M] |
| Unreal "standard" bloom | a Gaussian per level, "multiple blurs name Blur1 to 5 in the resolution 1/2 (Blur1) to 1/32 (Blur5)"; "has a significant performance advantage but it is not conservative" [W, Epic docs read] | similar to the pyramid | not stated | not stated |
| Unity (URP, HDRP) | thresholded: URP `Threshold` default 0.9 in gamma space, `Scatter` 0.7, `Clamp` 65472, 6 iterations; HDRP: "a value higher than 0 will break the energy conservation rule" [W, both pages read]; HDRP's high-quality prefilter "use 13 samples instead of 4" | similar | the HDRP page says a threshold breaks it, which [M] confirms | not stated |
| Physically based glare by convolution | Spencer, Shirley, Zimmerman and Greenberg, "Physically-based glare effects for digital images", SIGGRAPH 1995, pp. 325 to 334, doi 10.1145/218380.218466: a psychophysically based point spread function that "can substantially increase the perceived dynamic range" [W: Cornell page and abstract only; **the paper's equations were not read**, so the kernel below is a stand-in] | an FFT: section 2.3 | the kernel integrates to 1 by construction | shift invariant, by definition |
| Unreal "convolution" bloom | a texture kernel convolved "accelerated by use of a Fast Fourier Transform"; "designed for use with … in-game or offline cinematics or on high-end hardware" [W, Epic docs read] | section 2.3 | the kernel's | yes |

### 2.1 Energy conservation, measured [M] (`bloom_filters.py`, section E)

Bloom is a convolution `B = P * L` of the scene's radiance with a point spread function `P` that integrates to 1; adding it to the picture adds light. The **conserving form is a mix**, `out = (1 − k) L + k (P * L)`, whose sum equals the scene's sum for any `k`.
(The Jimenez/LearnOpenGL article makes the same mix, "a linear interpolation with a strong bias (~0.04) towards the HDR colour buffer" [W].) Measured on a 1024² image with an emitter at the centre, six levels:

| Chain | sum(bloom) / sum(input) |
|---|---|
| 13-tap, weights 1/6 | 1.000000000 |
| 2x2 box, weights 1/6 | 1.000000000 |
| dual Kawase, weights 1/6 | 1.000000000 |
| Kawase blur, 5 passes | 1.000000000 |
| **control: 13-tap, every level added with weight 1** (the article's chain) | **6.000000000** |
| **13-tap with the Karis first level**, a unit pixel | 0.980 |
| **13-tap with the Karis first level**, one pixel of 40 | **0.634** |
| 13-tap, emitter 3 px from the border, clamp-to-edge | **1.061** |

Three things follow. (1) The chain must be normalised: with the article's additive chain and its default k = 0.04, a scene's energy grows by `0.04 (6 − 1)` = 20 %. (2) The Karis weighting `1/(1 + luma)` (shown on the iryoku page in Jimenez's replies, "you need to renormalise afterwards, it's a weighted average"; the name
is Brian Karis's [S]) is a firefly *suppressor*: it discards the energy of bright pixels, 37 % of a flux-40 pixel. For a renderer whose stated promise is that light is conserved it is the wrong tool. (3) Clamp-to-edge **adds** energy at the pane's border (6 % for an emitter 3 px from it); light outside the pane cannot enter it. The chain samples with a
zero outside the image (a bounds select in the shader, since WebGPU's core samplers have no border colour), and the pass criterion is `sum ≤ input` there, with the clamp as the control.

### 2.2 Threshold or none

With a hard threshold of 1 on the radiance before the filter, the bloom layer's total energy varies with the sub-pixel position of an emitter that carries constant flux: **5.3 % peak to peak at a 1 px emitter and 15.0 % at 2.5 px (exact coverage), 8.0 % and 15.3 % with 4x MSAA**, against 0.001 % without a threshold [M]. The mechanism
is plain: `max(L − 1, 0)` is not linear, so it depends on how the emitter's flux is split between pixels. Unity's HDRP page makes the same statement about the rule [W]. **No threshold by default.** It makes the whole image slightly soft; at k = 0.03 that is bounded (section 3.3). If an artist-controlled "only highlights bloom" look is wanted later, the
energy-conserving form is `out = L − E + P * E` with `E = max(L − T, 0)` (the excess is moved, not copied), at the measured 4 to 5 % halo flicker for a 1 px emitter; that is in `plan/IDEAS.md`.

### 2.3 FFT convolution bloom, and what it would cost here

A 1080p convolution without wrap-around needs the image padded to the sum of image and kernel sizes: **4096 x 2048** complex samples a channel for a kernel the size of the picture [D]. One 2D FFT is `5 N log2 N` flops, about 0.97 GFLOP for `N` = 8.4 M, and three channels need a forward and an inverse transform (the kernel's is cached): six transforms, about
5.8 GFLOP. On a 5 TFLOP card that is 1.2 ms of arithmetic, but a global-memory FFT of this size is bandwidth bound: with 8 radix-8 style passes at 134 MB each (read and write of 67 MB), six transforms move about 6.4 GB, **about 19 ms at 336 GB/s** [D; G for the pass count]. The buffers are 3 x 67 MB + the cached kernel, about **260 MiB** a pane [D]. WebGPU has no FFT; it would be our
own compute shaders. Against 0.3 to 0.6 ms for the pyramid this is 30 to 60 times the cost for one gain: an arbitrary, non-radial kernel (streaks, an aperture star). **Later, reference tier (screenshots) only**, and the pyramid with fitted weights covers radial glow, which is what a lamp needs.

### 2.4 Point spread function as data [M] (`bloom_filters.py`, section P)

A pyramid is a sum of fixed blurs of growing width; choosing the weights `a_k` chooses the radial profile. Fitting non-negative weights to a target radial energy profile `E(< r)`:

| Target | R50 target / realised | R90 target / realised | weights, levels 1 to 6 | energy after normalising |
|---|---|---|---|---|
| Gaussian, σ = 6 px | 7.07 / 6.73 px (4.7 %) | 12.89 / 14.44 px (12.0 %) | 0, 0.72, 0.28, 0, 0, 0 | 1.000000000 |
| power law `1/√(1 + (r/3)²)` form, cut at 64 px | 4.90 / 4.79 px (2.2 %) | 20.90 / 20.97 px (0.4 %) | 0.38, 0.32, 0.17, 0.10, 0.02, 0.07 | 1.000000000 |
| **control: uniform weights** | R90 43.6 px | R90 43.6 px (3.4x, 2.1x over) | 1/6 each | |

The pre-registered criterion (within 15 %) is met. These are the pyramid's **phase-0** responses; it is shift variant (section 3.4), so the realised radius moves a little with the emitter's position. The power law is a stand-in for Spencer's measured function (which I did not read): a heavy-tailed, optically plausible choice, the shape of which the owner may want to set by eye.

---

## 3. Stability, and what is measured

### 3.1 The sources of shimmer

1. **The rasteriser**, for emitters smaller than a pixel: coverage is quantised (one sample: all or nothing; 4x MSAA: multiples of a quarter) while the radiance is large, so the picture's flux jumps. A flux-40 emitter 0.2 px wide has a radiance of 1000:
   one MSAA sample in the right place gives 250 where the truth is 40.
2. **A nonlinear pre-filter** (threshold, Karis weighting, clamp): section 2.
3. **Decimation**: a pyramid samples the picture at stride 2^k, so a moving feature lands on different phases (swim).
4. **Temporal** processes (TAA, auto-exposure adaptation): not in this design (section 5).

### 3.2 Flicker, measured [M] (`bloom_filters.py`, section F)

Setup (criteria first, in the script's head): an emitter of constant flux 40 and side 0.2, 1 or 2.5 px is panned 2 px along a diagonal in 1/64 px steps and rasterised three ways; the bloom (six levels, weights 1/6) is read at fixed pixels 3, 6, 12 and 24 px away. Flicker is the largest deviation from a degree-5 polynomial trend (a halo that moves with the emitter is
motion, not flicker; **my first run counted it and is superseded**), divided by the mean. Selected rows, flicker at 3 / 6 / 12 / 24 px:

| Filter | side | rasteriser | 3 px | 6 px | 12 px | 24 px | total bloom energy p-p |
|---|---|---|---|---|---|---|---|
| 13-tap | 0.2 | exact coverage | 13 % | 15 % | 6 % | 3 % | 0.001 % |
| 13-tap | 0.2 | **4x MSAA** | **356 %** | 391 % | 335 % | 341 % | **457 %** |
| 13-tap | 0.2 | one sample | 528 % | 528 % | 528 % | 528 % | 1067 % |
| 13-tap | 1.0 | exact | 0.2 % | 1.7 % | 0.3 % | 0.1 % | 0.001 % |
| 13-tap | 1.0 | 4x MSAA | 5.6 % | 7.2 % | 2.6 % | 1.2 % | 0.001 % |
| 13-tap | 2.5 | 4x MSAA | 8.3 % | 10.0 % | 6.4 % | 5.5 % | 8.0 % |
| dual Kawase | 1.0 | 4x MSAA | 12.8 % | 3.0 % | 2.2 % | 1.1 % | 0.000 % |
| 2x2 box | 0.2 | exact | 31 % | 0.0 % | 0.0 % | 0.0 % | 0.000 % |
| 13-tap + Karis | 1.0 | exact | 5.9 % | 6.5 % | 4.8 % | 4.3 % | **14.3 %** |
| Gaussian σ = 6 (FFT) | 1.0 | 4x MSAA | 1.3 % | 2.1 % | 4.7 % | 12.0 % | 0.000 % |

(The Gaussian's large figures at 24 px are an artefact of the detrending: at four σ the value falls off exponentially and a polynomial trend cannot follow it. They are not flicker. Full table in `bloom_filters.out.txt`.)

Read: **at a footprint of exactly 1 px the 13-tap chain's flicker is at most 7 % even with MSAA, but that size is a special case of the rotated sample grid; at 1.3 px it is 28 to 31 % and at 3.3 px 11 to 12 % (below); at 0.2 px it is 330 to 390 %, and the same under every filter, because the picture that enters the filter already flickers.** (The 1.0 and 2.5 px rows of this table were the sides first chosen; `raster_energy.py` is the sweep that shows they flatter MSAA.) The Karis weighting makes the exact case worse in energy (14 %). So the cure is in how emitters are drawn, not in the filter, which is the "no flicker" rule of S21 in a concrete form:

**What the sweep shows** [M] (`raster_energy.py`): the total flux 4x MSAA delivers for a constant-flux emitter, peak to peak over a 2 px pan: 0 % exactly for whole-pixel sides (1, 4, 8), **44.8 % at 1.3 px, 8.0 % at 2.5, 16.1 % at 3.3, 9.2 % at 5.7, 0.9 % at 7.5**; over non-integer sides from 4 to 16 px the worst is 13.1 % (4 and above), 8.4 % (6 and above), 6.5 % (8 and above). The bloom's flicker follows: the 13-tap chain flickers 28 to 31 % at 1.3 px and 11 to 12 % at 3.3 px. The earlier rows at 1.0 and 2.5 px flattered the rasteriser.

**The emitter splat rule.** An emitter whose projected size is under 6 px feeds the bloom a **bilinear splat of its exact flux at its screen centre** instead of its rasterised pixels: the delivered flux is constant to 0.001 % and the 13-tap flicker is 0.23, 1.65, 0.25 and 0.06 % at 3, 6, 12 and 24 px for every size from 0.05 to 3.3 px [M]. Larger emitters use their raster (at most 8.4 % flux variation, 6 px and up). The cell itself is still drawn as it is today, so the *picture's* core aliases as any MSAA edge does; only the bloom's source is smoothed. How the bloom source excludes the cell's own raster is **open**: (a) the glow term of the fragment goes to a second 1x `rgba16float` attachment that the bloom resolve reads (+16 MiB at 1080p [D]), the cells under 6 px writing nothing to it, their splats added by a compute pass over the visible emitter list from the emitter tree; or (b) the glow of sub-6 px cells is made zero in the main target and re-added at the final pass from the same list. S21-20 chooses by measurement. The far march's coarse cells carry the area-weighted mean radiance (`emissive-light.md` §4), so their flux is the same through every level; **whether the LOD selection keeps glowing cells at or above a pixel is unverified** and S21-20 checks it on real scenes. Criterion: panned flux-40 emitters of every non-integer side from 0.05 to 16 px give a delivered bloom flux that varies by at most 1 % for sides under 6 px and 10 % for sides of 6 px and above (measured 0.001 % and 8.4 %), and a bloom flicker of at most 12 % of the mean at 3, 6, 12 and 24 px for sides under 6 px (measured at most 1.7 % with the splat; the sides of 6 px and above are measured for flux only, their flicker not measured); controls: the one-pixel footprint alone gives 44.8 % at 1.3 px, and no rule gives 457 % at 0.2 px.

### 3.3 What a small k does to a voxel edge [M] (`edge_softening.py`)

A step from linear 0.05 to 0.8 (a dark face beside a lit one), the fitted power-law weights, shifted by the mix:

| k | largest code change beyond 2 px of the edge | 10 to 90 % edge width |
|---|---|---|
| 0.02 | 2 | 0.80 → 0.82 px |
| 0.03 | 3 | 0.80 → 0.83 px |
| 0.04 | 4 | 0.80 → 0.85 px |
| control 0.25 | 23 | 0.80 → 4.62 px |

*The pre-registered bound (3 codes) is missed at the article's 0.04 and met at 0.03*; the cause is a veil (the heavy tail lifts the dark side), not blur: the edge stays crisp (+0.05 px). **Default k = 0.03.** For a lamp of radiance 1000 the veil is still obvious at 3 %: the product of radiance and k is what the eye sees, which is why the mix is the right form.

### 3.4 Swim (shift variance) [M] (`bloom_filters.py`, section S)

The bloom of a unit impulse moved by whole pixels should be the same picture shifted. Worst-case difference over shifts 0 to 63, L1, relative to the bloom's own L1:

| Chain | swim |
|---|---|
| 2x2 box + tent | 47.5 % |
| 13-tap + tent | **5.57 %** |
| 13-tap, Karis first level | 5.58 % |
| dual Kawase | 6.83 % |
| binomial-5 prefilter (full resolution) + 13-tap | **4.42 %** |
| binomial-5 prefilter + dual Kawase | **3.72 %** |
| 13-tap with a wider tent (radius 1.5, 2.0) | 6.23 %, 5.56 % |
| Kawase blur, 5 full-resolution passes | 0.000 % |
| control: Gaussian by FFT | 0.000 % |

*The pre-registered 5 % is missed by the plain 13-tap (5.57 %) and by the dual Kawase, and met by the prefiltered chains.* A single pixel is the worst case (the metric is the sum of the absolute difference over a unit impulse); real emitters are wider, and with the footprint rule of 3.2 they are at least a pixel. The decision: the standard tier is the plain 13-tap; the **high** tier adds the binomial prefilter (one separable
five-tap pass at full resolution, about 0.1 ms [G]); the criterion in the task is the measured value with a stated margin, written before the engine run. The 13-tap's swim is Jimenez's "temporal stability" claim in a number: 8.5 times better than the box (47.5 / 5.57).

---

## 4. Per-pane and per-look settings

### 4.1 A `PostSpec` in `LookSpec`, as data

```
LookSpec (beauty only)            beauty default      data look (always)
  post:                             
    exposure_ev   : f32  (-8..8)      0.0                 absent (refused if present)
    bloom:
      strength    : f32  (0..0.25)    0.03 when on        absent
      psf         : power_law { r0_frac } | gaussian { sigma_frac } | levels [a1..a6]
                                       power_law, r0 = 3/1080 of the pane height
      levels      : 4..7              6
    haze          : (later, S21-23)   off                 absent
    quality       : off | low | standard | high            off
```

Radii are **fractions of the pane's height**, so the same look is the same picture at 720p and at 1440p (the weights are fitted to the pane's pixel size when the pane is built, with the fit of section 2.4 run once on the CPU and cached by `(psf, height)`). Rules, in the order the existing looks follow (`voxel-lighting.md` §8):

- **The data look has no `post`**: the field is *refused* with a named error on a data look (control: a build without the check accepts it) and the data pane is never given the route. The legend of `cav-plot` is not affected.
- `deny_unknown_fields`, JSON schema with `x-unit` (fractions of pane height; EV in stops), as `MaterialSpec`.
- **The badge.** The existing badge mechanism (one for each cap reached; "lit: colours shifted") lists the effects that are on: `post: bloom 0.03, exposure +0.0 EV, quality standard`, or `post: capped (frame time)`, or `post: unavailable (no rgba16float 4x)`. It appears whenever the route is on, because bloom shifts colours (3.3).
- Exposure is per pane, because panes can show different looks.

### 4.2 The quality ladder and its budget [G]

| Tier | Passes | Estimated cost, 1080p, 1660 SUPER | Estimated on the web | Extra memory vs today (1080p) |
|---|---|---|---|---|
| off | today's route | 0 | 0 | 0 |
| low | HDR route, dual Kawase, 4 levels | 0.3 ms (HDR resolve + 8 passes + final) | 0.5 ms | +53 MiB |
| standard | HDR route, 13-tap, 6 levels | 0.5 ms | 0.8 ms | +53 MiB |
| high | + binomial prefilter, 7 levels | 0.6 ms | 1.0 ms | +53 MiB |
| reference (screenshots) | + FFT kernel (later) | ~20 ms | n/a | + ~260 MiB |

Derivation of the pyramid's cost [D]: levels hold 1/4 + 1/16 + … ≈ 1/3 of the 2.07 M pixels, so 0.69 M destination pixels; 13 taps down and 9 up is 15 M bilinear fetches, about 0.11 ms at a texel rate of roughly 135 G/s (the 1660 SUPER's rate from memory [G]); the 12 small passes plus the resolve and the final pass cost launch gaps, so 0.3 to 0.6 ms is the estimate. **All of
it is [G]; S21-22 measures it with `gpu_time.rs`** and sets the caps from the measurement. Memory [D, `hdr_formats.py`]: the HDR route replaces the 4 B x 4 colour with an 8 B x 4 target, adds a 1x `rgba16float` resolve (8 B), keeps the sRGB8 pane (4 B) and the chain (2.7 B): 46.7 B a pixel, 92 MiB at 1080p
against 39.6; at 4K 369 MiB against 158. **Four 1080p panes cost 370 MiB of colour targets in the HDR route (195 MiB more than the display route when the chain is shared; the depth, `Depth32Float(Stencil8)` at 4 samples and the `R32Float` resolve, is the same in both routes and is not in these figures)**; fine on 6 GB, not on a phone (a 1170 x 2532 pane is 132 MiB), so the web and phone default is `off` and the pane's size picks the tier down with a badge. A multi-pane window **shares one chain** between panes of equal size (the passes run one after another; the chain is scratch), so the chain's memory does not multiply.
`rg11b10ufloat` would save about 40 MiB a 1080p pane (the 4x colour halves, the resolve halves) and is rejected (1.1).

---

## 5. Related effects: now, later or never

| Effect | Verdict | Why |
|---|---|---|
| **Bloom** (this note) | **now** | The owner asked; it is the one post effect that makes emitters read as emitters; cheap; energy conserving by construction; measurable. |
| **Fixed exposure** | **now** | One multiplier, EV 0 is the identity; makes the glow range usable without touching the reference white. |
| **Volumetric glow / haze around lamps** | **later (S21-23), after S21-11 and S21-14** | The light volume of S21-10 already holds shadowed irradiance, so a haze pass is a ray march that integrates `σ_s E(x)/4π` through it, and a pillar's shadow becomes a visible shaft for free (god rays = haze + shadows; there is no separate effect). Measured: the marched integral through a trilinear volume is within **4.5 %** of the closed form for a closest approach of 2 cells or more at the finest cell size (0.5, 1, 2 m; 40 random lamp offsets and rays each) [M] (`glow_volume.py`, criterion 10 %), but wrong by 23 to 81 % under one cell, because a volume cannot show a core smaller than its cell; so a lamp's own core is added **analytically** (the closed form is one `atan`) and the volume supplies everything beyond two cells. Cost [G]: half resolution, 24 steps, 6 fetches a step (an ambient cube) = 75 M fetches = 0.6 ms at the card's texel rate, about 2 ms with the real overheads. A froxel grid is *not* needed: the volume exists and is deterministic (S21-10: a cell is a function of the world only), a froxel grid would add a second, camera-bound, temporally filtered structure. |
| **Glare streaks, star kernels** | **later, reference tier** | Needs an arbitrary kernel, so the FFT (section 2.3), about 20 ms [G]. Radial glare is the pyramid's job. |
| **Lens flare and ghosts** | **never (interactive)** | They model a camera, not the instrument; need the lamp's screen position and visibility (an occlusion query or the depth pass) and flicker as a lamp crosses an edge; a measurement tool should not draw artefacts that look like data. |
| **Vignette** | **later, beauty look only, default 0** | Four lines in the final pass; but it darkens corners, and a reader judging brightness across a pane is misled; so it is a look setting, off, and counts in the badge. |
| **Chromatic aberration** | **never** | A colour error by construction, exactly at the bright edges the data look keeps exact; the beauty look can live without it. |
| **Film grain** | **never** | Noise. A fixed hash of the pixel is not temporally noisy but adds nothing a model of a scene needs, and costs bits in screenshots. |
| **Depth of field** | **later, screenshots only** | Needs a circle-of-confusion buffer and a gather; the interactive picture's focus should be the instrument's; a reference-tier option for stills. |
| **Motion blur** | **never** | Needs per-pixel velocity and (to be good) history; it hides the very motion the user is inspecting; the replays are deterministic and a blurred frame cannot be compared. |
| **TAA** | **never in the interactive look** | A history buffer and a sub-pixel jitter make a frame depend on the camera's path, against the project's rule that the same state draws the same bytes. 4x MSAA is already there, and what TAA would add that matters here, sub-pixel emitters and thin features, is solved by the footprint rule (3.2) and the hair rule. If a still needs more, a **jitter accumulation** of N frames at a fixed Halton sequence with no history is deterministic: in `plan/IDEAS.md`. |
| **Karis-weighted prefilter** | never (default) | Loses energy (0.63 on a flux-40 pixel), section 2.1. |
| **Threshold** | never (default) | Energy depends on position, section 2.2. |

---

## 6. Recommended design

```
world pass (beauty, post on)  -> rgba16float 4x  (+ depth, stencil: unchanged)
bloom resolve                 -> rgba16float 1x   (plain average of the 4 samples)
down  x L   (13-tap, writes a_k M_k, zero outside)   -> level k  (rgba16float, half, quarter, ...)
up    x L   (3x3 tent, additive blend One/One)       -> level k-1
final pass: per sample s of the 4:  c = (hdr_s (1-k) + k B) * 2^EV ; t = tone(c) ; out = encode(mean_s t)   -> pane Rgba8UnormSrgb
data look: nothing of this; the pane draws as today
```

- **One tone function** in an include (S21-02 should write it so), used by the fragment shader of the display route and by the final pass.
- Bloom is **linear**, **unthresholded**, **normalised** (weights sum to 1), **zero outside**, with **radius as data**.
- The emitter splat rule (3.2) keeps small emitters stable; the pyramid's 5.6 % swim is accepted at standard tier (3.4).
- **Not adopted:** thresholds, Karis weighting, a separate "bloom" HDR copy of the scene, TAA, a froxel grid, `rg11b10ufloat`.
- The **cost is paid only by panes that ask**: a pane in the display route has none of it.

## 7. Task split (new ids, S21 numbering continues; added to `plan/tasks.yaml`)

| Id | Task | After |
|---|---|---|
| TASK-S21-17 | The HDR route and the final pass (tone function shared; per-sample tone then linear resolve; route skipped when nothing is on) | S21-02, S21-06 |
| TASK-S21-18 | Exposure as data (`exposure_ev`, EV 0 the identity) | S21-17 |
| TASK-S21-19 | The bloom pyramid: 13-tap down, tent up, normalised weights, zero outside, the PSF fit | S21-17 |
| TASK-S21-20 | The emitter splat rule (a bilinear flux splat as the bloom source of emitters under 6 px) with the near mesh and far march; flux and flicker bounds | S21-07, S21-17 |
| TASK-S21-21 | `PostSpec` in `LookSpec`, schema, the badge, the data look refuses | S21-06, S21-19 |
| TASK-S21-22 | The quality ladder, per-frame cap, per-pane memory cap, a shared chain across panes | S21-19, S21-21 |
| TASK-S21-23 | Haze from the light volume (analytic core + marched volume), later | S21-11, S21-14, S21-21 |
| TASK-S21-24 | Automatic exposure by histogram (target a pure function of the frame; instant for tests), later | S21-18 |

Pass criteria and controls are in `plan/tasks.yaml` (written there in the long style of S21-07 to 16). The numbers in them come from section 1 to 3 and are the **targets to hold**, not figures to be moved to pass.

## 8. What I could not verify, and what the owner may want to decide

- **Licences, to confirm before S21-17 and S21-19 reuse anything:** the Khronos PBR Neutral curve (Apache-2.0 as far as I know; its repository's licence file was not opened), the LearnOpenGL article's kernel weights (the article's licence was not checked), and the Jimenez and Bjørge kernels (published techniques; no code is copied). No library or dataset is recommended.

- **Not read:** Jimenez's own slides (a 408 MB PowerPoint the fetcher cannot load; the article and his replies on the iryoku page were read), Kawase's GDC 2003 slides (404), Karis's 2014 TAA slides (a file over the fetch cap; only the abstract), Spencer et al.'s equations (abstract and Cornell page only), webgpu.report's page itself (search result). Every kernel in `bloom_filters.py` is the one printed in the LearnOpenGL article or the
  commonly reproduced Kawase and dual-Kawase kernels [S]; a builder compares the 13-tap weights with Jimenez's slides before S21-19 closes.
- **No GPU**: every millisecond and MiB-of-chain figure is [G]; the byte counts are [D].
- **Pre-registered criteria missed**, reported as such (PR 429's review added a fourth to the list in 3.2: the one-pixel footprint does not bound the flux under MSAA): `rgba16float` changes one code in 1.98 % of colours (1 % was written), and the plain 13-tap swims 5.57 % (5 % was written); and the edge veil at the article's k = 0.04 is 4 codes (3 written), which fixed the default at 0.03.
- **Calls worth a second look (the owner's):** (a) the default k = 0.03 and the power-law radius r0 = 3/1080 of the pane height, which is an aesthetic choice made from numbers on a step edge; (b) bloom in the beauty look only, never in the data look, even as an option; (c) no threshold, which makes every pixel glow a little; (d) zero outside the pane,
  so a lamp just off screen casts no bloom into the picture; (e) the phone default `off`; (f) the splat rule gives a distant lamp a soft 2 px bloom source whatever its size, which is a visible choice.
- **A question for the owner, not blocking:** should the Spencer-style measured kernel (needs the paper's constants) replace the power law as the default PSF when the FFT tier exists?

## Sources

- In this repository: `plan/REBUILD.md` §9 S21; `plan/tasks.yaml` S21-01 to 16; `docs/research/voxel-lighting.md` (tone mapping, looks as data, §8); `docs/research/emissive-light.md` (§0, §4, §9; glow units); `docs/research/lod-transitions.md` (hair rule, LOD error); `crates/cav-render/src/renderer.rs`, `depth_resolve.wgsl`, `tracked.rs`; `Cargo.lock` (wgpu 30.0.2).
- Jimenez, "Next Generation Post Processing in Call of Duty: Advanced Warfare", SIGGRAPH 2014 (Advances in Real-Time Rendering): <https://www.iryoku.com/next-generation-post-processing-in-call-of-duty-advanced-warfare/> (page and comments read; slides <https://www.iryoku.com/downloads/Next-Generation-Post-Processing-in-Call-of-Duty-Advanced-Warfare-v18.pptx> not read) and the course page <https://advances.realtimerendering.com/s2014/>.
- LearnOpenGL, "Phys. Based Bloom" (Guest Articles 2022): <https://learnopengl.com/Guest-Articles/2022/Phys.-Based-Bloom>: the 13-tap weights, the tent, five mips, `R11F_G11F_B10F`, "~0.04" mix, no threshold.
- Bjørge, "Bandwidth-Efficient Rendering", SIGGRAPH 2015 (ARM): <https://community.arm.com/cfs-file/__key/communityserver-blogs-components-weblogfiles/00-00-00-20-66/siggraph2015_2D00_mmg_2D00_marius_2D00_notes.pdf> (the notes read in full for the bloom section: Kawase and dual filtering, the stability and bandwidth comparisons).
- Spencer, Shirley, Zimmerman and Greenberg, "Physically-Based Glare Effects for Digital Images", SIGGRAPH 1995: <https://www.graphics.cornell.edu/pubs/1995/SSZG95.html>, doi 10.1145/218380.218466 (abstract only).
- Epic, Bloom in Unreal Engine: <https://dev.epicgames.com/documentation/en-us/unreal-engine/bloom-in-unreal-engine>. Unity URP Bloom: <https://docs.unity.com/en-us/engine/6000.0/manual/post-processing-and-full-screen-effects/urp/effect-list/bloom>; HDRP Bloom: <https://docs.unity3d.com/Packages/com.unity.render-pipelines.high-definition@17.0/manual/Post-Processing-Bloom.html>.
- W3C / gpuweb, WebGPU, texture format capabilities and the features `rg11b10ufloat-renderable`, `float32-blendable`, `texture-formats-tier1` (read from `spec/index.bs` on main, 8 Dec 2026): <https://www.w3.org/TR/webgpu/>; webgpu.report feature availability <https://webgpu.report/features> (search result); wgpu `Features` <https://docs.rs/wgpu/latest/wgpu/struct.Features.html> (31.0.1).
- Khronos, PBR Neutral tone mapper: <https://github.com/KhronosGroup/ToneMapping/tree/main/PBR_Neutral> (README and `pbrNeutral.glsl` read).
- Tardif, "Adaptive Exposure from Luminance Histograms": <https://www.alextardif.com/HistogramLuminance.html> (read).
- Karis, "High Quality Temporal Supersampling", SIGGRAPH 2014: <https://advances.realtimerendering.com/s2014/> (abstract only). Kawase, "Frame Buffer Postprocessing Effects in DOUBLE-S.T.E.A.L (Wreckless)", GDC 2003 [S: not fetched].
- Scripts and logs: [`bloom-and-post/bloom_filters.py`](bloom-and-post/bloom_filters.py) (`.out.txt`), [`hdr_formats.py`](bloom-and-post/hdr_formats.py), [`glow_volume.py`](bloom-and-post/glow_volume.py), [`edge_softening.py`](bloom-and-post/edge_softening.py).
