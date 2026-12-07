# Dataset fields

<!-- Generated from `cav_data::fields::REFERENCE` by `cargo test -p cav-data` with `CAV_BLESS=1`. Do not edit: a test fails when this page differs from the reference. -->

Every column a Cavendish dataset can hold, with its dtype, shape, unit and role. The same list makes the Python stub `python/cavendish/_fields.pyi` and MCP's `fields` tool.

A field is written `table.name` (`shots.phase`) or bare (`phase`) where one table holds the name. A shape is the shape in one window: `T` shots (padded to the longest tower; `mask` is false in the padding), `D` towers, `S` sources, `E` events, `P` fit parameters; a batch has `B` windows in front. Units are SI symbols: `1` is a dimensionless number and `text` is text. `dtype` is what a shard stores.

## Roles

| Role | Meaning | May be an input |
|---|---|---|
| `observable` | What a real instrument records: phases, readout times, the shot mask. May be a model input. | yes |
| `target` | Ground truth to predict. A model input only if the call says why (`allow_leak`). | no |
| `nuisance` | The channel split and noise realisations. A target for denoising, never an input. | no |
| `internal` | Numerics, error estimates, debug. Not an input. | no |

A field that is not an observable among a model's inputs is refused as `leaking_field`, unless the call gives `allow_leak` a reason, which the manifest keeps.

## `shots`

One row for each tower and shot: what the instrument read, and how that splits into channels.

| Name | dtype | Shape | Unit | Role | Description |
|---|---|---|---|---|---|
| `phase` | f64 | `[T, D]` | rad | observable | The gradiometer's phase of the shot, lower interferometer minus upper, radians: the sum of the four channels in the order targets, ambient, ULDM, noise. 0 in the padding. |
| `readout_time` | f64 | `[T, D]` | s | observable | When the tower's own clock reads the shot out, seconds from the start of the span named by `time_span`. Each tower has its own times, so staggered or unequal towers need no resampling. NaN in the padding. |
| `time_span` | i64 | `[T, D]` | 1 | observable | Which span of the exact clock the readout lies in: the readout is `time_span` × SPAN + `readout_time` seconds (`Time` of S29). 0 for a run shorter than one span. |
| `mask` | bool | `[T, D]` | 1 | observable | True where the tower took the shot, the instrument was recording and the shot was not excised: the shots a model may use. False in the padding. |
| `recorded` | bool | `[T, D]` | 1 | observable | True where the instrument was recording (S29's Record); false in a gap and in the padding. Observable: a real instrument knows when it was off. |
| `channel.targets` | f64 | `[T, D]` | rad | nuisance | The phase of the sources declared as targets (bodies by default), radians. What a denoiser is asked to return. |
| `channel.ambient` | f64 | `[T, D]` | rad | nuisance | The phase of the sources declared as ambient (populations by default), radians. |
| `channel.uldm` | f64 | `[T, D]` | rad | nuisance | The injected ULDM-like tone, radians: the same phase on the towers it names, 0 on the others. |
| `channel.noise` | f64 | `[T, D]` | rad | nuisance | The noise realisation added to the shot, radians, from each tower's own noise model. |
| `ledger` | f64 | `[T, D]` | rad | internal | The simulator's own error estimate for the shot, radians (the read's ledger). Whitened by the window's noise model it must stay below 0.1. |

## `tracks`

One row for each source and playback frame: where every body was.

| Name | dtype | Shape | Unit | Role | Description |
|---|---|---|---|---|---|
| `position@shot` | f64 | `[T, D, S, 3]` | m | target | Each source's position, metres in the world frame (x east, y north, z up), at each tower's own readout time. NaN for a source absent at that time. |
| `position@ref` | f64 | `[S, 3]` | m | target | Each source's position, metres in the world frame, at the window's reference time (its centre). |
| `velocity@ref` | f64 | `[S, 3]` | m/s | target | Each source's velocity, metres per second in the world frame, at the window's reference time. |

## `sources`

One row for each source: what it is.

| Name | dtype | Shape | Unit | Role | Description |
|---|---|---|---|---|---|
| `mass` | f64 | `[S]` | kg | target | The source's mass, kilograms. |
| `kind` | str | `[S]` | text | target | What the source is: the scene's name for its kind (a walker, a car, a lift, an oscillator). |
| `channel` | str | `[S]` | text | target | The channel the source declares: `target` or `ambient`. |
| `population` | str | `[S]` | text | target | The population the source belongs to, or empty for a lone body. |
| `member` | i64 | `[S]` | 1 | target | The source's index within its population, or -1 for a lone body. |
| `template` | str | `[S]` | text | internal | The template the source was made from (the scene's own name for it). |

## `events`

One row for each event: a spawn, a removal, a motion, an impulse, a mark or a gap.

| Name | dtype | Shape | Unit | Role | Description |
|---|---|---|---|---|---|
| `kind` | str | `[E]` | text | target | What happened: `spawn`, `remove`, `motion`, `impulse`, `mark` or `gap` (S29's firings, marks and Record gaps). |
| `start` | f64 | `[E]` | s | target | When it began, seconds within the span named by `start_span`: the same clock as `readout_time`. An event belongs to the one window whose interval holds its start. |
| `start_span` | i64 | `[E]` | 1 | target | Which span of the exact clock `start` lies in: the event began at `start_span` x SPAN + `start` seconds. |
| `end` | f64 | `[E]` | s | target | When it ended, seconds within the span named by `end_span`; equal to `start` for an instant. |
| `end_span` | i64 | `[E]` | 1 | target | Which span of the exact clock `end` lies in. |
| `source` | i64 | `[E]` | 1 | target | The index of the source the event is about, or -1 for none. |
| `label` | str | `[E]` | text | target | A mark's label (`label` and `label/end` make a pair), empty otherwise. |

## `meta`

One row for each window: the record of how it was made.

| Name | dtype | Shape | Unit | Role | Description |
|---|---|---|---|---|---|
| `scene_hash` | str | `[]` | text | internal | The SHA-256 of the scene after its varied values were set, in hexadecimal. |
| `preset` | str | `[]` | text | internal | The array preset the window was read with (`aion10`, `aice100`, ...). |
| `scene_seed` | u64 | `[]` | 1 | internal | The seed the scene's varied values and its own seeds were drawn from. |
| `noise_seed` | u64 | `[]` | 1 | internal | The seed noise is keyed by. |
| `window_start` | f64 | `[]` | s | internal | Where the window begins, seconds within the span named by `window_span`: the same clock as `readout_time`. |
| `window_span` | i64 | `[]` | 1 | internal | Which span of the exact clock `window_start` lies in. |
| `snr` | f64 | `[]` | 1 | internal | The window's signal-to-noise ratio under its noise model, where asked for. |
| `fisher` | f64 | `[P, P]` | 1/(theta_i theta_j) | internal | The Fisher matrix of the window's parameters, each entry in the inverse units of its two parameters. Only where asked for: it costs 2P + 1 reads a window. |
| `log_r` | f64 | `[]` | 1 | internal | Vallisneri's check, the absolute value of log r at 1 sigma,: how far the linear (Fisher) model is from the true read. Only where asked for. |
