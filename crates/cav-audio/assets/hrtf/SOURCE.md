# SADIE II `D2` (KEMAR Dummy Head, `48 000 Hz`, Compact 708-Direction Set)

`sadie2_d2_48k.cavhrtf` (`296 062` bytes) is Cavendish's built-in `48 000 Hz` compact head-related
impulse response (HRIR) dataset, converted deterministically from the **SADIE II Database** (`D2`,
KEMAR dummy-head subject, AudioLab, Department of Electronic Engineering, University of York) by
`scripts/hrtf_convert.py`.

## Upstream provenance & Zenodo record IDs

- Source archive: **SADIE II Database**, Zenodo concept record `10886408`:
  - Version `2-1` (Zenodo record `10886409`, <https://doi.org/10.5281/zenodo.10886409>), from which
    `D2_HRIR_SOFA.zip` -> `D2_HRIR_SOFA/D2_48K_24bit_256tap_FIR_SOFA.sofa` (`SimpleFreeFieldHRIR`,
    native `48 000 Hz`) and top-level `LICENSE.txt` were fetched (`docs/research/audio.md` §Sources
    also cites sibling Zenodo version record `12092466` under the same Zenodo concept `10886408`).
- SHA-256 (`D2_48K_24bit_256tap_FIR_SOFA.sofa`, `18 119 428` bytes):
  `BB4F3D4126E686F438C4DCD8C11541E62393C0D90DB1DA6F17D1DD13D01C8EF7`
- SHA-256 (`LICENSE.txt` as distributed on Zenodo `10886409` with CRLF line endings, `11 558` bytes):
  `49BBE9114E49214DF2CCC324CB3AC8D1D1AA1C3A0947F94C286765E86647B32E`
- SHA-256 (`crates/cav-audio/assets/hrtf/LICENSE.txt` committed in git with LF line endings, `11 357` bytes):
  `58D1E17FFE5109A7AE296CAAFCADFDBE6A7D176F0BC4AB01E12A689B0499D8BD`
- SHA-256 (`crates/cav-audio/assets/hrtf/sadie2_d2_48k.cavhrtf`, `296 062` bytes):
  `6C4DBD46F03D3080E84E26649C4DBD01E2A98ADBA85877AE141CFA808E12A3E1`
- Regeneration command:
  `python scripts/hrtf_convert.py D2_48K_24bit_256tap_FIR_SOFA.sofa --out crates/cav-audio/assets/hrtf/sadie2_d2_48k.cavhrtf --grid compact710 --taps 200 --symmetric --audit`
- Citation: C. Armstrong, L. Thresh, D. Murphy and G. Kearney, "A Perceptual Evaluation of
  Individual and Non-Individual HRTFs: A Case Study of the SADIE II Database", *Applied Sciences*
  8(11), 2029, 2018 (<https://doi.org/10.3390/app8112029>).

## Licence & Apache-2.0 §4(b) / §4(d) disclosures

- Licence: **Apache License, Version 2.0** (`Copyright 2018, University of York`), verified verbatim
  both in the Zenodo record's top-level `LICENSE.txt` (bundled verbatim in `LICENSE.txt` beside this
  file and printed whole by `cav licences`) and in the embedded SOFA global `License` attribute.
- **`NOTICE` file check (Apache-2.0 §4(d)):** Neither the top-level Zenodo record `10886409` file
  listing nor `D2_HRIR_SOFA.zip` contains a `NOTICE` file.
- **Statement of modifications made by Cavendish (Apache-2.0 §4(b)):** `sadie2_d2_48k.cavhrtf` is a
  modified derivative of `D2_48K_24bit_256tap_FIR_SOFA.sofa`:
  1. **Spatial subsetting (`8 802` -> `708` distinct full-sphere directions):** selected the nearest
     unclaimed measured directions (without replacement, zero duplicate directions) matching MIT
     KEMAR's 14-elevation `compact710` grid (`-40° … +90°`), converting AES69 SOFA counter-clockwise
     azimuth (`+90°` left) to Cavendish's clockwise-right listener azimuth (`+90°` right).
  2. **Symmetric right-hemisphere mirroring (`366` stored entries -> `708` expanded directions):**
     discarded the measured left-hemisphere HRIRs (`180° < az < 360°`) and replaced them at load
     time with the exact ear-swapped bilateral mirror (`FLAG_SYMMETRIC_MIRROR`) of the right
     hemisphere (`0° < az < 180°`).
  3. **Median-plane & polar mono averaging:** replaced both ears on the median plane (`az = 0°`,
     `az = 180°`) and at the overhead pole (`el = +90°`) with their arithmetic mean
     `0.5 * (left + right)` so on-axis sources have exact `0.0 µs` ITD and `0.0 dB` ILD.
  4. **FIR tap windowing (`256` -> `200` taps at `48 000 Hz`):** truncated the final `56` tail
     samples (`4.17 ms -> 5.33 ms`) with a `16`-sample raised half-Hann fade-out over taps
     `184 .. 200` (retaining `> 99.9 %` of the linear-phase FIR energy).
  5. **`i16` uniform quantisation:** quantised all `f64` taps to signed 16-bit integers (`±32 767`)
     with a single shared `f64` linear `tap_scale` header factor inside `.cavhrtf` (`CAVH` v1).

## Fallback & refused datasets

- Fallback supported and audited by `scripts/hrtf_convert.py` (not committed here): MIT Media Lab
  KEMAR (`https://sound.media.mit.edu/resources/KEMAR/compact.zip`, Copyright 1994 MIT Media Lab,
  "provided without any usage restrictions"; cite B. Gardner and K. Martin, *J. Acoust. Soc. Am.*
  97(6), 3907–3908, 1995; SHA-256 `0BCD69F8E8760CF8EACFF4A89594CECA7D44FB94F28ECF0BF19970003BBFB3E0`),
  resampled from `44.1 kHz` (`128` taps) to `48 kHz` (`140` taps).
- Explicitly flagged and refused by `scripts/hrtf_convert.py` and `cav_audio::hrtf::HrtfSet`:
  `CIPIC`, `HUTUBS`, and Steam Audio's default HRTF (`docs/research/audio.md` §8).
