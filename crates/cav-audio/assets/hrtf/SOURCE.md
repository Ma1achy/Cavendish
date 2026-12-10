# SADIE II `D2` (KEMAR Dummy Head, `48 000 Hz`, Compact 710-Direction Set)

`sadie2_d2_48k.cavhrtf` (`297 542` bytes) is Cavendish's built-in `48 000 Hz` compact head-related
impulse response (HRIR) dataset, converted deterministically from the **SADIE II Database** (`D2`,
KEMAR dummy-head subject, AudioLab, Department of Electronic Engineering, University of York) by
`scripts/hrtf_convert.py`.

- Source archive: **SADIE II Database**, Zenodo record `10886409`
  (<https://doi.org/10.5281/zenodo.10886409>), file `D2_HRIR_SOFA.zip` ->
  `D2_HRIR_SOFA/D2_48K_24bit_256tap_FIR_SOFA.sofa` (`SimpleFreeFieldHRIR`, native `48 000 Hz`).
- SHA-256 (`D2_48K_24bit_256tap_FIR_SOFA.sofa`):
  `BB4F3D4126E686F438C4DCD8C11541E62393C0D90DB1DA6F17D1DD13D01C8EF7`
- SHA-256 (`LICENSE.txt` on Zenodo `10886409`):
  `49BBE9114E49214DF2CCC324CB3AC8D1D1AA1C3A0947F94C286765E86647B32E`
- SHA-256 (`sadie2_d2_48k.cavhrtf`):
  `75AD85706CD56C0DAACD543F18608AF0B2614125396FD35D6B2469B51A76B2F1`
- Regeneration command:
  `python scripts/hrtf_convert.py D2_48K_24bit_256tap_FIR_SOFA.sofa --out crates/cav-audio/assets/hrtf/sadie2_d2_48k.cavhrtf --grid compact710 --taps 200 --symmetric`
- Citation: C. Armstrong, L. Thresh, D. Murphy and G. Kearney, "A Perceptual Evaluation of
  Individual and Non-Individual HRTFs: A Case Study of the SADIE II Database", *Applied Sciences*
  8(11), 2029, 2018 (<https://doi.org/10.3390/app8112029>).
- Licence: **Apache License, Version 2.0** (`Copyright 2018, University of York`), both in the
  Zenodo record's `LICENSE.txt` (bundled verbatim in `LICENSE.txt` beside this file and printed by
  `cav licences`) and in the embedded SOFA global `License` attribute. It covers the HRTF dataset.
- Fallback supported by `scripts/hrtf_convert.py` (not committed here): MIT Media Lab KEMAR
  (`https://sound.media.mit.edu/resources/KEMAR/compact.zip`, Copyright 1994 MIT Media Lab,
  "provided without any usage restrictions"; cite B. Gardner and K. Martin, *J. Acoust. Soc. Am.*
  97(6), 3907–3908, 1995; SHA-256 `0BCD69F8E8760CF8EACFF4A89594CECA7D44FB94F28ECF0BF19970003BBFB3E0`),
  resampled from `44.1 kHz` (`128` taps) to `48 kHz` (`140` taps).
- Explicitly flagged and refused by `scripts/hrtf_convert.py` and `cav_audio::hrtf::HrtfSet`:
  `CIPIC`, `HUTUBS`, and Steam Audio's default HRTF (`docs/research/audio.md` §8).
