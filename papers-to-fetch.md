# Papers still to fetch

Rewritten 1 Dec 2026 after the owner's fifth batch (`holstein1999.pdf` and `papers 5.zip`). It
lists only what is still missing, by the note that wants it. What is held was checked against the
owner's local paper library and its index. Every DOI below was checked on 1 Dec 2026 against
`https://api.crossref.org/works/<doi>`; the title, first author, volume and pages Crossref returns
match the entry. PDFs stay outside the repository, which is public.

**What the fifth batch resolved, so it is removed** (held now, by the note that asked):
- `s6-density-and-skinning.md`: Holstein, Schürholz, Starr & Chakraborty 1999 (*Geophysics* 64(5),
  1438–1446). It was read; its test polyhedron is in that note's §1.4 and checked against Holstein
  2003's tables. Also both simplex-noise sources: Gustavson 2005, "Simplex noise demystified", and
  Perlin's "Noise hardware" course-notes chapter.
- `rigid-bodies.md`: Fassò 2003 (*J. Comput. Phys.* 189, 527–538). Held, not yet read.
- `paper-benchmarks.md`: Duff 1989, the printed chapter. Venue and pages checked: André & Hersch
  (eds), *Raster Imaging and Digital Typography*, CUP, 1989, pp. 154–168.
- `paper-flight-phase.md`: Cheinet et al. 2008, the published version (IEEE TIM 57(6), 1141–1148).
  Held; the preprint had already been read.
- `surface-representation.md`: Scardovelli & Zaleski 2000, Dyadechko & Shashkov 2008, Pilliod &
  Puckett 2004, Wald 2007, MacDonald & Booth 1990. Held, not yet read.
- `worlds.md`: Perlin 1985, Cook & DeRose 2005, Musgrave, Kolb & Mace 1989, Mei, Decaudin & Hu 2007,
  Cordonnier et al. 2016, Smelik et al. 2014, Tobler 1979, Boneva, Kendall & Stefanov 1971, Ronchi,
  Iacono & Paolucci 1996, Chan & O'Neill 1975, O'Neill & Laubscher 1976, Forsberg 1984, and Ebert et
  al., *Texturing and Modeling* (3rd ed., 2003; Musgrave's chapters 14–20 are also extracted). Held,
  not yet read.

**Closed without the paper.** Strakhov, Lapina & Yefimov 1986a, b (*Izvestiya, Earth Sciences* 22,
471–482 and 566–575) and Strakhov & Lapina 1990 (cited by Werner 2017): **unobtainable, owner
searched; not needed.** Do not request them again. Their formulas are credited through the secondary
sources that print them:
- Holstein et al. 1999, eqs 46–49 and 57, p. 1442;
- Holstein 2003, eq. 22 and App. D;
- Werner 2017, §13.3 and App. C;
- Pyatakov & Isaev 2013, eq. 4;
- Bulychev, Lygin & Melikhov 2010, p. 59.

Strakhov & Lapina's 1982 *Doklady* paper, an earlier form, is held and was read. The chain is set out
in `docs/research/paper-benchmarks/literature-notes.md`. The 1990 item is probably the English
translation of *Geofizicheskiy Zhurnal* 8(6), 20–31, 1986 (inferred).

The batch also held works no list asked for. They are filed in the library: the Russian
forward-problem texts (Bulychev et al. 2010; Pyatakov & Isaev 2012, 2013; Karataev et al. 1970,
1973; Dolgal 2024; Balk & Jeske 2013; Lapina et al. 2016), the proceedings of the 32nd Uspensky
seminar (2005, 130 short papers, none with closed-form polyhedron formulas), and Kaufman 1992,
Trukhin et al. 2005 and the whole RIDT 1989 volume. It also held duplicates: Werner 1994, Li &
Chouteau 1998, Werner & Scheeres 1997 (an ADS scan) and Martins et al. 2010, again under the
misleading name `10.1190@1.2122413-2.pdf`.

## S6: density as a function (`s6-density-and-skinning.md`)
- [x] Closed, not needed (owner, 1 Dec 2026: cannot find it; do not request again): García-Abdeslem 2005, "The gravitational attraction of a right rectangular prism with
  density varying with depth following a cubic polynomial", *Geophysics* 70(6), J39–J42:
  https://doi.org/10.1190/1.2122413 (Crossref prefixes the title with "Short Note:"). Its prism and
  law are in Zhang & Jiang 2017 (Eq. 54) and its values in D'Urso & Trotta 2017 (Table 1). The file
  supplied under this DOI's name, twice now, is Martins et al. 2010.
- [x] Closed, not needed (owner, 1 Dec 2026: no DOI; do not request again): Isaev, V. I. & Pyatakov, Yu. V. 1990 (in Russian; full reference not seen, cited by
  Pyatakov & Isaev 2013). It holds the test body of their Table 2, a linear-density prism with 9-figure
  values out to 250 diameters. It is wanted only if a second linear-density oracle is needed (note
  §8).
- [x] Closed, not needed (owner, 1 Dec 2026: no DOI; do not request again): Starostenko, V. I. & Legostaeva, O. V. 1998, closed forms for the field of an
  arbitrarily truncated inhomogeneous vertical prism, *Fizika Zemli* 1998, no. 12, 31–44 (in Russian;
  cited by the Uspensky seminar's Starostenko, Legostaeva & Makarenko 2005 and by Pyatakov & Isaev
  2013). No DOI found. Another graded-prism closed form, for comparison only.

## Nothing else missing
- **The polyhedral-gravity paper** (`paper-benchmarks.md`): nothing. Götze & Lahmeyer 1988, Barnett
  1976 and Pohanka 1988 were never requested and are not needed for the numerator question.
- **The gradiometer's environment, world octree, fluids, elastic solids**: nothing, as before.
  Johnson 1974 and Garvin 1956 (cited by Richards 1979 and Komatitsch & Vilotte 1998) would matter
  only if a dynamic elastic solver is built.
