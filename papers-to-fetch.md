# Papers still to fetch

Rewritten 28 Nov 2026 after the owner's fourth batch of the day (`papers4.zip`, 8 PDFs). It lists
only what is still missing, by the note that wants it. What is held was checked against the owner's
local paper library and its index. Every DOI below was checked on 28 Nov 2026 against
`https://api.crossref.org/works/<doi>`; the title, first author and pages Crossref returns match the
entry, except where an entry says otherwise. PDFs stay outside the repository, which is public.

**What the fourth batch resolved, so it is removed:**
- Holstein 2003 (*Geophysics* 68, 157–167), supplied as `holstein2002.pdf`;
- Neumeyer, Schmidt & Stoeber, IAG Symposia 130, 541–548, inside the whole *Dynamic Planet* volume;
- Storey & Cohen-Tannoudji 1994 (*J. Phys. II France* 4, 1999–2027);
- Celledoni & Säfström, as the 2005 NTNU preprint (Numerics No. 8/2005). Nothing in it bears on the
  open separatrix question, so the published version is not needed;
- Hida, Li & Bailey, as the 30 Oct 2000 preprint (`arith15.pdf`). It has no double-double addition,
  so the Thall question it was wanted for cannot be settled by any paper, and is dropped.

The batch also held Zhang & Jiang 2017 (*Geophys. J. Int.* 210, 1176), which no list asked for. It
prints the García-Abdeslem 2005 benchmark's prism and density law, so that paper is now optional. It
held Ren et al. 2018 again, a byte-identical copy of the one already held, and Cheinet et al.'s arXiv
preprint, which had been read before and is now in the library. Notes updated:
`s6-density-and-skinning.md`, `paper-benchmarks.md` and its `literature-notes.md`, `rigid-bodies.md`,
`paper-boxes-and-precision.md`, `paper-flight-phase.md`, `s15-instruments-anywhere.md` and
`gradiometer-environment.md`.

## S6: density as a function (`s6-density-and-skinning.md`)
- [ ] Holstein, Schürholz, Starr & Chakraborty 1999, "Comparison of gravimetric formulas for uniform
  polyhedra", *Geophysics* 64(5), 1438–1446: https://doi.org/10.1190/1.1444648. It defines the target
  polyhedron of Holstein 2003's Tables 2–3 (Holstein 2003 App. C gives only its volume, centroid and
  density constants). With it, those tables become a 10-digit oracle for a linear-density kernel.
  Also wanted by `paper-benchmarks.md` as a comparison of uniform formulas.
- [ ] Optional: García-Abdeslem 2005, "The gravitational attraction of a right rectangular prism with
  density varying with depth following a cubic polynomial", *Geophysics* 70(6), J39–J42:
  https://doi.org/10.1190/1.2122413 (Crossref prefixes the title with "Short Note:"). Its prism and
  law are in Zhang & Jiang 2017 (Eq. 54) and its values in D'Urso & Trotta 2017 (Table 1). D'Urso &
  Trotta report that its Fig. 3 used wrong limits.
- [ ] Optional: a primary source for simplex noise (Perlin's 2001 "Noise hardware" course notes, or
  Gustavson 2005, "Simplex noise demystified"). Neither has a DOI that I found.

## Rigid bodies (`rigid-bodies.md`)
- [ ] Optional: Fassò 2003, "Comparison of splitting algorithms for the rigid body", *J. Comput.
  Phys.* 189, 527–538: https://doi.org/10.1016/S0021-9991(03)00232-8. It compares which splitting of
  the kinetic energy is best (Hairer et al.'s pointer, and Ref. [5] of Celledoni & Säfström).

## The polyhedral-gravity paper (`paper-benchmarks.md`, `paper-benchmarks/literature-notes.md`)
- [ ] Strakhov, Lapina & Yefimov 1986a, "A solution to forward problems in gravity and magnetism with
  new analytical expressions for the field elements of standard approximating bodies I", *Izvestiya,
  Earth Sciences* 22, 471–482; and 1986b, "… II", 22, 566–575 (full citations from Holstein 2003's
  references). Also Strakhov & Lapina 1990, cited by Werner 2017 §13.3. Werner cites them for a gore
  half-angle form whose numerator is a height times an edge length. Holstein 2003 credits them with
  the line-class artanh edge function (eq. 22, App. D). They are the likeliest earlier place for a
  rounding remark. **No DOI found**: Crossref returns only Strakhov's 1999 papers in *Russian J. Earth
  Sci.*
- [ ] Duff 1989, the printed version of "Polygon scan conversion by exact convolution" (*Raster
  Imaging and Digital Typography*, CUP, pp. 154–168 according to a patent's citation; **no DOI**). The
  copy supplied is a 2024 retyping without venue or pages, so only the citation needs checking.

## The paper's moving bodies with the real phase (`paper-flight-phase.md`)
- [ ] Optional: Cheinet et al. 2008, "Measurement of the sensitivity function in a time-domain atomic
  interferometer", *IEEE Trans. Instrum. Meas.* 57(6), 1141–1148, the published version:
  https://doi.org/10.1109/TIM.2007.915148. The arXiv preprint physics/0510197 is held and was read.

## Surface representation (`surface-representation.md`)
The PLIC side rests on Weymouth & Yue 2010, which is held and cites these.
- [ ] Scardovelli & Zaleski 2000, "Analytical relations connecting linear interfaces and volume
  fractions in rectangular grids", *J. Comput. Phys.* 164, 228–237:
  https://doi.org/10.1006/jcph.2000.6567. It gives the closed-form volume against plane offset of a
  cube cut by a plane.
- [ ] Dyadechko & Shashkov 2008, "Reconstruction of multi-material interfaces from moment data",
  *J. Comput. Phys.* 227, 5361–5384: https://doi.org/10.1016/j.jcp.2007.12.029. This is moment of
  fluid: the plane fitted to the fill and the centroid.
- [ ] Pilliod & Puckett 2004, "Second-order accurate volume-of-fluid algorithms for tracking material
  interfaces", *J. Comput. Phys.* 199, 465–502: https://doi.org/10.1016/j.jcp.2003.12.023 (LVIRA and
  ELVIRA normals)
- [ ] Wald 2007, "On fast construction of SAH-based bounding volume hierarchies", IEEE Symp.
  Interactive Ray Tracing, 33–40: https://doi.org/10.1109/RT.2007.4342588 (binned SAH)
- [ ] MacDonald & Booth 1990, "Heuristics for ray tracing using space subdivision", *The Visual
  Computer* 6, 153–166: https://doi.org/10.1007/BF01911006 (the surface-area heuristic)

## Worlds (`worlds.md`)
All nine DOIs now resolve in Crossref to the titles given; one page range was corrected.
- [ ] Perlin 1985, "An Image Synthesizer", SIGGRAPH '85, *Computer Graphics* 19(3), 287–296: https://doi.org/10.1145/325165.325247
- [ ] Cook & DeRose 2005, "Wavelet Noise", *ACM TOG* 24(3), 803–811 (read only through Lagae et al. 2010): https://doi.org/10.1145/1073204.1073264
- [ ] Musgrave, Kolb & Mace 1989, "The synthesis and rendering of eroded fractal terrains", SIGGRAPH '89, *Computer Graphics* 23(3), 41–50: https://doi.org/10.1145/74334.74337
- [ ] Mei, Decaudin & Hu 2007, "Fast Hydraulic Erosion Simulation and Visualization on GPU", Pacific Graphics, 47–56 (HAL inria-00402079): https://doi.org/10.1109/PG.2007.15
- [ ] Cordonnier et al. 2016, "Large Scale Terrain Generation from Tectonic Uplift and Fluvial Erosion", *CGF* 35(2), 165–175 (HAL hal-01262376): https://doi.org/10.1111/cgf.12820
- [ ] Smelik, Tutenel, Bidarra & Benes 2014, "A Survey on Procedural Modelling for Virtual Worlds", *CGF* 33(6), 31–50 (open PDFs exist, over 10 MB): https://doi.org/10.1111/cgf.12276
- [ ] Tobler 1979, "Smooth Pycnophylactic Interpolation for Geographical Regions", *JASA* 74, 519–530: https://doi.org/10.1080/01621459.1979.10481647
- [ ] Boneva, Kendall & Stefanov 1971, "Spline Transformations: Three New Diagnostic Aids for the Statistical Data-Analyst", *JRSS B* 33(1), 1–37 (the earlier list said 1–71; Crossref gives 1–37): https://doi.org/10.1111/j.2517-6161.1971.tb00855.x
- [ ] Ronchi, Iacono & Paolucci 1996, "The Cubed Sphere", *J. Comput. Phys.* 124, 93–114: https://doi.org/10.1006/jcph.1996.0047
- [ ] Chan & O'Neill 1975, quadrilateralised spherical cube (NTIS ADA010232), and O'Neill & Laubscher 1976 (DTIC ADA026294): no DOI
- [ ] Forsberg 1984, Ohio State Univ. Dept. Geodetic Science report 355, terrain reductions (DTIC ADA150788, refused automated fetch): no DOI
- [ ] Ebert, Musgrave, Peachey, Perlin & Worley, *Texturing and Modeling: A Procedural Approach*, 3rd ed., 2003, ISBN 1-55860-848-6 (Musgrave's chapters 14–20; read only through Blender's port)

## Nothing missing
- **The gradiometer's environment** (`gradiometer-environment.md`): nothing. The rest of the ELGAR
  companion paper is held and only needs reading.
- **World octree and the f32 paper** (`s5-world-octree.md`, `paper-boxes-and-precision.md`): nothing.
  Not a paper: Dehnen 2014's figures were never seen (the PDF was read as text).
- **Fluids and elastic solids**: nothing. Johnson 1974 and Garvin 1956 (cited by Richards 1979 and
  Komatitsch & Vilotte 1998) would matter only if a dynamic elastic solver is built.
