# Vehicles done properly: mass, geometry and motion for traffic in Cavendish scenes

Research note, 2 Dec 2026, for the owner's ruling of 2 Dec 2026: vehicles in scenes are actual vehicles,
modelled 3-D bodies with separate wheels, the mass laid out where it really sits, wheels that turn and
realistic driving motion, not point masses or boxes on straight lines. It feeds TASK-S6-01 (populations) and
TASK-S6-03 (the outdoor library) in [`docs/slices/S6.md`](../slices/S6.md), and uses S6-06's profiles
([`docs/slices/S29.md`](../slices/S29.md) §2 "Shapes from profiles", code in
`crates/cav-core/src/voxel/profiled/`), S6-09 poses, S6-10 paths and S6-02 rigs. Scripts and numbers:
[`vehicles/`](vehicles/) (`model.py`, `classes.py`, `vehicle_sizes.py`, `vehicle_sizes.out.txt`; Python with
numpy and scipy only).

How facts are marked. **read** = I (or a research agent working for me) saw the number on the primary page
or table. **secondary** = a derivative page, a search summary or a fetch summary. **derived** = arithmetic on
rows that were read. **assumed** = no source was read; the number is a modelling choice and §8 lists every
one. The research agents could not write files, so their reports came back as text; I have not re-opened
every source myself, and where a number matters most (§1 tables) the source is named so the builder can
check it first.

## Summary

- **The vehicle is a sum of parts, not a body.** A real vehicle's published mass properties (axle split,
  centre height, pitch, roll and yaw inertia) are what a layout of 15 to 30 parts reproduces. A hatchback
  with its engine, gearbox, axles, four wheels, fuel, shell, seats and driver, fitted with three knobs to
  NHTSA's measured form, reproduces the front axle fraction and centre height exactly and the pitch and yaw
  inertia to within 4 % (§2.4). The rig of S6-02 (up to 128 bones, each a part's own tree) is the right
  container: mass is the parts' sum to the bit in every pose.
- **What changes the read** (§5, measured with `vehicle_sizes.py`, tower 12 m up, vehicle 1 to 100 m away):
  1. *Shape against a point mass at the centre* is the biggest: a hatchback's differs by 41 mrad at 5 m
     and 1.4 mrad at 20 m, above one shot's noise (250 µrad) out to 20 m and above 1 µrad out to 100 m;
     buses and lorries stay above one shot's noise out to 50 m, an articulated lorry out to 100 m.
  2. *The centre of mass* wrong by 5 cm moves a car's phase by 17 mrad at 5 m, a laden lorry's by 0.33 rad.
  3. *The inertia* of the layout (a 10 % stretch of the shell) moves a car's phase by 3 mrad at 10 m.
  4. *Roll* (1.5° on a car, 4° on a laden lorry) is 3.5 mrad at 5 m for the car and 0.63 rad for the lorry;
     braking pitch (1°) is 0.1 mrad at 5 m.
  5. *Loading*: one more adult in a car is 98 mrad at 5 m; the standard adult mass uncertainty alone
     (68 against 75 kg) is 9 mrad at 5 m.
  6. *The path*: a car braking to a stop instead of passing at constant speed changes a 10 m pass by 0.29 rad
     of a 0.375 rad peak.
- **What does not matter to the number** (≤ 1 µrad beyond 10 m, or exactly zero): **wheel spin** (an
  axisymmetric wheel's density is unchanged by the turn, so its read is identical; a 60 g balance weight
  gives 5.5 µrad at 5 m, a lorry's 400 g gives 52 µrad at 5 m; a voxelised wheel's lattice artefact is
  2.5e-10 rad at 3 m; the gravitomagnetic term is ~1e-16 rad), steering angles, fuel slosh in a car's tank
  (86 µrad at 5 m) and the driver's body sway (54 µrad at 5 m). These are **for the look** except for a
  part-filled tanker (27 mrad at 5 m per 10 cm of liquid shift) and bounce on a heavy vehicle.
- **Do not import meshes.** The only candidates that are clearly credit-only or better and shaped for it,
  Kenney's Car Kit (CC0) and CARLA's assets (CC-BY), are low-poly or branded, give no mass layout, and
  would be a second path beside profiles. Quaternius forbids redistributing its files, and DrivAer, the
  NCAC finite-element models and Project Chrono's data files have no licence I could verify. Build each class
  from published outer dimensions (facts) as extruded and revolved profiles (§3).
- **Motion**: the kinematic bicycle model on S6-10's lane paths, a speed profile with acceleration, braking
  and cornering limits, wheel spin as arc length over rolling radius (exact, no slip), Ackermann steering
  from path curvature, and body pitch and roll from the acceleration, are all **closed form** given the
  path. A spring-damper suspension, a tractor-trailer's hitch transient and slosh are **live** motion
  (TASK-S6-13). Tyre forces, skidding, joints and collisions wait for full rigid dynamics, and S7 as briefed
  does not include joints or wheel contact patches, so they wait for a slice after it (§6).
- **Eight tasks** (§7) with oracles and controls: the class table and mass-property checker, the profile part
  library, wheels and steering, road kinematics, body attitude, loading, the vehicle-effects ledger test and
  the far read of vehicle members.

## References read

| Source | What for | Check |
|---|---|---|
| Heydinger, Bixel, Garrott, Pyne, Howe, Guenther, *Measured Vehicle Inertial Parameters: NHTSA's Data Through November 1998*, SAE 1999-01-1336, [saemobilus](https://saemobilus.sae.org/content/1999-01-1336) | 496-vehicle listing: mass, wheelbase, track, CG height, Ixx, Iyy, Izz | **read** the listing (a third-party copy; cite SAE, do not redistribute) |
| Allen, Klyde, Rosenthal, Smith, *Estimation of Passenger Vehicle Inertial Properties and Their Effect on Stability and Handling*, SAE 2003-01-0966, [doi:10.4271/2003-01-0966](https://doi.org/10.4271/2003-01-0966) | regressions of Ix, Iy, Iz on size and mass; units of I inferred | **read** (units not stated in the text read: inferred slug·ft²; a check on the 1998 Civic is 11 to 16 % high) |
| Garrott et al., NHTSA Research Note, April 2001, Table 3, [crashstats.nhtsa.dot.gov/Api/Public/Publication/01030](https://crashstats.nhtsa.dot.gov/Api/Public/Publication/01030) | vans at light load and at GVW: CG height, inertias | **read** |
| Kelly and Winjobi (Argonne), *Update of Vehicle Material Compositions in the GREET Model*, 1 Oct 2020, [greet.anl.gov/files/vmc_2020](https://greet.anl.gov/files/vmc_2020) | component mass shares of a mid-size car and a small SUV | **read** |
| NCAC / George Mason CCSA, 2010 Toyota Yaris and 2007 Chevrolet Silverado validation decks ([Yaris](https://www.ccsa.gmu.edu/wp-content/uploads/2016/10/2010-toyota-yaris-detailed-validation-v2.pdf), [Silverado](https://www.ccsa.gmu.edu/wp-content/uploads/2016/12/2007-chevy-silverado-coarse-validation-v3.pdf)) | measured mass, CG and inertia of two real vehicles (an independent oracle) | **read** the numbers; the models carry no stated licence |
| Meijaard, Papadopoulos, Ruina, Schwab, *Linearized dynamics equations for the balance and steer of a bicycle: a benchmark and review*, Proc. R. Soc. A 463:1955, [doi:10.1098/rspa.2007.1857](https://doi.org/10.1098/rspa.2007.1857), Table 1 | the benchmark bicycle with rider | **read** (preprint mirror) |
| Moore, *Human Control of a Bicycle*, UC Davis dissertation 2012, [UCD-ITS-RR-12-49](https://itspubs.ucdavis.edu/download_pdf.php?id=2158) | measured real bicycles and riders | **read** |
| Sharp, Evangelou, Limebeer, *Advances in the modelling of motorcycle dynamics*, Multibody Syst. Dyn. 12:251, 2004, appendix | a real motorcycle's part masses and inertias | **read** |
| Kong, Pfeiffer, Schildbach, Borrelli, *Kinematic and dynamic vehicle models for autonomous driving control design*, IEEE IV 2015; Polack et al., *The kinematic bicycle model*, IEEE IV 2017, [hal-01520869](https://hal.science/hal-01520869/document) | the bicycle model, its validity limit | **read** |
| Treiber, Hennecke, Helbing, *Congested traffic states in empirical observations and microscopic simulations*, Phys. Rev. E 62:1805, 2000, [arXiv:cond-mat/0002177](https://arxiv.org/abs/cond-mat/0002177) | the IDM and its parameter table | **read** |
| SUMO [vehicle type defaults](https://sumo.dlr.de/docs/Vehicle_Type_Parameter_Defaults.html) | accel, decel, emergency decel, length by class | **read** |
| UN ECE R13 Rev.2 (E/ECE/324 Rev.1/Add.12/Rev.5), Annex 4; UK Highway Code stopping distances; UK DMRB CD 109 Rev.1 Table 2.10 and eq. 4.13 | braking, cornering and transition limits | **read** |
| Winkler and Ervin, *Rollover of Heavy Commercial Vehicles*, UMTRI-99-19; Ervin et al., UMTRI-83-10/1 (FHWA/RD-83/029) | payload CG heights, rollover thresholds, slosh remarks | **read** (OCR text) |
| Council Directive 96/53/EC Annex I (consolidated 2019) | lorry dimension and mass limits | **read** |
| Volvo 7900 Electric data sheet; Alexander Dennis Enviro400EV brochure 05/2026; Daimler eCitaro press page; Schoemaker, IRU 2007 (passenger mass, Directive 97/27) | bus masses, axle limits, batteries | **read** (fetch or pdftotext) |
| Ford 1.0 EcoBoost Tech Specs 2012; Yamaha MT-07 2025 EU factsheet; DAF LF 280 18 t sheet (Australia) | real vehicle masses and dimensions | **read** |
| Project Chrono, [projectchrono/chrono](https://github.com/projectchrono/chrono) (BSD-3 licence file read), `src/chrono_models/vehicle/` | masses, centres and inertias of a sedan-class chassis, city bus, MAN trucks | **read** (code and JSON; data-file licence not verified) |

## 1. The criteria, written before measuring

Thresholds, from the briefs: **1 µrad** is S6's default population tolerance
([S6 §2](../slices/S6.md): "`tolerance` (radians, default 1e-6)"); **250 µrad** is the per-shot noise S6's
signal-size row quotes (L2; `gradiometer-environment.md` §0 gives 50 µrad per shot at the goal sensitivity,
so 250 µrad is the more generous, and I use it); the audited read's own tolerance is `PHASE_TOLERANCE` =
1e-10 rad (`crates/cav-core/src/forward.rs`).

An effect is classed by its size over D = 1 to 100 m from the tower:
- **MATTERS**: reaches ≥ 250 µrad at some D in that range. The dataset shows it.
- **AUDIT**: reaches ≥ 1 µrad but stays under 250 µrad. Invisible in one shot, above the engine's own
  tolerance; matters for a ledger and for averaged or repeated shots (Gradar's training labels).
- **LOOK**: stays under 1 µrad everywhere. Only for the picture.

Method (`vehicle_sizes.py`): the vehicle is a set of midpoint-sampled uniform cuboids and wheels; the read is
the quasi-static `k_eff T² [g_z(upper IFO) − g_z(lower IFO)]` with ⁸⁷Sr, 698 nm, n = 1000, T = 0.73 s, 5 m
separation (`model.py`; for one point mass it is Carlton and McCabe's Eq. 13, see `gradiometer-environment.md`
§1 row 9). The real read integrates the arms' flight; I did not run it. Ratios (layout against point
mass) are insensitive to that, absolute sizes are good to a few per cent. A static estimate has no
averaging over the 1.46 s flight; for effects faster than about 1 Hz it is an **upper bound**.
The interferometers sit 12 m above the road, so a sign change of the reading falls at D ≈ √2·h ≈ 17 m
(the 20 m column is small for every class because of it, not because the effect vanishes).

## 2. Real mass properties

All masses are with the driver for road vehicles (the makers' EU "kerb" convention: 75 kg driver, fluids,
90 % fuel, per Ford's 2012 sheet, read) unless stated.

### 2.1 Passenger cars: measured, NHTSA

NHTSA's database is the only large set of *measured* inertias (Heydinger et al. 1999: CG ±0.5 %, pitch and
yaw inertia 1 %, roll 2 %; **read**). Rows (mass kg, wheelbase m, track m, front axle to CG a m, CG height h m,
Iyy pitch, Ixx roll, Izz yaw kg m²; front axle fraction = 1 − a/L, **derived**):

| Vehicle (1998 unless stated) | mass | L | track | a | h | Iyy | Ixx | Izz | front frac |
|---|---|---|---|---|---|---|---|---|---|
| Honda Civic 2-door | 1144 | 2.621 | 1.470 | 1.038 | 0.513 | 1617 | 365 | 1785 | 0.604 |
| Mazda Protégé 4-door | 1151 | 2.601 | 1.457 | 1.005 | 0.522 | 1558 | 426 | 1737 | 0.614 |
| Dodge Neon | 1244 | 2.642 | 1.457 | 0.954 | 0.507 | 1748 | 441 | 1945 | 0.639 |
| Ford Taurus 1988 | 1490 | 2.692 | 1.546 | 0.955 | 0.532 | 2556 | 554 | 2725 | 0.645 |
| Honda CR-V | 1545 | 2.616 | 1.531 | 1.180 | 0.644 | 2471 | 579 | 2682 | 0.549 |
| Jeep Grand Cherokee | 1805 | 2.691 | 1.493 | 1.193 | 0.695 | 2894 | 695 | 3101 | 0.557 |
| Ford Explorer | 2018 | 2.827 | 1.484 | 1.295 | 0.697 | 3561 | 740 | 3682 | 0.542 |
| Explorer, loaded to GVWR | 2422 | 2.827 | 1.484 | 1.441 | 0.735 | 4092 | 856 | 4154 | 0.490 |
| 2010 Toyota Yaris (NCAC test, **read**) | 1078 | 2.54 | – | 1.022 | 0.558 | 1498 | 388 | 1647 | 0.597 |

Class summaries (the agent's arithmetic over 19 NHTSA rows, **derived**): radius of gyration over wheelbase
`k_y/L` = 0.46 (small) to 0.48, `k_z/L` = 0.48 to 0.49, roll `k_x/track` = 0.40 to 0.41; CG height about 0.38
to 0.40 of roof height; front fraction 0.60 to 0.62 for small cars and saloons, 0.54 to 0.56 for SUVs (SUV
CG heights 0.64 to 0.71 m, saloons and small cars 0.50 to 0.55 m). Through-origin fits on the 19 rows:
`Izz = 0.237 M L²` (rms 4.9 %), `Iyy = 0.223 M L²` (7.4 %), `Ixx = 0.165 M T²` (5.3 %). A lecture table that
cites the same database (Penn State ME 481, **secondary**) gives larger `k_z/L` for small cars (0.54), so
the two must not be mixed without checking. Loading to GVWR moves the CG rearward by 0.1 to 0.15 m and raises
SUV CG height by about 4 cm. Allen et al. (2003) give regressions on 407 vehicles, `I = 10^k1 l^k2 Tw^k3 Hr^k4 Wt^k5`
with R² 0.92 to 0.97 and s.e. 3.4 to 4.9 % in log₁₀, and CG height 0.39 × roof height (R² 0.83). The database
ends in 1998 and has no Golf, Focus, RAV4 or Qashqai; **no measured inertia of a battery-electric car was
found** (SAE 2021-01-0970 lists CG heights only and was not read).

**Production masses** (Ford's own sheet **read**; others auto-data.net, **secondary**, kerb with driver):
Ford Focus 5-door 1.0 EcoBoost 1276 kg, GVM 1900, wheelbase 2.648 m, tank 55 L; VW Golf VIII 1.5 TSI 1240 kg
(facelift 1274), 2.636 m, 4.284×1.789×1.456 m, tank 50 L; BMW 330i 1470 kg, 2.851 m; Toyota Camry XV70 2.5
1501 to 1533 kg, 2.825 m, 4.88×1.84×1.445 m, tank 60 L; Toyota RAV4 2021 2.0 FWD 1565 to 1610 kg, 2.690 m,
4.60×1.855×1.69 m, tank 55 L; Nissan Qashqai III 1.3 mild hybrid 1330 to 1459 kg, 2.665 m.

### 2.2 Battery-electric against petrol

- **Pack mass**: Tesla Model 3 480 kg for 78.3 kWh usable, Chevrolet Bolt 435 kg for 57 kWh (Arcus teardown,
  CleanTechnica 8 Jul 2018, [link](http://cleantechnica.com/2018/07/08/tesla-model-3-chevy-bolt-battery-packs-examined/),
  **read**, summarised fetch; teardown, not the makers' figures). Ford Mach-E 485 kg for 75.7 kWh and Jaguar
  I-Pace 599 kg for 90 kWh (Munro-derived, **secondary**). Volvo 7900 Electric: 609 kg per 94 kWh pack
  (**read**, data sheet).
- **Kerb mass**: VW ID.3 Pro 62 kWh 1737 kg (auto-data, **secondary**) or 1815 kg (ev-database.org, **read**);
  the petrol Golf 1.5 TSI is 1240 kg, so the electric car is about 500 kg heavier on a wheelbase 134 mm
  longer, about one pack's mass (indicative only: trims differ). Tesla Model 3 US Owner's Manual (**read**,
  manualslib): curb weight 1611 to 1726 kg single motor, 1847 and 1860 dual motor; **laden** front/rear 44/56
  single, 46/54 dual.
- **Position**: pack in the floor between the axles (Leaf gen 1 "under the floor and between the wheels",
  **secondary**); motors on the rear axle (ID.3, Ioniq 5 RWD) or both. A floor pack lowers the centre but
  no measured CG height for an EV was read, so §2.4's EV fit uses an **assumed** target.
- **Effect on the read**: the pack is 23 % of the mass at a height of about 0.3 m; it changes the car's
  vertical quadrupole, a sub-mass-layout effect (§5 row 4), not a new kind of one.

### 2.3 Vans, buses, lorries

- **Vans.** NHTSA research note (Garrott 2001, Table 3, **read**), CG height at light load / at GVW and
  Jxx/Jyy/Jzz in ft·lb·s² at light / GVW: Dodge Caravan 25.5 / 26.4 in; Ford E350 15-seat 31.9 / 35.9 in,
  1078 / 6709 / 6901 → 1393 / 9410 / 9531. NHTSA class average "Van": 1848 kg, 2.947 m, a = 1.480 m, h = 0.698 m,
  992 / 4411 / 4618 kg m² (Penn State table citing Heydinger, **secondary**). Ford Transit L2H2: wheelbase 3.30
  m, load box 3.083 × 1.784 × 1.886 m (one retailer; another sheet gives height 1.786 m, unresolved), payload
  1364 kg, GVW 3500 kg, minimum kerb 2118 kg (**secondary**).
- **Buses.** Volvo 7900 Electric 12 m (data sheet, **read**): 12.11 × 2.55 × 3.30 m, wheelbase 6.00 m, GVW
  19.5 t, axle limits 7.5 / 12 t, unladen 13,167 kg for the 198 kWh version (older UK certificate,
  **secondary**), batteries up to 5 packs of 609 kg. Alexander Dennis Enviro400EV (brochure 05/2026, **read**):
  11.1 × 2.55 × 4.2 m, wheelbase 5.9 m, unladen about 13,650 kg, GVW 19.5 t, 96 passengers, 472 kWh. Mercedes
  eCitaro: batteries on the roof and in the old engine bay (**secondary**), GVW 20 t. Chrono's CityBus
  (**read**): chassis 13,000 kg, centre (−4.0, 0, 0.86) m with the front axle at 0 and the rear at −7.184 m,
  inertia (13.5e3, 13.5e3, 115.1e3) kg m² (the equal Ixx and Iyy look wrong for a bus). **Passenger mass**: 68 kg
  excluding hand luggage in Directive 97/27 Annex I 7.4.3.3.1 (**read** via Schoemaker, IRU 2007; measured
  passengers averaged about 7 kg more). Cohen (2006): a typical transit bus 17,200 kg, CG height 0.842 m
  (loading not stated).
- **Rigid lorry.** DAF LF 280 18 t 4×2 (**read**): GVM 18,000 kg, unladen chassis with sleeper cab and empty
  tank 5577 kg (front 3551, rear 2026), wheelbase 6.25 m, rear overhang 2.88 m, 6.7 L engine, fuel tank 430 L
  (aluminium, 620 mm high), frame rails 270×75×8 mm, 295/80 R22.5 tyres, rear duals. 315/80 R22.5: overall
  diameter 1077 mm, loaded radius 499 mm (Michelin, **read**); Chrono's MAN tyre 104 kg, wheel radius 0.629 m,
  spin inertia 31.7 kg m² about the axle (**read**); EU VECTO's 315/80 R22.5 spin inertia 17.6 (unit assumed
  kg m²). Chrono MAN 5 / 7 / 10 t chassis (**read**): 7085 / 8285 / 10,785 kg, CG height 0.744 m, Izz 29.4e3 /
  34.4e3 / 44.7e3 kg m² (pitch 28.5e3 / 33.3e3 / 43.4e3), roll 3.4e3 to 5.2e3, which looks low for a real truck.
- **Articulated lorry.** Directive 96/53/EC (**read**): length 16.50 m (artic), 18.75 m (road train), 12 m
  rigid; width 2.55 m; height 4.00 m; kingpin to rear of semi-trailer 12 m; swept circle 12.5 / 5.3 m; gross
  40 t (5- or 6-axle), 44 t intermodal; UK 44 t for six axles (**secondary**). 13.6 m tri-axle curtainsider
  tare about 7000 kg (listings 6700 to 7380, **secondary**, ≈7000 **derived**). Tractor kerb mass,
  fifth-wheel position and trailer axle spacings: **not found, assumed** (§8). **Payload CG**: UMTRI uses
  80 in (2.03 m) nominal, 70 to 110 in studied, 105 in the practical maximum in van trailers; trailer body CG
  60 in, load floor 132 to 140 cm (UMTRI-83-10/1 and UMTRI-99-19, **read**, OCR). Rollover threshold of a
  loaded 5-axle tractor-van semitrailer at legal GVW 0.25 to 0.5 g, petroleum semitanker about 0.35 g
  (UMTRI-99-19, **read**).
- **Slosh** (UMTRI-99-19, **read**): in a circular tank the rollover threshold falls continuously with fill
  and is lowest when full; a rectangular tank is worst at intermediate fill; a circular tank's liquid acts as
  if its mass sits at the tank centre; transient slosh amplitude is about twice steady state.

### 2.4 Two wheels

- **Bicycle with rider.** Meijaard's benchmark (Table 1, **read**): wheelbase 1.02 m; wheels 0.3 m / 2 kg and
  0.35 m / 3 kg; rear frame plus rider 85 kg at 0.3 m forward of the rear contact and 0.9 m high, inertia
  9.2 / 11 / 2.8 kg m²; fork and bars 4 kg at (0.9, 0.7) m; total 94 kg. Moore's measured Batavus Browser (a
  Dutch city bike): 18.2 kg bare, wheel radii 0.34 m, wheel spin inertia 0.15 kg m², frame CG 0.54 m high;
  with a 72 kg rider the rear frame plus rider is 86 kg with CG 1.03 m high (**read**).
- **Motorcycle with rider.** Sharp, Evangelou and Limebeer's Suzuki GSX-R1000 (**read**): wheels 11.9 (front)
  and 14.7 kg (rear), main frame 165 kg, swing arm 8 kg, front frame 10 kg, rider 72 kg of which the upper body
  33.7 kg; wheel spin inertia 0.484 / 0.638 kg m². Yamaha MT-07 (EU 2025 factsheet, **read**): wet mass 183 kg,
  wheelbase 1.395 m, seat 0.805 m, tank 14 L, 120/70 ZR17 and 180/55 ZR17. Sharp 1971 (OCR, noisy): rear frame
  CG about 0.62 m high. Balanced lean: `tan θ = v²/(gR)` (arXiv:1611.03857, **read**).
- **The rider and passengers.** De Leva (1996) segment mass fractions, male (via Duarte's notebook,
  **secondary**; they sum to 1 with two arms and two legs): head 0.0694, trunk 0.4346, upper arm 0.0271,
  forearm 0.0162, hand 0.0061, thigh 0.1416, shank 0.0433, foot 0.0137, with centres 0.45 to 0.60 of the
  segment length from the proximal end. **Adult mass**: ISO 2416 conventional passenger mass is 68 kg plus 7 kg
  luggage (1976 sample **read**; 1992 **secondary**); 75 kg is the EU driver mass (Regulation 1230/2012,
  **secondary** snippet); Health Survey for England 2024: mean 86.2 kg men, 73.0 kg women (**read**). *The
  brief's "75 kg per ISO 2416" is wrong: 75 kg is the driver in the regulation, 68 kg is ISO 2416.*

### 2.5 Sub-masses and where they sit

Argonne's teardown averages (Kelly and Winjobi 2020, **read**), as a share of 3054 lb (1385 kg) of dry
components of a mid-size car; the small SUV is 3705 lb (1681 kg) in brackets. The "body" group of the
paper (53 %) includes the interior, doors, glass and seats; the body-in-white alone is 22 %.

| Part | Car share | SUV share | Where |
|---|---|---|---|
| Body-in-white | 22.4 % (310 kg) | 22.0 % | shell, roof 40 % |
| Doors (four) | 8.1 % | 7.8 % | sides, belt height |
| Engine, no fuel storage or exhaust | 8.3 % (115 kg) | 7.7 % | over or ahead of the front axle, 0.5 to 0.6 m |
| Transmission and clutch | 6.3 % (87 kg) | 5.9 % | beside the engine |
| Tyres and wheels (four) | 7.4 % (102 kg, 25.6 kg per corner) | 7.3 % | axle height = rolling radius |
| Front / rear suspension | 5.3 % / 4.8 % | 5.0 % / 4.5 % | at the axles, unsprung |
| Brakes, steering, driveshaft | 3.9 %, 1.6 %, 2.5 % | 3.9 %, 1.4 %, 4.7 % | |
| Fuel storage (tank, pump, lines) | 1.2 % (16.9 kg) | 1.2 % | under the rear seat, 0.2 to 0.4 m |
| Exhaust | 2.1 % | 1.9 % | underfloor, centre line |
| Front seats / rear seats | 3.0 % / 1.7 % | 2.7 % / 2.7 % | |
| Glass | 1.6 % | 1.3 % | greenhouse |

Not included: fluids, fuel and people. Fuel: 50 L × 0.74 kg/L (petrol density **assumed**, 0.72 to 0.77).
Engines (**secondary**, wet or dry not stated): Ford 1.0 EcoBoost 97 kg, Toyota A25A 118 kg, VW EA888 Gen 1
142 to 144 kg. The tyre masses of 225/45 R17 and 205/55 R16 were **not verified**: the wheel (tyre and rim)
mass is the Argonne figure, 21 to 26 kg a corner. A car wheel's spin inertia is ≈1.0 (disc) to 1.9 (ring)
kg m² for 20 kg at 0.31 m (**derived**, no primary source found for 1.0 to 1.5).

### 2.6 What a layout of parts reproduces (`classes.py`, `fit`)

The builder lays a car out from Argonne's shares and fits three knobs (a shift of the shell along the car,
a height scale and a length scale of the shell) so the front axle fraction, centre height and pitch radius of
gyration hit their targets. The remaining two inertias are then **checks**:

| Class (published example) | Mass kg | Front frac (target → got) | CG h m | Iyy: regression → got | Izz: regression → got | Ixx: regression → got | Knobs (dx m, z, l) |
|---|---|---|---|---|---|---|---|
| Hatchback (Golf VIII) | 1240 | 0.60 → 0.60 | 0.55 | 1921 → 1903 (−1 %) | 2042 → 2075 (+2 %) | 491 → 403 (−18 %) | −0.23, 1.05, 1.20 |
| Saloon (Camry XV70) | 1517 | 0.61 → 0.61 | 0.55 | 2700 → 2743 (+2 %) | 2869 → 2974 (+4 %) | 629 → 512 (−19 %) | −0.12, 1.05, 1.15 |
| SUV (RAV4 FWD) | 1585 | 0.55 → 0.55 | 0.68 | 2558 → 2555 (0 %) | 2718 → 2615 (−4 %) | 670 → 732 (+9 %) | −0.42, 1.28, 1.03 |
| EV hatchback (ID.3 62 kWh) | 1737 | 0.48 → 0.48 | 0.52 | 2972 → 2944 (−1 %) | 3159 → 3148 (0 %) | 681 → 574 (−16 %) | −0.58, 1.04, 1.36 |

("Regression" is the note's own fit to the NHTSA rows, §2.1, **derived**; the targets for the front fraction
and height are NHTSA class values, **assumed** to carry over to these models.) Roll inertia is 16 to 19 % low
for three of four: the shell is not wide enough where its mass sits, and the builder needs a fourth knob
(shell width and mass at the sill) before TASK-S6-NEW-a's criterion of 10 % on roll can pass. The EV knobs
hit their bounds (dx −0.58 of a −0.60 limit, length 1.36): the **assumed** target (front 0.48, h 0.52) and
pack position push the fit; read it as "the EV needs measured targets", not as a result. Heavy vehicles are
laid out by hand (no published inertia to fit but Chrono's, which looks wrong for roll): a laden rigid lorry
comes to 17,952 kg with its centre at 1.76 m, an articulated lorry to 43,975 kg at 1.75 m (payload CG 2.05 m,
UMTRI's 2.03 m), and a bus with 60 passengers to 17,323 kg with the centre 1.45 m up (the Chrono diesel
CityBus has 0.86 m, almost certainly a chassis-frame reference).

**Cross-check the NCAC Yaris.** Measured: 1078 kg, CG 1.022 m behind the front axle (front fraction 0.597) and
0.558 m high, inertia 1498 / 1647 / 388 kg m² (pitch / yaw / roll), wheelbase 2.54 m. A Yaris layout is a
natural held-out oracle for TASK-S6-NEW-a, because none of its numbers went into the fit.

## 3. Geometry

### 3.1 Open models and their licences (research agent, primary pages **read** unless stated)

| Candidate | Gives | Licence | Usable in the repo? |
|---|---|---|---|
| [Kenney Car Kit](https://kenney.nl/assets/car-kit) | low-poly cars | CC0 | yes, no credit needed; no mass layout, cartoon proportions |
| [CARLA](https://github.com/carla-simulator/carla) assets | UE4 meshes of many (branded) cars | "CC-BY" (version not stated); code MIT | credit-only, but large and branded; no layout |
| [Quaternius](https://quaternius.com/license.html) packs | low-poly vehicles | custom: free use, no attribution; §3a bans redistributing the assets as packs | **no** (do not commit the files) |
| Wikimedia Commons | blueprints, some 3-D | per file: CC0, PD, CC-BY, CC-BY-SA only | per file; manufacturer drawings are often not free |
| TUM DrivAer (Heft, Indinger, Adams 2012) | fastback, estate, notchback bodies, 18 variants | none stated; CAD "on request" | **no** until the terms are known (derived data sets are CC-BY-NC / CC-BY-SA, **secondary**) |
| Ahmed body (Ahmed, Ramm, Faltin, SAE 840300, 1984) | 1044 × 389 × 288 mm box, 25° / 35° slant, 50 mm clearance | published dimensions (facts) | citable; **secondary** (paper not read) |
| NASA GCM (TM-2006-213489) and GTS (TM-2001-209621) tractor-trailer models | 1:8 class-8 tractor-trailer; trailer 13.7 m; gap 1 m | US government work (presumed public domain) | citable dimensions; GTS only a title and abstract |
| NCAC / GMU CCSA FE models (Yaris, Silverado) | per-part masses inside LS-DYNA decks | none stated (contact CCSA) | **no**; the validation numbers (§2.1) are facts |
| Project Chrono: code | vehicles Sedan, HMMWV, CityBus, MAN, UAZ, FMTV… | BSD-3 (file read) | yes, with the licence notice |
| Project Chrono: `chrono-data` meshes and JSON | meshes, inertias | **not verified** (raw files blocked; "compatible with BSD-3" per a developer) | no, until checked; numbers in §2 are facts from the source files |

Not checked: Poly Pizza (403), Sketchfab, Gazebo Fuel, Udacity simulators, OpenModelica's library, Euro NCAP
and ADAC dimension databases, the Windsor, SAE and MIRA reference models.

**Recommendation: do not import a mesh.** (1) No candidate gives masses by part, which is what the read needs;
(2) the clean ones are low-poly or branded; (3) a mesh import is S19's second path beside profiles (S29 §2),
so it should wait for that slice and then be an option; (4) a profile built from published outer dimensions
carries only facts. The dimensions *are* usable: overall length, width, height, wheelbase and track for the
Golf VIII, Camry XV70, RAV4, Transit, a bus, the lorries and the CB500F are in §2.1 and §2.3; **overhangs,
ground clearance, bonnet and roof line, windscreen rake and wheel diameter were not found for any class** and
come from the owner's choice or from a manufacturer sheet (§8).

### 3.2 How to build each class from profiles plus parts

S6-06's `Extrude`, `Revolve` and `Sweep` (profile of up to 64 holes; polygon, circle, rounded rectangle or
closed Catmull–Rom curve) are the only shape makers needed, and there is **no boolean** in `ShapeKind`, so a
vehicle is a **rig of parts** (S6-02: bones of parts with their own tree and mass, up to `MAX_BONES` 128; an
articulated lorry with its payload is about 40). Each part:

| Part | Shape | Profile | Mass |
|---|---|---|---|
| Lower body and floor | `Extrude` along y, the **side outline** as a closed Catmull–Rom curve (bonnet, belt line, tail) | `(x, z)` through ~10 points scaled by L, H, wheelbase | shell shares × `zs`, `ls` fit knobs |
| Greenhouse (cabin, glass) | `Extrude` of a trapezoid side profile, narrower than the lower body | 4 to 6 points | glass + roof share |
| Doors, seats, battery, engine, gearbox, tank, payload | `Extrude` (rounded rectangle) | from §2.5 sizes | each its own share, own density |
| Wheel and tyre | `Revolve` about the axle of the half-section: tyre as a rounded rectangle off the axis, a rim as a thinner rectangle; one body for tyre + rim | `(ρ, w)` | wheel mass, 21 to 26 kg (car), ≈90 (lorry) |
| Exhaust, driveshaft, axle | `Extrude` or `Revolve` (cylinder) | circle | their shares |
| Occupant (de Leva) | six `Extrude`d boxes (head, trunk, thighs, shanks, feet, arms) hip-referenced | | fractions of 75 kg |
| Bus / van / lorry body | `Extrude` of a rounded-rectangle section along the length | | shell mass |
| Bicycle, motorbike | wheels by `Revolve`, frame as an `Extrude` of a thin side outline, rider as an occupant | | per §2.4 |

**Matching the specification.** Each part's mass is fixed (the Argonne share times the class's dry mass, §2.5),
so the **total is the spec's to the bit by construction**. The centre and the inertia come from the layout, and
the three knobs of §2.6 (plus the fourth, shell width) bring the axle split, centre height and pitch and roll
inertia onto the published values; `exact_properties` in `model.py` is the checker (exact own tensors plus the
parallel-axis rule, so it does not depend on sampling). The engine's tree moments (mass, first, second) give
the same numbers on the voxelised body to the voxel pitch, which is test V2 below. For a class with *measured*
inertia (the Yaris, the Silverado) the held-out check is the real test.

Bodies are cheap: a car is 20 to 30 trees, which for the population's far read collapse into the body's root
moments (S6 §2, "read by its tree's root moments (mass, second and third, turned)"). The vehicle's *second*
moment is what the far read keeps, so the inertia match is also what makes the far read right (§5 row 1).

## 4. Motion

All sourced below unless **assumed**. The model is deliberately the simplest that is honest about its limits.

### 4.1 Position and heading: the kinematic bicycle on a lane path

With the reference at the centre of mass (Kong 2015 eq. 1a to 1e = Polack 2017 eq. 2a to 2e, **read**):
`β = atan(lr tan δ / (lf + lr))`, `ẋ = v cos(ψ + β)`, `ẏ = v sin(ψ + β)`, `ψ̇ = (v/lr) sin β`, `v̇ = a`. At the
rear axle: `ψ̇ = v tan δ / L` (**derived**), turning radius `R = L / tan δ`. For a path, invert: **steering
angle** `δ = atan(L κ)` from the path's curvature κ (closed form from S6-10's `Path`; a corner arc has constant
κ, a clothoid transition has κ linear in arc length). **Validity** (Polack et al., **read**): lateral
acceleration up to about 0.5 μg, "errors can become very large" above; with μ = 0.8 that is 4 m/s². Normal
traffic is far inside it. **Ackermann** (derived): `cot δ_out − cot δ_in = track / L`, wheel-speed ratio on a
turn `v_out / v_in = (R + t/2)/(R − t/2)`.

**Articulated lorry**, low speed, no sideslip (derived; Zhe and Minor 2022, arXiv:2207.07198, **read**, give
the hitch angle equation; their signs were not checked): tractor rear axle radius `R₁ = L₁ / tan δ`, kingpin
`R_kp = √(R₁² + a²)` (`a` = fifth wheel ahead of the rear axle), trailer axle `R₂ = √(R_kp² − L₂²)`, hitch angle
`θ = atan(L₂/R₂) − atan(a/R₁)`, **off-tracking** (the front axle path to the rearmost wheels) `R_front − R₂`
with `R_front = √(R₁² + L₁²)`. Directive 96/53/EC's swept circle is 12.5 m outer, 5.3 m inner (**read**);
off-tracking is the quantity the legal swept circle bounds. Chrono's MAN truck: minimum turning radius 11.5 m,
maximum steer 39° (**read**).

### 4.2 Speed profiles and limits

| Quantity | Value | Source |
|---|---|---|
| SUMO defaults: accel / decel / emergency decel / length m | passenger 2.6 / 4.5 / 9 / 5; delivery 2.6 / 4.5 / 9 / 6.5; truck 1.3 / 4 / 7 / 7.1; trailer 1.0 / 4 / 7 / 16.5; bus 1.2 / 4 / 7 / 12; coach 2.0 / 4 / 7 / 14; motorcycle 6 / 10 / 10 / 2.2; bicycle 1.2 / 3 / 7 / 1.6 | SUMO docs, **read** ("convenient values, not maxima") |
| IDM, Treiber 2000 | v₀ 120 km/h, T 1.6 s, a 0.73 m/s², b 1.67 m/s², δ 4, s₀ 2 m, length 5 m | PRE 62:1805 Table I, **read** (a 0.73 is a very sedate car: 0 to 100 km/h in 45 s) |
| Type-0 braking, UN R13 Annex 4 | M1 ≥ 5.8 m/s² (80 km/h, `s ≤ 0.1v + v²/150`); M2, M3, N ≥ 5.0 m/s² | R13 Rev.2, **read** (column alignment from text extraction) |
| Highway Code stopping | braking distance 14 m at 30 mph, 55 m at 60 mph, 75 m at 70 mph ≈ 6.5 m/s², thinking 0.67 s | **read**; deceleration **derived** |
| Curve radius, UK DMRB CD 109 | desirable minimum R = V²/14.14 km/h units: 255 m at 60 km/h, 1020 m at 120 km/h; V²/R = 14.14 to 28.28 corresponds to 1.09 to 2.18 m/s² | **read**; accelerations **derived** (V²/R in km/h = 12.96 a_lat) |
| Transition (clothoid) length | `L = V³/(46.7 q R)`, jerk q ≤ 0.6 m/s³ (≤ 0.3 desired) | CD 109 eq. 4.13, **read** |
| Passenger comfort | lateral 1.18 m/s², 0.6 m/s³ (de Winkel 2023); standing passengers ≈ 0.1 g | **secondary** |
| Heavy vehicles | limiter 25 m/s (56 mph), EU 90 km/h; acceleration 0.5 to 1 m/s², braking 5 to 6 m/s² | limits **secondary**; the rates **assumed** (UN R13's 5.0 m/s² type-0 minimum is the floor, **read**) |

Recommended profile for a lane path (`speed` of S6-10's `Path`, §7 task d): piecewise **constant jerk**
(trapezoid acceleration), each segment closed form, with `a_acc` = SUMO's by class (2.6 m/s² car, 1.3 truck,
1.2 bus), comfortable braking 3 m/s² (**assumed**; SUMO's 4.5 as its "decel"), emergency 6.5 (Highway Code) to 9
(SUMO), jerk 0.6 m/s³ (DMRB's limit for transitions, taken as the jerk limit **assumed**), and
**cornering speed** `v = √(a_lat R)` with `a_lat` = 2 m/s² for a car on a junction arc (a 15 m arc gives
5.5 m/s, **derived**; lower for buses, 0.1 g, **assumed**), 4 m/s² maximum. Car-following (IDM) needs
neighbours' state and so is *not* a property of independent keyed members: leave it to a later task, and give
each member its own speed spread and its stops at junctions as events (§7 task d).

### 4.3 Wheels

Rolling without slip: `ω = v / r_eff` with `r_eff` slightly below the unloaded radius (205/55 R16 unloaded
0.316 m, **derived**; a 315/80 R22.5 loaded 0.499 m, **read**); spin angle is the **arc length** of the path
over `r_eff`, exact from S6-10's arc-length parametrisation, so no integration drift. Slip ratio
`κ = (Ω r − V)/V` (**secondary**); normal driving is well inside it (an assumed few per cent; Pacejka's figure
was not found), and the wheel angle error from slip is invisible. On a turn the inner wheel spins slower by
the ratio above. The front wheels' steer angles are from §4.1; both are poses of the wheel bones in the rig.

### 4.4 Body pitch and roll

Quasi-static: the sprung part turns about the roll axis by `φ = a_y × (roll gradient)` and about the pitch
axis by `θ = a_x × (pitch gradient)`. Quasi-static roll from load transfer (memory, **unverified**):
`φ = a_y m_s h / (K_φ − m_s g h)`. Typical gradients (3 to 6°/g for cars, 6 to 9°/g for trucks and buses;
nose dive of 1 to 2° per 0.5 g): **not verified** (the agent found no primary source); the effect
calculation uses 3.75°/g (1.5° at 0.4 g) for a hatchback, 3° at 0.4 g for the SUV, 4° for a laden lorry, 2° for a
bus; a builder must measure or source gradients per class (§7 task e). A simple second-order response:
`θ̈ + 2ζω θ̇ + ω² θ = forcing` with ζ 0.2 to 0.4 and body bounce about 1 Hz, wheel hop 10 to 13 Hz (a course
note, **secondary**). Bounce amplitudes are **assumed** (1 cm).

### 4.5 Fuel slosh

First-mode frequency of a rectangular tank (standard, memory, **unverified**): `ω² = (π g/L) tanh(π h/L)`;
equivalent pendulum for a cylindrical tank (Abramson, via arXiv:1603.06931 eq. 2, **read**): `l = (R/1.84)
coth(1.84 h/R)`, `m = m_F (R/(2.2 h)) tanh(1.84 h/R)`, `ω² = g/l`. For the read, a **car's** tank is an AUDIT
effect at most; a tanker is not.

## 5. What changes the gravity-gradient signal

Quasi-static radians from `vehicle_sizes.py` (full table, 9 ranges, in `vehicles/vehicle_sizes.out.txt`);
tower at the origin, interferometers 12 m above the road, **vehicle centre on a road D m away**, worst of
broadside and end-on where it matters. Reading the table: the first row is the signal itself.

| # | Effect | D = 5 m | D = 20 m | D = 100 m | ≥ 250 µrad out to | Class |
|---|---|---|---|---|---|---|
| 0 | Hatchback signal, 1240 kg, broadside | 1.55 | 0.044 | 1.9e-3 | all | – |
| 0 | Rigid lorry laden 18 t | 24.8 | 0.99 | 0.027 | all | – |
| 0 | Articulated lorry 44 t | 44.9 | 2.40 | 0.067 | all | – |
| 1 | **Shape against a point mass**, hatchback | 4.1e-2 | 1.4e-3 | 1.3e-6 | 20 m | MATTERS |
| 1 | same, saloon / SUV / EV / van | 6.1e-2 / 5.0e-2 / 6.4e-2 / 0.10 | 2.1e-3 / 1.3e-3 / 2.0e-3 / 3.0e-3 | 1.9e-6 / 1.6e-6 / 2.0e-6 / 2.9e-6 | 20 m | MATTERS |
| 1 | same, bus 60 pass. / rigid lorry / artic lorry | 4.4 / 3.5 / 24.3 | 0.11 / 0.056 / 0.74 | 1.2e-4 / 8.5e-5 / 9.1e-4 | 50 / 50 / 100 m | MATTERS |
| 1 | same, motorbike / bicycle | 7.9e-4 / 5.8e-4 | 2.0e-5 / 1.0e-5 | 2e-8 / 6e-9 | 10 / 5 m | MATTERS (near) |
| 2 | A same-mass **box** of the same outer size on the true centre against the layout, hatchback / SUV / lorry / artic | 3.8e-3 / 1.6e-2 / 0.52 / 4.2 | 2.1e-4 / 2.4e-4 / 1.7e-3 / 6.6e-2 | 2e-7 / 5.9e-7 / 1.6e-5 / 1.3e-4 | 10 / 10 / 50 / 50 m | MATTERS |
| 3 | **Centre wrong by 5 cm** (worst axis), hatchback / lorry | 1.7e-2 / 0.33 | 9.2e-4 / 1.5e-2 | 2.7e-6 / 4.0e-5 | 20 / 50 m | MATTERS |
| 3 | by 20 cm | 6.8e-2 / 1.3 | 3.7e-3 / 5.9e-2 | 1.1e-5 / 1.6e-4 | 30 / 50 m | MATTERS |
| 4 | **Inertia**: hatchback shell 10 % longer (Iyy +11.5 %, centre moves 1.8 cm) | 5.5e-3 | 1.9e-4 | 1.7e-7 | 10 m | MATTERS (≤ 10 m) |
| 5 | **Wheel spin**, axisymmetric wheel | 0 | 0 | 0 | – | LOOK |
| 5 | car wheel 60 g imbalance, peak to peak | 5.5e-6 | 4.8e-7 | 5.7e-10 | none | AUDIT (≤ 5 m) |
| 5 | lorry wheel 400 g imbalance | 5.2e-5 | 4.9e-6 | 5.9e-9 | none | AUDIT (≤ 30 m) |
| 5 | voxel wheel lattice, pitch 5 cm, a quarter turn | 2.5e-10 at 3 m | 2.2e-12 at 10 m | – | none | LOOK |
| 5 | gravitomagnetic term of four spinning wheels | ~2e-16 at 2 m | | ~1e-18 at 10 m | none | LOOK (order of magnitude) |
| 6 | **Roll**: hatchback 1.5° / SUV 3° / bus 2° / rigid lorry 4° / artic 3° / motorbike lean 30° | 3.5e-3 / 1.3e-2 / 0.22 / 0.63 / 0.80 / 2.9e-2 | 4.4e-5 / 1.1e-4 / 2.3e-4 / 1.9e-3 / 3.3e-3 / 5.7e-4 | 5.8e-7 / 1.8e-6 / 2.8e-5 / 7.1e-5 / 1.2e-4 / 3.8e-6 | 10 / 10 / 50 / 50 / 50 / 20 m | MATTERS |
| 6 | **Pitch**: hatchback 1° (0.5 g braking) | 1.1e-4 | 8.9e-6 | 1.2e-8 | 2 m | AUDIT |
| 7 | **Bounce** 1 cm (instantaneous): hatchback / laden lorry | 2.1e-3 / 3.2e-2 | 1.5e-4 / 2.7e-3 | 1.5e-7 / 2.2e-6 | 5 / 30 m | MATTERS (upper bound; averaging reduces) |
| 8 | **Fuel** 33 kg moved 5 cm | 8.6e-5 | 2.9e-7 | 7e-10 | none | AUDIT (≤ 10 m) |
| 8 | **Tanker**: 10.65 t of liquid moved 10 cm | 2.7e-2 | 5.8e-6 | 2.4e-7 | 10 m | MATTERS (near) |
| 8 | One more 75 kg **passenger** (rear seat) | 9.8e-2 | 2.9e-3 | 1.1e-4 | 50 m | MATTERS |
| 8 | Adult mass 68 against 75 kg | 9.2e-3 | 2.7e-4 | 1.1e-5 | 20 m | MATTERS |
| 8 | Driver's trunk leans 5 cm | 5.4e-5 | 4.8e-7 | 1e-9 | none | AUDIT (≤ 10 m) |
| 9 | **Lane position** wrong by 1 m | 0.34 | 2.7e-3 | 5.3e-5 | 50 m | MATTERS |
| 9 | **Braking** to rest at 3 m/s², stopping 5 m short of the closest-approach point, against constant 13 m/s | max difference 0.29 rad at D = 10 m (peak reading 0.375); 4.3e-2 at D = 20 (peak 4.8e-2) | | | – | MATTERS |

What this means, plainly:
- **Shape beats point mass out to tens of metres.** A car as one point is right to 250 µrad only beyond 20 m
  and to 1 µrad only beyond ~100 m. The far read of a car as a point (monopole) at the S6-01 tolerance of 1e-6
  is wrong inside 100 m; as monopole plus second moments (the **inertia tensor**, which §2.6 matches) it is right
  once the third-order term (octupole) is below the tolerance. This note did not run the octupole; the builder
  must measure it (§7 task h).
- **The published inertia is worth matching** (a 10 % inertia change is 3.1 mrad at 10 m), but inside ~10 m
  no published property pins the layout to 250 µrad (a 1 % inertia is NHTSA's measurement accuracy, giving
  about 300 µrad at 10 m): *inside 10 m the vehicle is the model's, internally consistent and sourced, not the
  real car*. Say so in the validation report.
- **The mass is not a given.** An adult's mass alone (68 against 75 kg, 7 kg) is 9 mrad at 5 m: occupants,
  payload and fuel level must be drawn per member (task f), not fixed per class.
- **Wheel spin is not signal**; steering is only look. Spin is physically nothing for an axisymmetric wheel,
  and the lattice artefact of a voxelised spinning wheel is 2.5e-10 rad (a point-cell estimate with 1/27 cell
  sub-sampling; the real engine's cube kernel may differ by a small factor), over the engine's audit
  tolerance (1e-10) only at 3 m. So spin the wheel in the render and in the rig for show, keep it in the read
  only if a bit-identical result (analytic cylinder) is wanted.

Not done: the real flight integral (a few per cent on absolute values); averaging of faster-than-1 Hz effects
over the flight (bounce, pitch); the near field below 1 m. The listed numbers are *estimates for decisions*, not
oracle values.

## 6. What waits for rigid-body dynamics with contact, and what does not

| Needs | Where |
|---|---|
| **Closed form** from the path (S6-09 poses, S6-10 paths): position, heading from the tangent (with the slip angle β), steering angle from curvature, wheel spin from arc length, speed profile with jerk/accel/brake/cornering limits (piecewise polynomial), hitch angle and off-tracking in a steady turn, the Ackermann pair, quasi-static pitch and roll from the path's acceleration, vehicles on terrain (wheel heights from the ground by S25-13's ray query) | S6 (this note's tasks) |
| **Live** (S29, TASK-S6-13; RK4 at a power-of-two step, `Spring`, `Force`, `Torque`): the second-order suspension (a `Live` torque from the base acceleration through a time function), a tractor-trailer's hitch transient (a spring-damped body behind the tractor), fuel slosh as a spring-attached body (S29's `Spring` joins a centre to another live body's centre), driver's reaction and braking in response to an event (`Meet`, `Reading`, S29-06's events) | after S29 (S6-13) |
| **Needs S7 or later**: tyre-ground contact forces, slip dynamics, skidding, wheel lock, the car pushed or hit (S7 voxel contact makes kinematic colliders, "a platform, a car" are prescribed; a car stays a kinematic collider and does not feel a push), a vehicle falling off a kerb or crashing, **joints** and axle constraints (S7 says "Not in S7: joints and articulated rigid bodies; rolling resistance and contact patches for wheels"), and rollover | S7 does *not* include joints or tyres: a slice after S7 (the sensible name is "vehicle dynamics"); crash damage is S30 |
| Deformable parts (a flexing chassis, tyre deflection) | S28 (modal), not needed for the read at these scales |

So everything a *traffic* scene needs (paths, speeds, wheels turning, body leaning, loads) is S6-level
closed form; **suspension and slosh dynamics** are S29 live; **only forces** (tyres, brakes as torque,
crashes) wait.

## 7. The proposed tasks and their criteria

Ids are placeholders (`TASK-S6-NEW-x`); the coordinator assigns real ones. They fit into the S6 list of
`docs/slices/S6.md` §8 (steps 7 to 12: walkers' rig, populations, the outdoor library) and later slices as
marked. Every row is a test with a control arm that fails when the property is broken, written before
measuring; none moves a tolerance.

| Task | What | Needs | Test and pass criterion (control) |
|---|---|---|---|
| **TASK-S6-NEW-a** vehicle spec and the mass-property checker | `VehicleSpec { class, dims, parts: [{name, shape, mass, group}], … }`; `mass_properties(spec)` returning mass, centre, inertia; the 11-class table of §2 as data with its sources in comments; the held-out Yaris and Silverado numbers as fixtures | S6-02 | **V1** `vehicle_classes_match_their_specs` (`cav-sim`, q): mass = spec to ≤ 1e-12 relative; front fraction within 1 %, CG height within 2 cm, `Iyy`, `Izz` within 4 %, `Ixx` within 10 % of the published or regressed target for each car class; the held-out **Yaris** within 2 cm, 3 % mass, 5 % pitch and yaw, 12 % roll (control: the same Yaris with the engine moved 0.5 m forward misses the front fraction by ≥ 3 %; a uniform box of the same size and mass misses `Iyy` by ≥ 15 %). **V2** `voxelised_vehicle_has_the_layouts_moments` (q): the body's tree root moments against the exact `mass_properties` ≤ 1 % at pitch 5 cm on a hatchback, mass to the bit (control: one part dropped breaks the mass at 1e-12) |
| **TASK-S6-NEW-b** the part library | 11 classes (hatchback, saloon, SUV, petrol and battery-electric, van, bus, rigid and articulated lorry, motorbike, bicycle) built from profiles (§3.2), each part its own tree, drawn as instances; **no imported mesh**; the dimensions credited | S6-06 (merged), S6-02 | **G1** `vehicle_outlines_are_the_published_dimensions` (q): length, width, height, wheelbase and track within 1 % of the spec; every part inside the bounding box; wheels tangent to the road within a cell (control: a wheel radius off by 5 % misses tangency) |
| **TASK-S6-NEW-c** wheels and steering rig | the wheels' spin from arc length over `r_eff`, front steer from curvature (`δ = atan(Lκ)`), Ackermann inner/outer pair, rear axle of a lorry on twin tyres | S6-10, S6-02, -b | **W1** `wheels_roll_without_slip` (q): for a path of straights, arcs and clothoids, the wheel centre's speed equals `ω r_eff` to ≤ 1e-12 relative at 10⁴ times, and the contact point's speed 0; **W2** `ackermann_holds` (q): `cot δ_out − cot δ_in = t/L` ≤ 1e-12; **W3** `spin_does_not_change_the_read` (q): an analytic wheel at any spin = unspun to the bit; a voxel wheel within 1e-9 rad at 3 m; controls: spin rate ×1.1 breaks W1; a spoked rim with one heavy spoke changes the read by ≥ 1e-8 rad (so the test can see a real asymmetry) |
| **TASK-S6-NEW-d** road kinematics | the bicycle model on a lane path; speed profile (jerk-limited trapezoid) with class limits (§4.2); cornering speed `v = √(a_lat R)`; junction stops as events; articulated hitch angle (§4.1) | S6-10, S29-06 for stops | **K1** `a_lateral_never_exceeds_its_limit` (q): over every arc of 100 random lane paths `a_lat ≤ limit` + 1e-9; **K2** `a_braking_stop_is_v2_over_2b` (q): stopping distance = `v²/2b` ≤ 1e-9 relative, and a jerk-limited stop within the closed form; **K3** `heading_follows_the_tangent_plus_beta` (q); **K4** `trailer_off_tracking_matches_the_formula` (q): steady 90° turn at R = 12.5 m: off-tracking = `R_front − R₂` (§4.1) within 1e-9, and the swept circle ≤ 12.5 / ≥ 5.3 m (Directive 96/53/EC); controls: constant speed through a 15 m arc exceeds `a_lat` (K1 fails); a point-trailer model (L₂ = 0) gives zero off-tracking (K4 fails) |
| **TASK-S6-NEW-e** body attitude | pitch and roll from the path's acceleration: `θ = g_p · a_x`, `φ = g_r · a_y`, closed form first, per-class gradients from a source or a measurement; then a second-order live filter | S6-09, S6-10; the filter S29-05 | **A1** `steady_attitude_is_the_gradient_times_a` (q): ≤ 1e-9; **A2** `the_filter_step_response` (q, after S29): overshoot `exp(−πζ/√(1−ζ²))` within 1 %, settling at the gradient, same bits on 1 and 8 threads; **A3** `tilt_conserves_mass_and_moves_the_centre_by_the_formula` (q): total mass to the bit, sprung centre displacement `= (m_s/m)·h·sin φ` ≤ 1e-9 m; controls: ω off by 10 % fails A2; sprung = whole mass (no unsprung) fails A3's centre |
| **TASK-S6-NEW-f** loading and spread | occupants (0 to n, seat assignment, 68 + luggage or 75 kg driver, de Leva layout), payload (mass fraction, placement by class, UMTRI's 2.03 m centre), fuel fraction, drawn per member with keyed noise; tanker slosh as a live spring-attached body (later) | S6-01, S29-05 | **L1** `member_mass_is_the_sum_of_its_parts` (q): mass to the bit, independent of thread count; **L2** `loading_spreads_are_the_stated_ones` (q): means and standard deviations within 3σ over 10⁴ members; **L3** `tanker_slosh_period` (q, after S29): the pendulum period of §4.5 within 3 % of the integrated live body (controls: payload fixed removes the effect; a wrong density fails L2) |
| **TASK-S6-NEW-g** the vehicle-effects ledger test | the table of §5 as a test in the engine: layout against point mass, centre shifted, roll, passenger, run on the real read | -a, -b, -e | **E1** `vehicle_effects_hold` (`cav-sim`, q/s): the engine's read of each §5 effect within a factor 2 of this note's (to catch an error larger than the quasi-static estimate), the class (MATTERS/AUDIT/LOOK) the same at D = 5, 20, 100; control: a vehicle as a point mass fails the shape rows by ≥ 10× |
| **TASK-S6-NEW-h** the far read of a vehicle member | a vehicle read by its root moments (mass, centre, second, third) beyond the range where the §5 shape effect is under the population's tolerance; the ledger carries the omitted order | S6-01, -a | **F1** `far_vehicle_is_within_its_ledger` (`cav-sim`, q): at the tolerances 1e-4, 1e-6, 1e-8 rad, the error against the leaf-by-leaf read of the same layout ≤ ledger ≤ 1000× error (S6's N5 form); controls: monopole only (second moments dropped) breaks the ledger at 1e-6 for a car inside 100 m; third moments dropped breaks it at 1e-8 |
| **later, vehicle dynamics** (after S7): tyre forces, brakes as torque, contact patches, joints, crashes | S7, S30 | out of this note's scope |

For S6's L2 (the signal-size guide): the row "car 1.5 t at 20 m" is a point-mass row; §5 row 1 shows the
layout changes it by 1.4 mrad (hatchback) to 3 mrad (van) at 20 m, a few per cent of the 44 mrad signal, inside
L2's ×10. The row stands.

### 7.1 Things for the owner or George

- **No measured EV inertia or CG height** was found; §2.6's EV row is a layout with an assumed target.
- **No tractor unit mass, fifth wheel position or trailer axle spacing** was found; the lorry layout is the
  least sourced.
- The 250 µrad shot noise of S6 and the 50 µrad goal in `gradiometer-environment.md` differ by ×5. This note
  uses S6's, as it is the more generous.

## 8. What I could not verify

- **Assumed numbers in `classes.py`**: the Transit's engine (170 kg), gearbox (60) and tank; the bus's
  battery positions, passenger layout; the rigid lorry's engine (550 kg), box body (2500 kg) and fuel level;
  the tractor's 7500 kg, 6×2 layout and fifth-wheel 0.3 m ahead of the drive axle; the trailer's axle spacing
  (1.31 m) and kingpin-to-axle distance (9.5 m); the motorbike's engine (62 kg) and frame (38 kg); the
  front fraction and CG height targets of the saloon, SUV and EV; ground clearance (0.15 m) and all body
  overhangs; the petrol density; every bounce amplitude and tilt angle in §5.
- **Primary sources not opened** (abstracts or search summaries only): SAE 950135, SAE 840561, SAE 930897,
  SAE 881767, SAE 900760, Gillespie, Milliken, Wong, Rajamani chapter 2, Altafini 2003, Pacejka, Ibrahim 2005,
  NASA SP-106, Moore et al. 2009, de Leva's own tables, Winter, Cossalter, the Treiber and Kesting trucks'
  parameters, the Krauss equations, AASHTO's table, EN 13816, the UMTRI heavy-truck inertia reports
  (the download site was blocked), Rao et al. 2013.
- **Not found**: roll and pitch gradients per class; maximum articulation angle; tyre masses of 205/55 R16,
  225/45 R17 and 315/80 R22.5 (two listings, 76 and 79 kg, disagree); lorry cab, frame and gearbox masses; an
  EV CG height; a seated adult's centre height above the H-point (ISO 2416 gives its position 50 to 100 mm in
  front of the seat reference point only); outline measurements beyond length, width, height, wheelbase and
  track; a primary source for the UK 4.95 m height limit.
- **The Chrono inertias look wrong** for roll (CityBus Ixx = Iyy; the MAN trucks' roll very low): they are
  cited as numbers read, not as truth.
- **The estimates of §5** are quasi-static point-cell sums, not runs of the real flight integral. The voxel
  wheel check used point cells, not the cube kernel.
- Allen et al. print inertia without a stated unit in the text read; slug·ft² is inferred from a check.

## 9. Further questions (not chased)

- The octupole of a car and a lorry: at what range does mass plus inertia tensor suffice at 1e-6 and 1e-8?
- A measured roll gradient and bounce for each class (a published roll-test set, or a one-off measurement).
- Car-following: an IDM queue per lane as a compile-time pass (deterministic, fixed step), against junction
  events only.
- Wheel texture and spoke asymmetry for the look; tyre deformation (S28).
- A mesh import (S19) once its licence-clean candidates exist; DrivAer's terms if TUM replies.
- Vehicles on terrain with gradient and camber: attitude from the heightfield through S25-13's ray query.

## Reproducing

`cd docs/research/vehicles && python -I vehicle_sizes.py > vehicle_sizes.out.txt` (Python 3.10 or later,
numpy and scipy; about a minute). `classes.py` has the part layouts and the fit (`fit`), `model.py` the sum of
parts and the reading (`exact_properties`, `reading`).
