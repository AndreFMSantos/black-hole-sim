---
title: Level B: SANE against ipole, a GRMHD hot spot, and the IR band
created: 2026-11-19
tags: [black-hole-sim, physics, grmhd, sane, ipole]
---

# Level B: SANE checked against ipole, a hot spot in GRMHD mode, the IR band

Plan: plan-realistic-disk-and-render-resolution. Earlier comparisons (MAD): [41-ipole-comparison](41-ipole-comparison.md).

## 1. ipole on a SANE snapshot (Illinois v3, a = +0.94, frame 5500, γ = 1.333333, i = 17°, 230 GHz, σ_cut = 1, 160², double)
`code/tools/ipole/run_compare.sh` now takes `FLUX`, `SPIN`, `FRAME`, `MUNIT`, `ELECTRONS` (reproducible; the SANE `.bgm` is `tools/convert_grmhd.py` of the fetched `.h5`). M_unit calibrated with our `--fit-ne0` to 0.5 Jy, then the SAME M_unit in ipole.

| electrons | M_unit | ipole | ours | flux | L1 (after scaling) | median ratio, pixels > 10 % of peak |
|---|---|---|---|---|---|---|
| T_p/T_e = 3 (constant) | 7.494e26 g | 0.5058 Jy | 0.4995 Jy | −1.2 % | 5.2 % | 1.019 |
| R_high = 20 (EHT) | 5.868e27 g | 0.5299 Jy | 0.4993 Jy | −5.8 % | 8.4 % | 1.073 |

The R_high offset has the same size and sign as on MAD (−5.8 % at a = +0.94, −8.4 % at a = 0): the interpolation order (ipole interpolates Θ_e, we interpolate ρ, Θ_i, |b| and β and compute Θ_e after; shown in note 41). The constant-ratio case, which has no such difference, agrees to 1.2 %: the SANE field geometry, the KS reader and the transfer are right on a second flux type. Ring diameter of ours on this snapshot: 37.8 µas (M87 scale) in both electron models.

## 2. Hot spot in GRMHD mode
`--spot r,phi_deg,size,amp [--time T]` (the thin-disk option) now also works with `--disk-model grmhd`: a Gaussian density bump n_e → n_e (1 + amp G) orbiting at the Keplerian rate of r (phase at the disk time `--time`; Θ_e and B unchanged: a clump of extra electrons, the usual model of Sgr A* flares). Test `tests/grmhd_spot.py` (ctest `v4_0_grmhd_spot`, own MAD dump): flux 0.6197 Jy without the spot, 0.6278 with it at t = 0, 0.6278 after one period 2π(r^1.5 + a) = 148.06 M (identical), 0.6320 after half a period (Doppler beaming differs).

## 3. IR band (Sgr A* scale)
SANE snapshot above on the Sgr A* scale (M = 4.3e6 M☉, 8178 pc, R_high = 20, M_unit fitted to 2.4 Jy at 230 GHz = 6.611e19 g, ring 53.5 µas): 

| ν | flux |
|---|---|
| 230 GHz | 2.401 Jy |
| 30 THz (10 µm) | 0.23 mJy |
| 136 THz (2.2 µm, K) | 0.97 µJy |
| 300 THz (1 µm) | 0.021 µJy |

The observed quiescent near-IR flux of Sgr A* is of order a mJy: **the purely thermal model underpredicts it by about three orders of magnitude**, as published thermal GRMHD models do; the IR needs a non-thermal electron tail (κ distribution), which we do not have. The IR images work (`--nu-ghz 1.36e5`) as a view of where the hottest electrons are, but their flux must not be read as a prediction.

## 4. Own SANE run (AthenaK, stock `gr_fm_torus_sane_8_4`, 16³ blocks, a = 0.9375, γ = 4/3, double)
1.2 M cells, dt = 0.0375 M, 8.4 Mzcps double (42 Mzcps float: not used, the freeze patch was only validated for MAD, Φ at the horizon was 8–15× off). 10⁴ M = 266 667 cycles ≈ 10.9 h. Started 2026-11-19 13:50 in `data/athenak/run_sane/` (dumps every 20 M, restarts every 500 M, history every 10 M); finishes about 00:45 on 2026-11-20 (`T10k.done`). Next: convert the dumps (`convert_athenak.py`), check Φ and ṁ (SANE: Φ/√ṁ well below the MAD saturation), calibrate M_unit with R_high, add a "Sgr A* SANE" scenario, optionally a tilted run (`tilt_angle`).

## Own SANE run, result (2026-11-20)

Finished with rc = 0 at 01:47 on 2026-11-20 (1001 history lines, 0 NaN rows, 501 dumps, 23 GB). Window means of the history file (`torus.user.hst`, columns mdot_1.3 and phi_1.3, code units, as written by AthenaK; I did not check its normalisation of Φ, so only the ratio between runs and the order of magnitude matter):

| t (M) | ṁ(1.3 M) | Φ(1.3 M) | Φ/√ṁ |
|---|---|---|---|
| 0–1000 | 7.7e-2 | 0.27 | 0.99 |
| 1000–2000 | 1.8e-1 | 0.74 | 1.73 |
| 2000–4000 | 9.4e-2 | 0.75 | 2.46 |
| 4000–6000 | 8.6e-2 | 0.64 | 2.17 |
| 6000–8000 | 1.1e-1 | 0.55 | 1.67 |
| 8000–10000 | 1.1e-1 | 0.55 | 1.68 |

Φ/√ṁ stays at about 1.7–2.5 and settles at 1.7 for the last 4000 M: no flux saturation, as a SANE should be (a MAD saturates at an order of magnitude more; I have no MAD history of the same normalisation here to quote the ratio). One dump (t = 8000) converted with `convert_athenak.py` to `data/bgm/SANE_own_a+0.94_t8000.bgm` (192×128×128, invariants u·u+1 and b̂·u at 1e-14). Not yet rendered (GPU busy with the tilted run).

The tilted run (15°) was at t = 4537 with 0 NaN rows and the same Φ/√ṁ range (2.0–2.3 over 2000–6000 M).

Next (GPU): render the SANE dump, calibrate M_unit with R_high, "Sgr A* SANE" scenario.

### Own SANE dump rendered and calibrated (2026-11-20, GPU free again)

Full serial ctest first: 40/40 passed (247 s). Then the converted dump t = 8000 at Sgr A* scale (M = 4.3e6 Msun, d = 8178 pc, 230 GHz, i = 17°, R_high = 20, σ-cut 1, 160×160, double):

| M_unit (g) | total flux |
|---|---|
| 1.0e19 | 0.0171 Jy |
| 1.0e20 | 1.484 Jy |
| 1.2813e20 | 2.091 Jy |
| 1.41486e20 | 2.362 Jy |
| **1.43335e20** | **2.399 Jy** (target 2.4 Jy) |

(the flux goes as M_unit^~1.4 near the target, ^1.94 at low M_unit, so the fit is a secant.) Image: shadow, photon ring and a Doppler-brightened side, as expected for i = 17° and a = 0.9375; at 1.2813e20 the ring is 10.3 M (53.5 µas) across. One frame only: a single snapshot is not a time average, so the calibration is for this dump.

### Tilted run (15°) finished and checked (2026-11-20)

rc = 0 at 13:52, 501 dumps. Orientation of the gas angular momentum, density-weighted per radial shell, from the converted bgm (L = r × v with the spherical KS components of u treated as orthonormal: an approximation, good to a few degrees at most; script in the session scratch, not kept). Angle from the BH spin axis:

| r (M) | SANE untilted, t = 8000 | tilted run, t = 10000 |
|---|---|---|
| 2–4 | 0.4° | 12.0° |
| 4–8 | 0.7° | 12.9° |
| 8–16 | 0.2° | 7.5° |
| 16–32 | 0.1° | 4.9° |
| 32–64 | 0.5° | 4.4° |

So the torus is tilted (the untilted control stays at < 1°), and by t = 10⁴ M it is **warped**: the tilt direction rotates with radius (azimuth −27° at r = 2–4 to −124° at r = 32–64, a twist of about 100°) and the outer tilt has dropped from 15° to 4–8°. I did not expect the inner part to keep the larger tilt (Bardeen–Petterson would align the inner part first); I do not interpret it further from one snapshot and an approximate L. Rendered at the SANE calibration (M_unit = 1.43335e20 g, i = 17°): total flux 1.39 Jy at φ = 0° and 1.544 Jy at φ = 90°, against 2.399 Jy for the untilted dump: the flux depends on the azimuth of the observer, which is the tilt signature. Still to do: a time series of the tilt (every 500 M) to see the precession, and the Lense–Thirring video.

### Tilt time series of the tilted run (2026-11-20)

21 dumps, one every 500 M (convert, density-weighted angular momentum per radial shell, same approximation as above; the dumps were converted one at a time and deleted). Angle from the BH spin axis / azimuth of the tilt direction:

| t (M) | r 2–4 | r 4–8 | r 8–16 | r 16–32 | r 32–64 |
|---|---|---|---|---|---|
| 0 | 11.4° / −129° | 15.1° / 10° | 15.3° / 5° | 15.5° / 3° | 15.4° / 2° |
| 2000 | 15.9° / 134° | 15.7° / 89° | 14.2° / 55° | 12.2° / 49° | 11.8° / 53° |
| 4000 | 21.4° / 156° | 20.6° / 116° | 13.6° / 96° | 10.0° / 93° | 7.9° / 81° |
| 6000 | 19.2° / −175° | 18.5° / 152° | 11.7° / 143° | 8.7° / 140° | 8.1° / 141° |
| 8000 | 18.0° / −103° | 16.6° / −143° | 10.2° / −161° | 7.2° / −168° | 7.0° / −173° |
| 10000 | 12.0° / −27° | 12.9° / −79° | 7.5° / −101° | 4.9° / −109° | 4.4° / −124° |

(full table of 21 rows in the session; the shell r 2–4 at t = 0 is atmosphere, so its first row is noise.)

- The tilt direction **precesses**, and **at the same rate at every radius** (linear fit of the unwrapped azimuth for t ≥ 2000 M): +0.0247, +0.0244, +0.0254, +0.0253, +0.0241 deg/M from the innermost to the outermost shell, a period of about **14 500 M** (about 3.5 days at Sgr A* scale: 14 500 × 21.16 s). That is a common precession rate, as expected for a thick torus precessing as a body, not the differential local Lense–Thirring rate (2a/r³ would be 4.9 deg/M at r = 2.8 and 0.0012 deg/M at r = 45, over three orders of magnitude apart). A single free orbit with the measured 0.0247 deg/M sits at r ≈ 15.3 (exact nodal frequency; r ≈ 16.3 with 2a/r³); this equivalent radius is only an order-of-magnitude comparison.
- **Correction (2026-11-27).** An earlier text said the measured rate matched 2a/r³ at r ≈ 13 (at r = 13 that expression is 0.049 deg/M, twice the measurement) and quoted 4.7 deg/M at r = 2.8 (that is a = 0.9; the run has a = 0.9375, and the exact single-orbit rate there is 2.73 deg/M). Also read the result with these limits: the period is extrapolated from about 200° of rotation between 2000 and 10 000 M (no full turn was simulated), and "solid body" would be too strong, since a twist of about 100° between inner and outer shells remains.
- The tilt angle **decreases** with time at r > 8 M (15° → 5°) and stays 12–21° inside r < 8 M, so the early "warp" of the 10⁴ M snapshot is mostly this: the inner part keeps its tilt, the outer part loses it. I do not know yet whether that is physical (alignment/torque by the MAD-like inflow, magnetic stress) or the torus spreading; one run, no resolution study.
- Consequence for rendering: a time-dependent view needs the azimuth of the observer relative to the precessing torus; the flux seen at i = 17° changes with phase (1.39 vs 1.544 Jy at φ = 0° and 90° at t = 10⁴ M).

Next: the Lense–Thirring video (render the 21 dumps from a fixed camera and show the precession), only if it adds something to the series beyond this table.
