# Frame dragging and Lense-Thirring precession

## In plain language

**Frame dragging.** A spinning mass drags the surrounding spacetime a little way round with it. Drop something with no sideways motion toward a spinning black hole, and as it falls it starts circling in the direction of the spin. Close enough (inside the ergoregion) nothing can avoid going round.

**What precesses.** Take an orbit that is tilted relative to the hole's equator. Picture it as a tilted hoop. Without spin, the hoop keeps its orientation. With spin, the hoop's *plane* slowly swivels around the spin axis, like the axis of a tilted spinning top sweeping a cone. The tilt angle stays the same (for a single free orbit); the direction toward which it is tilted rotates, in the same sense as the hole's spin. This is Lense-Thirring (nodal) precession. "Nodes" are the two points where the orbit crosses the equator, and they are what moves.

**Why.** A tilted orbit has two rhythms: going round in azimuth and bobbing up and down through the equator. In Newtonian gravity around a sphere the two are equal, so the orbit closes in the same plane. Spin makes the azimuthal rhythm slightly faster than the vertical one. Each up-down cycle therefore ends a bit further round in `φ`.

**How fast.** It depends very steeply on distance: far away, roughly as `1/r³`. Close to a fast-spinning hole a precession takes only a few orbits; far out it takes a very large number.

## Single orbit: equations

For a nearly circular, slightly tilted, prograde orbit at radius `r` (`M = 1`):

```
Ω_φ = 1 / (r^{3/2} + a)                                   azimuthal frequency
Ω_θ = Ω_φ sqrt(1 − 4a/r^{3/2} + 3a²/r²)                   vertical frequency
Ω_nodal = Ω_φ − Ω_θ                                       precession of the orbit's plane
Ω_nodal → 2a/r³   when r is large                         (the weak-field Lense-Thirring rate)
```

All are per unit coordinate time. The formula for `Ω_θ` was checked for these pages by integrating a slightly tilted timelike geodesic with the equations of [`pilot.hpp`](../../code/core/include/bhs/pilot.hpp) (re-implemented in Python) and counting equator crossings: at `a = 0.9375` and `r = 2.8, 6, 13, 45` it matched to better than 1 part in 10⁵. It was also checked analytically in the small-tilt limit: for the circular orbit's `E` and `L`, the polar Mino frequency `sqrt(L² + a² (1 − E²))` divided by `dt/dλ` reproduces `Ω_θ` to rounding (and `(dφ/dλ)/(dt/dλ)` reproduces `Ω_φ`) at 16 combinations of `a` and `r`.

The simple `2a/r³` rule is **not** accurate near the hole:

| r (M), a = 0.9375 | exact `Ω_nodal` (deg per M) | `2a/r³` (deg per M) | ratio weak / exact | exact precession period (M) | orbital period (M) |
|---|---|---|---|---|---|
| 2.8 | 2.73 | 4.89 | 1.79 | 132 | 35.3 |
| 6 | 0.350 | 0.497 | 1.42 | 1028 | 98.2 |
| 13 | 0.0392 | 0.0489 | 1.25 | 9176 | 300 |
| 45 | 0.001055 | 0.001179 | 1.12 | 341223 | 1903 |

To convert to seconds multiply `M` by `t_g` ([table](01-conventions-and-units.md#conversion-table)). At 4.297e6 solar masses the exact period at `r = 6` is about 6.0 hours.

This is different from **periapsis advance** (the ellipse turning within its plane), which also happens without spin.

## A thick torus: why it need not follow the local rate

If each ring of a gas disk precessed at its own rate, inner rings would lap outer ones again and again and the disk would be wound into a mess. Gas rings are not independent: pressure connects them. In nearly Keplerian disks the standard order-of-magnitude criterion compares the disk's thickness `H/r` with the viscosity parameter `α`:

- `H/r > α` (thick): warps travel as waves. If a pressure wave can cross the disk faster than it precesses, the body can respond **as one**, with a single precession rate set by the torque summed over the whole disk.
- `H/r < α` (thin): warps diffuse. The inner disk can align with the hole's equator (the **Bardeen-Petterson** effect), or a strongly tilted thin disk can tear into separate rings.

Fragile et al. (2007) simulated a thick disk (`H/r ≈ 0.2`, `a = 0.9`, 15° tilt) in GRMHD. They report that the main body stayed tilted, with no large-scale Bardeen-Petterson alignment, and precessed as one structure. They explain this by the sound-crossing time being short compared with the precession time. Their period was extrapolated from a linear fit, because it was longer than the simulation, and they stress that it depends strongly on the disk's size. Liska et al. (2019, H-AMR paper) show tearing for a thin, strongly tilted disk.

For a rigidly precessing body the rate is set by the total torque divided by the total angular momentum (Fragile et al. 2007 compare their period with such an estimate, their eq. 43), so it is, loosely, a weighted average of the local rates. It is **not** the single-orbit rate at any particular, physically special radius.

## Our measurement, and what it supports

One run of our own: AthenaK, SANE setup, `a = 0.9375`, initial tilt 15°, double precision, to `t = 10⁴ M` ([note 43](../physics/43-sane-hotspot-ir.md)). For radial shells, the density-weighted direction of the gas angular momentum was computed every 500 M. For `t ≥ 2000 M`, linear fits of the tilt azimuth gave, from the inner to the outer shell:

`+0.0247, +0.0244, +0.0254, +0.0253, +0.0241 deg/M` (shells 2-4, 4-8, 8-16, 16-32, 32-64 M)

with a quoted period of about 14500 M (about 3.5 days for Sgr A*; 3.6 days if computed from 0.0247 deg/M).

**Supported by what was measured:**
- The tilt direction rotates in the sense of the spin.
- Over the fitted interval, shells spanning 2 to 64 M rotate at nearly the same rate, although single-orbit rates across that range differ by orders of magnitude. The data therefore do not look like independent test orbits. (For these pages, a coarser fit to the five rows the note prints from `t = 2000` to `10000` gave 0.0236-0.0255 deg/M.)
- This behaviour is what one expects of a thick torus precessing as a body.

**Not supported, or needing care:**
- **The period is extrapolated.** From 2000 to 10000 M, 0.0247 deg/M is about 200°, a bit more than half a turn. No full period was observed.
- **Not strictly "solid".** The shells share a rate but are not aligned: at `t = 10⁴ M` their tilt azimuths differ by about 100° from inner to outer (a persistent warp/twist). "Common precession rate" is safer than "solid body". During the first 2000 M the shells rotated differently.
- **The tilt angle changes.** Above 8 M it falls from about 15° at the start to about 4-8° at `t = 10⁴ M`; inside 8 M it is 12-21° from `t = 2000 M` on in the printed rows. The cause is unknown.
- **Approximate method.** The angular momentum treated the spherical Kerr-Schild velocity components as orthonormal (the note estimates a few degrees of error at most; that estimate was not tested here). The analysis script was not kept, so the table cannot currently be regenerated from the repository.
- One run, one tilt, one spin, no resolution study. The run's MRI is under-resolved by the usual criteria for its untilted SANE sibling ([note 45](../physics/45-grmhd-diagnostics-and-james2015.md)). Neither `α` nor the wave-crossing time was measured, so the explanation by wave communication is taken from the literature, not shown by our data.
- **No special radius.** A single free orbit with 0.0247 deg/M would sit at `r ≈ 15.3` (exact formula) or `r ≈ 16.3` (`2a/r³`). This is only an order-of-magnitude comparison. An earlier version of note 43 gave `r ≈ 13` and a wrong inner rate; the note was corrected on 2026-11-27. Between 2.8 and 45 M, single-orbit rates differ by more than three orders of magnitude.

**In videos:** slow playback shows only a tiny fraction of a period. A clip covering 40 M of disk time (20 s at 2 M per second) contains about 1° of precession at the measured rate.

## Test particles

The debris particles follow Kerr geodesics, integrated numerically ([observers](07-observers-and-flight.md#test-particles-debris)), so in the star cluster and the (slightly tilted) ring each inclined orbit precesses at its own rate, as free orbits should. The generated tidal stream is **equatorial**: it shows periapsis advance but has no tilted plane to precess. There is no pressure to hold the particles together: they show the opposite limit from the thick torus. Eccentric orbits are not "nearly circular", so the table above does not apply to them directly.

## In this project

- Frame dragging in the camera: `ω` in `init_from_zamo`, [`kerr.hpp`](../../code/core/include/bhs/kerr.hpp)
- Free orbits: [`pilot.hpp`](../../code/core/include/bhs/pilot.hpp), [`debris.hpp`](../../code/core/include/bhs/debris.hpp); the path preview in flight mode, [`orbit_preview.hpp`](../../code/core/include/bhs/orbit_preview.hpp)
- Tests: [`test_pilot.cpp`](../../code/core/tests/test_pilot.cpp) (conserved quantities), [`test_debris.cpp`](../../code/core/tests/test_debris.cpp) (Schwarzschild periapsis advance). No test in the repository checks the nodal precession rate.
- Tilted run and clip: [note 43](../physics/43-sane-hotspot-ir.md), [`lt_precession_clip.sh`](../../code/tools/timelapse/lt_precession_clip.sh), horizon fluxes in [`grmhd_diagnostics.py`](../../code/tools/grmhd_diagnostics.py) (it does not compute the tilt)

## References

- Lense & Thirring 1918, Physikalische Zeitschrift 19, 156. **[exists]** (original not read)
- Merloni, Vietri, Stella & Bini 1999, *On gravitomagnetic precession around black holes*, arXiv:astro-ph/9811198: prints the azimuthal, vertical and radial frequencies (eqs. 6-8), citing earlier work for them, and identifies azimuthal minus vertical as the nodal precession frequency. **[part]**
- Bardeen & Petterson 1975, ApJ 195, L65. **[exists]**; the description above relies on how later papers summarise it.
- Fragile, Blaes, Anninos & Salmonson 2007, ApJ 668, 417, arXiv:0706.4303. **[part]** (arXiv v1: abstract, introduction, tilt, precession and discussion sections). The abstract says "global precession of the main disk body" and does not use the words "solid body"; the text compares the period with a solid-body estimate.
- Nelson & Papaloizou, *Hydrodynamic simulations of propagating warps and bending waves in accretion discs*, arXiv:astro-ph/9907076 (introduction: diffusive versus wave-like warps, summarising Papaloizou & Pringle 1983 and Papaloizou & Lin 1995). **[part]**
- Liska et al., *H-AMR*, arXiv:1912.10192. **[read]**: [note](../literature/liska-2019-h-amr.md)
- Liska et al. 2018, MNRAS Letters 474, L81, arXiv:1707.06619 (precessing tilted disks and jets). **[abstract]**

## Limits / open questions

- Does the common rate persist for a full period, at higher resolution, and with another torus size? Unknown.
- A regenerable tilt analysis (proper angular momentum with the metric, script in the repository) is the obvious missing piece.
