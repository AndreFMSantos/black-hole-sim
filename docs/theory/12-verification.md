# Verification

## What an oracle is here

An **oracle** is a source of the right answer that does not come from the code under test. Strength varies:

| Kind | Example | What agreement shows | What it does not show |
|---|---|---|---|
| exact identity or conservation law | `∫4πrEF dr = 1 − E_isco` | the computation is consistent with the law | that the model describes nature |
| closed form for a special case | `b_c = √27` | correct in that case | other cases |
| independent method | analytic Kerr rays against GPU integration | two different numerics solve the same equations alike | that the equations or constants shared by both are right |
| independent code | ipole | agreement of two implementations on the same data and model | that the electron model or simulation is right |
| published number | shadow diameters | consistency within the stated tolerance | more than that quantity |
| same algorithm on CPU and GPU | `--selftest` against `kerr::trace` | a port that agrees on the tested rays | correctness of the algorithm |
| golden image | `golden.py` | nothing changed | that it was right to begin with |

"Passes its tests" and "is physically true" are different statements. A third one is what an assertion really enforces: see [the tolerance trap](#a-tolerance-trap-in-the-c-tests).

## Claims and what they are checked against

Test names refer to files in [`code/core/tests`](../../code/core/tests/) (CPU) and [`code/tests`](../../code/tests/) or the app's `--selftest` (GPU). CTest registration is in [the app's CMake file](../../code/apps/v4_0-metric-api/CMakeLists.txt) and [core](../../code/core/CMakeLists.txt). Some tests are registered only when data, sky maps or tools are present, and others skip.

Tolerances below are those the assertions enforce, not the errors measured in the notes.

| Claim | Checked against | Where | Kind |
|---|---|---|---|
| Schwarzschild paths (2D CPU tracer) | `b_c = √27`; step convergence; weak-deflection series (0.2 %) | [`test_schwarzschild.cpp`](../../code/core/tests/test_schwarzschild.cpp) | closed form |
| Kerr limits and orbits (CPU) | special values; ISCO as energy minimum; photon orbit as double root; null condition; shadow edges at `a = 0.9`; `a = 0` against Schwarzschild | [`test_kerr.cpp`](../../code/core/tests/test_kerr.cpp) | closed form, independent |
| Kerr rays (CPU) | analytic geodesics against `kerr::trace`; the analytic polar motion and disk crossings against long-double RK4 (the tightest bounds need a `long double` wider than `double`). Part of the comparison with `kerr::trace` leaves near-meridional rays to other cases | [`test_kerr_analytic.cpp`](../../code/core/tests/test_kerr_analytic.cpp) | independent method |
| Kerr rays (GPU double and float) | analytic oracle, ray by ray, 4 scenes: sky direction and disk radius. Double: same outcomes, maximum error below 1e-8. Float: at most 0.05 % different outcomes, 99th percentile below 4e-4. Disk azimuth is compared only in section 4 of the literature file (one scene, double) | [`oracle_rays.py`](../../code/tests/oracle_rays.py) | independent method |
| GPU port of the tracer | `--selftest` at tolerance 1e-10, `a` = 0, 0.9, 0.998: at most 0.5 % different outcomes, 99th-percentile differences at most 1e-6 (disk radius 5e-6 on Metal) | [app `main.cpp`](../../code/apps/v4_0-metric-api/main.cpp) (`selftest`) | same algorithm |
| Kerr-Newman and de Sitter geodesics | Reissner-Nordström shadow and ISCO and de Sitter relations against sweeps and radial integration; GPU against the CPU tracer; GPU de Sitter shadow against the closed form (2e-5) | [`test_kerr_newman.cpp`](../../code/core/tests/test_kerr_newman.cpp), `--selftest` | closed form, same algorithm |
| escape tail, DOP853, step control | integrations with tighter settings | [`escape_tail.py`](../../code/tests/escape_tail.py), [`dop853.py`](../../code/tests/dop853.py), [`step_control.py`](../../code/tests/step_control.py) | self-consistency, two integrators |
| photon rings | crossing counts on each side of the computed ring boundaries; ratios of successive ring offsets against the Lyapunov prediction (2 % for `a = 0`, 3 % for Kerr; equatorial rays only). A tighter, window test for `a = 0` is in the literature file | [`test_rings.cpp`](../../code/core/tests/test_rings.cpp), [`test_kerr_rings.cpp`](../../code/core/tests/test_kerr_rings.cpp) | analytic limit |
| Novikov-Thorne flux | energy balance (1e-5); `a = 0` orbit formulas; zero flux at the ISCO; Newtonian limit (within 0.1 % at `r = 1e7`, with the deviation falling as `r^-1/2`) | [`test_nt.cpp`](../../code/core/tests/test_nt.cpp) | conservation |
| Kerr-Newman disk | orbit quantities and ISCO in the Kerr and Reissner-Nordström limits; `E`, `L` against Pugliese et al. (the test corrects one term of the printed eq. 28, which its comment calls a typo; not re-checked against the paper here); energy balance; the flux in the Kerr limit (2e-6) | [`test_nt_kn.cpp`](../../code/core/tests/test_nt_kn.cpp) | limits, published formula, conservation |
| observer boosts | special-relativity identities; circular and infall speeds in known cases | [`test_boost.cpp`](../../code/core/tests/test_boost.cpp) | closed form |
| ship and particles | conserved quantities, circular rate, radial fall, thrust in the flat limit; periapsis advance against the exact Schwarzschild (Darwin) integral (0.3 %; the weak-field `6π/p` is 5 % lower for that orbit) | [`test_pilot.cpp`](../../code/core/tests/test_pilot.cpp), [`test_debris.cpp`](../../code/core/tests/test_debris.cpp) | closed form |
| wormhole rays and travel | independent quadrature and turning point (Ellis only); conservation (both shapes); critical throat angle (both shapes; 0.2 % in `sin α`) | [`test_wormhole.cpp`](../../code/core/tests/test_wormhole.cpp), [`test_wormhole_orbit.cpp`](../../code/core/tests/test_wormhole_orbit.cpp) | independent, conservation |
| layer transfer | analytic slab solution, thin limit included | [`test_volume.cpp`](../../code/core/tests/test_volume.cpp) | closed form |
| torus | relativistic hydrostatic equilibrium by finite differences (one torus, `a = 0.9`) | [`test_torus.cpp`](../../code/core/tests/test_torus.cpp) | independent identity |
| synchrotron | Dexter fit against its defining integral (1 %, `x` = 0.1 to 30); total power, integrating the emissivity itself, against the exact ultra-relativistic result (1 %); linear scaling and Kirchhoff's law (1e-12); Leung fit against its own limit and within a factor 2 of the Dexter fit; brightness temperature | [`test_synchrotron.cpp`](../../code/core/tests/test_synchrotron.cpp) | independent, published formula |
| GRMHD reader | grid map against reference values from the project's numpy converter; inverse metric; file round trip. With data present, `--selftest`: invariants, null condition, and a synthetic `a = 0` torus written by Python and rendered both ways (total within 1 %, per-ray median within 2 %, 95th percentile within 10 %). The GPU part is skipped without a snapshot, the torus part also without the synthetic file | [`test_grmhd.cpp`](../../code/core/tests/test_grmhd.cpp), [`make_torus_dump.py`](../../code/tools/make_torus_dump.py), `--selftest` | independent code path (emissivity shared) |
| GRMHD images | ipole. The unpolarised comparison script prints numbers and has no pass limit. The automated one is the polarised test below, registered only when ipole and data are present | [`tools/ipole`](../../code/tools/ipole/), notes [41](../physics/41-ipole-comparison.md), [43](../physics/43-sane-hotspot-ir.md) | independent code |
| polarisation | Walker-Penrose transport against Christoffel-symbol parallel transport; the transfer step against RK4; physical bounds and thermal saturation of the coefficients. Against ipole: Stokes I flux within 15 % plus limits on polarisation fractions, β₂ and pixel correlations, on one or two snapshots. `j` and `α` agree with the scalar synchrotron code (1e-12). Faraday coefficients against ipole's functions at twelve points (1e-6). Until 2026-11-27 the two Faraday fits were swapped and the earlier checks did not catch it ([details](09-radiative-transfer-and-grmhd.md#polarisation)) | [`test_polarized_rt.cpp`](../../code/core/tests/test_polarized_rt.cpp), [`polarized_ipole.py`](../../code/tests/polarized_ipole.py) | independent |
| lamppost | constants near the axis; Schwarzschild orbit quadrature; shape in the flat-space limit (ratio constant within 3 %, far slope `−3 ± 0.08`; no absolute normalisation); photon-number conservation to a few per cent (internal consistency); GPU table against the CPU table, and the plunging-gas `g` on the GPU against a second derivation | [`test_lamppost.cpp`](../../code/core/tests/test_lamppost.cpp), `--selftest` | limits, conservation (energy weighting less directly tested, [note 39](../physics/39-lamppost-corona.md)) |
| spherical inflow, jet walls | central intensity against host quadrature, shadow edge at `√27`, luminosity `19/60`; ring at `√27`, symmetry, jet centreline independent of spin; float against double | `--selftest`; notes [31](../physics/31-spherical-inflow.md), [35](../physics/35-jet-walls-dual-cone.md) | published, independent quadrature |
| RIAF | at `a = 0`: density, temperature, field and emitter energy against the model's own formulas; float against double; no emission outside the model | `--selftest` | implementation only; **no independent check of images or flux** |
| animation | continuity, no common renewal, contrast, wind-up (turbulence and hot spot: rigid rotation on each ring, periodicity) | [`test_shear.cpp`](../../code/core/tests/test_shear.cpp), [`test_turbulence.cpp`](../../code/core/tests/test_turbulence.cpp), [`disk_filaments_anim.py`](../../code/tests/disk_filaments_anim.py), [`disk_windup.py`](../../code/tests/disk_windup.py) | design properties, no physics |
| cosmetic effects | each effect changes the image in the expected qualitative way; polish effects at zero leave it identical | `--selftest` | no physical claim |
| selected disk scenes | regression against stored images ([`golden.py`](../../code/tests/golden/golden.py): identical pixels, with stated exceptions for float rounding). Its cases include layer turbulence with a hot spot, but not the disk texture, filaments, arms, rings or post-processing effects | `golden.py` | no physical claim |
| tilted-torus precession | no test | [note 43](../physics/43-sane-hotspot-ir.md) | **one simulation run, no test, analysis script not kept** |

## A tolerance trap in the C++ tests

The tests use doctest 2.4.11. In it, `CHECK(a == Approx(b).epsilon(e))` passes when `|a − b| < e · (1 + max(|a|, |b|))`, because the default scale is 1. For values much smaller than 1 this is an **absolute** tolerance `e`, not a relative one. Writing these pages exposed assertions that could not fail (synchrotron power in cgs units, about 1e-8, compared "within 1 %"; the far-field thin-disk flux, about 1e-16, "within 0.2 %") and others that were far looser than their code suggested.

**Fixed on 2026-11-27.** To find them all, the core suite was run with a modified copy of doctest that rejects every comparison whose expected value is below 0.1. Where a relative tolerance was meant, the assertion now says `.scale(0)`; exact zeros use an explicit `<=`; quantities that live in [0, 1], where an absolute bound is the right one, state it. Almost every assertion then passed with its nominal tolerance. Three needed more than a tighter margin:

- **Periapsis advance.** The reference was the weak-field `6π/p`, 5.3 % below the exact value for the test orbit (0.2180 rad). The test now compares with the exact Darwin integral.
- **Thin-disk far field.** The relativistic correction falls only as `r^-1/2` (−0.48 % at `r = 1e5`), so the old radius could not meet 0.2 %. The test now checks the value at `r = 1e7` and the rate of approach.
- **Total synchrotron power.** The test rebuilt the power from the fit and constants without calling the emissivity function, so nothing fixed that function's absolute normalisation. It now integrates the function itself over frequency and solid angle (ratio to the exact result 0.997).

**Check that the new assertions can fail:** six deliberate errors were put into a copy of the headers (emissivity scaled by 1.2; emissivity not linear in density; absorption scaled by 1.5; a changed fit constant; thin-disk flux scaled by 1.004; polarised `j_I` scaled by 1.01) and the old and new versions of the synchrotron, thin-disk and polarisation tests were run against each. The old tests missed four of the six completely; the new ones caught all six. This was a one-off check, not part of the test suite.

**When adding a test:** for any quantity that is not of order 1, write `.scale(0)`.

## What the "literature" tests do and do not check

[`literature_oracles.py`](../../code/tests/literature_oracles.py) has useful checks, but its section titles can suggest more than it tests. It uses explicit comparisons, so the tolerance trap above does not apply to it.

| Section | What it actually asserts | Not asserted |
|---|---|---|
| Johnson et al. 2020 | shadow extents at `a = 0.94`, 17° within 1.5 % of 9.837 and 9.737 (the values in the paper's Fig. 7 caption); their fractional difference between 0.3 % and 2.5 % (paper: 1.02 %) | agreement below the sampling: one grid cell is about 1.1 % of the diameter, as large as the asymmetry |
| Luminet 1979 | `b_c` from the captured area within 0.5 %; second-to-first ring width ratio in [0.035, 0.052] (`e^{−π} ≈ 0.0432`) for the oracle, double and df64-mixed, whose differences from the oracle are also bounded (float: first width and outcomes only) | Luminet's redshift formula |
| "James et al. 2015 Fig. 12" | at `a = 0.999`, `r = 2.6`: for the ZAMO (`--observer static`) the captured rays are more than half of a 140° image; for the orbiting observer the fraction is smaller and the dark area is shifted; at most 2 unfinished rays per image | the paper's velocities (−0.546 c, −0.813 c), its static camera, its blueshift formula (A.16). The paper's "somewhat more than half the sky" is said of its static camera (at rest in Boyer-Lindquist coordinates, panel c), not of the ZAMO (panel b). A fraction of image pixels is also not a fraction of the sky |
| "Gralla-Lupsasca-Marrone 2020" | one scene (`a = 0.9`, 70°): GPU double against **this project's** analytic oracle (built on a different paper, Gralla & Lupsasca 2020): same outcomes; disk radius (relative), azimuth and sky direction within 1e-8 | that paper's equations C7/C8 or its redshift formulas (B7, B15) |
| James et al. wormhole (AJP paper), five parameter sets | the throat's angular radius against `asin(ρ/r(l_c))` (a conservation law) within 2.5 % in double and float; at least 99.5 % of pixels on the same side in both; the radius grows with lensing width over three widths; skipped without sky files | pixel comparison with the paper's figures |

An earlier internal list (2026-11-22, items 2 to 4) recorded more as verified than this page asserts: the C7/C8 and redshift formulas, Luminet's `1+z`, and the two velocities and formula A.16 of James et al. are not tested. The review of this page did recompute the two velocities from the circular-orbit and ZAMO formulas (−0.546 and −0.813 at `r = 2.6`, `a = 0.999`), outside the test suite.

## Selected recorded results

Copied from the notes; not re-run.

- GPU against the analytic oracle, 9216 rays per scene ([note 38](../physics/38-analytic-kerr-geodesics.md)): double, maximum errors between 9.3e-11 and 6.9e-10 for sky direction (rad) and relative disk radius; float 99th percentiles up to 2.5e-4 (sky) and 1.8e-4 (disk radius).
- The newest full-suite count seen while writing these pages is 48 of 48 CTest tests on 2026-11-26 ([note 48](../physics/48-filament-performance.md)). It is a record from that day, not a statement about the current state. The number of tests depends on which data and tools are present.

## Lessons recorded in the notes

Several apparent errors turned out to be in the **reference** (a wrong adiabatic index in a comparison, an RK4 reference started off the constraint surface, an oracle quadrature too coarse near a singularity): notes [41](../physics/41-ipole-comparison.md), [38](../physics/38-analytic-kerr-geodesics.md), [09c2](../physics/09c2-slow-light.md). And comparing two integrators exposed a de Sitter bug that the shadow-size test had never caught ([note 33](../physics/33-dop853.md)).

## Checks made while writing these pages

Done with separate Python scripts (not included in the repository). No project binary or test was run. "Redone" means that the review of this page repeated the check with its own scripts. For the other rows, the result is the writer's report and **was not reproduced by that review**.

| Checked numerically | Result | Status |
|---|---|---|
| signature of the metric; ZAMO `ω`, photon constants, `R`, `M`, `dφ/dτ`, `dt/dτ` against a numerically inverted metric, for random Kerr, Kerr-Newman and de Sitter points | agree | redone |
| second-order Mino form against Hamiltonian geodesic equations (one Kerr ray) | agree to about 1e-9 | reported |
| massive-particle `R` against the inverse metric | agree | redone |
| massive-particle `M` against the inverse metric | about 1e-10 | reported |
| escape-tail identities | rounding | reported |
| horizon, orbit radii table; `R = R' = 0` for spherical photon orbits (`a = 0.9`); critical-curve extents at `a = 0.94` | as in [geodesics](03-geodesics.md) | reported |
| isotropic refractive index identity and deflections | agree | reported |
| equatorial circular orbits: normalisation, `E`, `L`, geodesic condition | agree | redone |
| Novikov-Thorne energy balance and approach to the Newtonian limit | agree (limit ratio 0.995 at `r = 1e5`, 0.9995 at `1e7`) | redone |
| Newtonian peak radius | agree | reported |
| infall velocity from the four-velocity; one Lorentz identity | agree | reported |
| nodal frequency by integrating tilted orbits | better than 1e-5 relative | reported |
| wormhole `W/M` | 1.429527 | redone |
| Dexter fit against its integral | within 0.4 % at four points | reported |
| `R_high` coefficient algebra | rounding | reported |
| spherical inflow `I(b=0)` | agrees | reported |
| PQ values; limb-law flux normalisation; equatorial Lyapunov exponents | agree | reported |
| lamppost `Q` near the axis; Walker-Penrose conservation | agree | reported |
| unit conversions on [page 1](01-conventions-and-units.md) | computed | redone |

**Not independently checked by the writer** (taken from code, with the tests and notes above as support, subject to their limits): the Butcher tableaux; the Carlson and Jacobi routines; the Kerr-Newman orbit and flux formulas; de Sitter and Reissner-Nordström shadow and ISCO formulas beyond reading; torus equilibrium; Leung fit and `K_2` polynomials; polarised emissivity, absorption and Faraday formulas and the Strang step; Kerr-Schild transforms and grid map; lamppost emissivity weighting; black-body colour fit and tone-curve constants; all performance figures and every render result.

A later independent review of the pages checked several items of that list (among them the order conditions of the Butcher tableaux, Kerr-Newman ISCO and flux cases, the torus equilibrium, the `K_2` polynomial, the Kerr-Schild transforms, colour and tone-curve constants, and the Faraday fits, where it found the bug above). Each topic page says what remains unverified.
