# Metrics beyond Kerr

## In plain language

The app can swap the black hole for other solutions of Einstein's equations, with or without extra matter. These are consistent mathematics; the UI marks them **hypothetical**. They are useful to see how much of the familiar picture depends on the geometry.

## Which disks go with which metric

From [`combos.hpp`](../../code/apps/v4_0-metric-api/combos.hpp). Only combinations whose emission model is defined and implemented are offered. "No disk" is always allowed.

| Metric | Allowed emission |
|---|---|
| Kerr (and Schwarzschild) | every model |
| Kerr-Newman with horizon | thin Novikov-Thorne, thin Newtonian |
| naked Kerr-Newman | thin Newtonian with an explicit inner radius |
| Schwarzschild-de Sitter | thin Newtonian with an explicit inner radius |
| wormhole | none (sky only) |

With charge or `Λ` the observer must be the "static" one (zero velocity), flight is disabled, and limb darkening is off. The volume ray tracer is Kerr only.

## Kerr-Newman and Reissner-Nordström

Charge changes `Δ` to `r² − 2r + a² + Q_charge²` and the dragging rate to `ω = a (2r − Q_charge²)/A`. The ray equations keep their form. These apply to photons and to electrically neutral particles. The horizon is `1 + sqrt(1 − a² − Q_charge²)`.

For `a = 0` (Reissner-Nordström) the library has these formulas: photon sphere `(3 + sqrt(9 − 8q))/2` (real for `q ≤ 9/8`), critical impact parameter `r_ph²/sqrt(Δ(r_ph))`, and the ISCO as the largest root of `r³ − 6r² + 9q r − 4q² = 0` (solved by Newton iteration), with `q = Q_charge²`. For these pages all three were compared numerically with the extrema of the photon and circular-orbit expressions at `q = 0, 0.36, 0.81, 1, 1.1`.

The thin disk generalises Page-Thorne numerically: circular orbits from the equatorial metric, ISCO as the minimum of the orbit energy (there is no closed formula used for spin plus charge), flux from the [integral definition](08-disk-models.md#thin-disk), redshift with the Kerr-Newman `ω` and orbit. [Note 21e](../physics/21e-kerr-newman-disk.md) records the checks; its ISCO and efficiency values are the project's own, not compared with a published table. For these pages, its four `(a, q)` examples were reproduced with a separate script that uses the closed-form orbital frequency `Ω = sqrt(r − q)/(r² + a sqrt(r − q))`, and for two of them the integrated luminosity of the flux formula matched `1 − E_isco` to better than 10⁻⁶ relative.

Astrophysical charge large enough to matter is not expected, because surrounding plasma neutralises it (a standard argument, not analysed here).

## Naked singularity

For `a² + Q_charge² > 1` there is no horizon (the app's combination rules also put the extremal case `= 1` in this class). A ray reaching `r = 0.05` is stopped and drawn black: that is a cut-off, not a prediction. The thin disk uses the Newtonian profile and `g = 1` (no frequency shift). With `--a` limited to 0.9999, this needs charge. The CPU library also accepts `a > 1` directly (tests).

## Schwarzschild-de Sitter (Kottler)

`a = Q_charge = 0`, `0 < Λ < 1/9`:

```
f(r) = 1 − 2/r − Λ r²/3        Δ = r² f(r)
(du/dφ)² = 1/b² + Λ/3 − u² + 2u³
```

Differentiating shows the orbit equation `u'' = −u + 3u²` does not contain `Λ`. The photon sphere stays at `r = 3`, with `b_c² = 27/(1 − 9Λ)`. A static observer at `r_O` sees a shadow of angular radius `sin² = 27 f(r_O) / [r_O² (1 − 9Λ)]`.

There are two horizons (roots of `Λr³/3 − r + 2 = 0`), and the camera must lie between them. **Convention of this project:** a ray reaching `0.9999 r_c` reads the sky in the direction of its position there. No physical sky at the cosmological horizon is implied. Large values such as `Λ = 0.01` are chosen to make the effect visible; the real constant is smaller by many orders of magnitude for astrophysical masses.

The disk has no frequency shift in this metric: the image of a disk here is geometric only.

## Wormholes

```
ds² = −dt² + dl² + r(l)² (dθ² + sin²θ dφ²)
```

`l` runs from `−∞` to `+∞`; there is no horizon and `g_tt = −1`, so no gravitational redshift between static observers. Two shapes:

| Name | `r(l)` |
|---|---|
| Ellis | `sqrt(ρ² + l²)` |
| "Interstellar" (James et al.) | `ρ` for `|l| ≤ a`; outside, `ρ + M [x atan x − ½ ln(1 + x²)]`, `x = 2(|l| − a)/(πM)` |

Here `a` is **half the length of the cylindrical section** and `M` a shape parameter, unrelated to black-hole spin and mass. The paper's lensing width `W` measures how far, radially in the embedding diagram, the surface goes from vertical to 45°: `W = 1.42953 M` (its eq. 7, recomputed here: 1.429527). The paper's film values are `2a = 0.01ρ`, `W = 0.05ρ`.

Spherical symmetry makes every ray planar. With `B` the total angular momentum, `p_t = −1`:

```
dl/dt = p_l        dp_l/dt = B² r'(l)/r³        dψ/dt = B/r²        p_l² + B²/r² = 1
```

`ψ` is the angle swept in the ray's plane. A ray heading toward the throat with `B < ρ` has no turning point and crosses it. The side where it ends selects one of two sky maps. The interactive UI loads a false-colour infrared map as the second one, for visual contrast (not a real other universe); on the command line the first map is repeated unless `--sky2` is given. So for a camera at `l_c` the other sky fills a disk of angular radius `asin(ρ / r(l_c))`.

The CPU and GPU use fixed-rule RK4 steps scaled to the local size (with different step factors, 0.01 and 0.02), stop at a finite `|l|` and add the flat-space tail `asin(B/r)`. The app's default stop is `--wh-lmax 100` in length units, which is `100ρ` for the default `ρ = 1`; it is not rescaled when `ρ` changes. The CPU library default is `10⁵`. Below double precision the GPU uses a lookup table in the viewing angle, falling back to direct integration where neighbouring entries are not safe to interpolate.

**Travelling.** A free traveller has constants `E = dt/dτ`, `L = r² dψ/dτ`:

```
(dl/dτ)² = E² − 1 − L²/r(l)²
```

For a traveller heading toward the throat: both shapes have minimum radius `ρ`, so it passes through if `E² − 1 > L²/ρ²`. If `0 < E² − 1 < L²/ρ²` it turns back where `r(l)² = L²/(E² − 1)`; in the Ellis shape that is `|l| = sqrt(L²/(E² − 1) − ρ²)`. The code uses the same equation of motion with the Interstellar shape; its closed turning-point formula is for Ellis only. The "free fly" camera is something else: it moves without any dynamics.

## In this project

| What | Source | Tests | Notes |
|---|---|---|---|
| Kerr-Newman rays | [`kerr.hpp`](../../code/core/include/bhs/kerr.hpp) | [`test_kerr_newman.cpp`](../../code/core/tests/test_kerr_newman.cpp) | [21](../physics/21-kerr-newman-sds-gpu.md) |
| Kerr-Newman disk | [`novikov_thorne_kn.hpp`](../../code/core/include/bhs/novikov_thorne_kn.hpp) | [`test_nt_kn.cpp`](../../code/core/tests/test_nt_kn.cpp) | [21e](../physics/21e-kerr-newman-disk.md) |
| de Sitter | [`sds.hpp`](../../code/core/include/bhs/sds.hpp) | [`test_kerr_newman.cpp`](../../code/core/tests/test_kerr_newman.cpp): formulas against the test's own radial integration (the CPU `kerr::trace` has no `Λ`). The GPU shadow size is checked in the `--selftest` of [`main.cpp`](../../code/apps/v4_0-metric-api/main.cpp), the integrators against each other in [`dop853.py`](../../code/tests/dop853.py) | [21](../physics/21-kerr-newman-sds-gpu.md), [33](../physics/33-dop853.md) (two bugs fixed) |
| wormhole rays | [`wormhole.hpp`](../../code/core/include/bhs/wormhole.hpp), [`render.cu`](../../code/apps/v4_0-metric-api/render.cu) `wh_trace` | [`test_wormhole.cpp`](../../code/core/tests/test_wormhole.cpp), [`literature_oracles.py`](../../code/tests/literature_oracles.py) | [23](../physics/23-wormhole-gpu.md), [45](../physics/45-grmhd-diagnostics-and-james2015.md) |
| wormhole travel | [`wormhole_orbit.hpp`](../../code/core/include/bhs/wormhole_orbit.hpp) | [`test_wormhole_orbit.cpp`](../../code/core/tests/test_wormhole_orbit.cpp), [`wormhole_travel.py`](../../code/tests/wormhole_travel.py) | |

## References

- Kerr 1963, PRL 11, 237; Newman et al. 1965, J. Math. Phys. 6, 918; Schwarzschild 1916. **[exists]**
- Kottler 1918, Annalen der Physik, vol. 56 of the 4th series (also numbered 361), p. 401. **[exists]**; some secondary sources give another volume number.
- Perlick, Tsupko & Bisnovatyi-Kogan 2018, Phys. Rev. D 97, 104062, arXiv:1804.04898 (photon sphere and static observer's shadow, eq. 14, which agrees with the formula above). **[part]**
- Pugliese, Quevedo & Ruffini 2013, Phys. Rev. D 88, 024042, arXiv:1303.6250 (circular orbits in Kerr-Newman). **[part]**
- Ellis 1973, J. Math. Phys. 14, 104; Morris & Thorne 1988, Am. J. Phys. 56, 395. **[exists]** (not obtained)
- James et al. 2015, Am. J. Phys. 83, 486, arXiv:1502.03809. **[read]**: [note](../literature/james-2015-interstellar-wormhole-ajp.md). It attributes the metric often called Morris-Thorne to Ellis.

## Limits / open questions

- No rotating wormhole, no Kerr-de Sitter, no negative `Λ`, no charged-particle motion.
- James et al. take the camera to be at rest, because its speeds are far below that of light. The aberration of a fast-moving wormhole camera (radial travel or the free-fall orbit) is this project's extension, applying special relativity in the local static frame.
- Stability and formation of these solutions are outside the scope of a ray tracer.
