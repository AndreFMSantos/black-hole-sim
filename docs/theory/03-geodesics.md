# Geodesics: how light moves

## In plain language

To draw a pixel, ask: where did the light arriving from this direction come from? Start at the camera, follow the light path backwards, and stop when it hits glowing gas, falls toward the horizon, or leaves toward the stars. Near a black hole those paths bend strongly. Some circle the hole before leaving, so one object can appear several times.

## Schwarzschild (no rotation)

Every path stays in a plane through the centre. With `u = 1/r` and `φ` the angle in that plane (`M = 1`):

```
d²u/dφ² = −u + 3 u²                         (Binet form)
(du/dφ)² = 1/b² − u² (1 − 2u)               (first integral)
```

Without the `3u²` term the solution is a straight line. Setting `du/dφ = d²u/dφ² = 0` gives the photon sphere `u = 1/3` (`r = 3`) at `b_c = √27 ≈ 5.196152`. Rays with `b < b_c` coming from far away are captured; those with `b > b_c` escape. For large `b` the deflection is

```
4/b + 15π/(4 b²) + 128/(3 b³) + ...
```

The first term is the classic weak-field value. The series is poor close to `b_c` (at `b = 6` it gives about 1.19 rad against 1.719 rad from the integral).

A static observer at radius `D` seeing a ray at angle `ψ` from the radial direction has `b = D sin ψ / sqrt(1 − 2/D)`.

### An equivalent optical picture

In *isotropic* coordinates, with radius `ρ` defined by `r = ρ (1 + 1/(2ρ))²`, Schwarzschild light paths (outside the horizon) are exactly the rays of flat space filled with a medium of refractive index

```
n(ρ) = (1 + 1/(2ρ))³ / (1 − 1/(2ρ))
```

(restore `M` by replacing `1/(2ρ)` with `M/(2ρ)`). Then `n ρ = r / sqrt(1 − 2/r)`, and Snell's law for spherical layers, `n ρ sin ψ = b`, gives the orbit. The minimum of `nρ` is at `r = 3` and equals `√27`: rays with smaller `b` cannot turn back. The code does not use this form; it is here as intuition. It also gives the travel time: for light in this static metric, the coordinate time is `t = ∫ n ds`, with `ds` the flat-space length in isotropic coordinates (this is the time of a distant clock, not of a local one). Checked for these pages: `nρ` matches to rounding, the deflections from this form and from the Binet integral agree at `b = 6, 10, 100`, and the two travel times agree on a test segment (`b = 6`, `r = 7` to `50`). A plain isotropic index like this does not exist for Kerr, where rotation makes travel time depend on the direction of travel.

## Kerr (rotating)

Rotation breaks spherical symmetry: paths are generally not planar. Three constants (`E = 1`, `L`, Carter's `Q`) make the equations separate in Mino time:

```
(dr/dτ)² = R(r)  = [(r² + a²) − a L]² − Δ [(L − a)² + Q]
(dμ/dτ)² = M(μ)  = (1 − μ²)(Q + a² μ²) − L² μ²                     μ = cos θ
dφ/dτ    = L/(1 − μ²) − a + a (r² + a² − a L)/Δ
dt/dτ    = (r² + a²)(r² + a² − a L)/Δ + a (L − a (1 − μ²))
```

Zeros of `R` are radial turning points, zeros of `M` polar ones. Integrating square roots would require flipping signs at each, so the code integrates the smooth second-order form

```
d²r/dτ² = R'(r)/2          d²μ/dτ² = M'(μ)/2
```

and uses the first-order relations to correct drift. Using `μ` instead of `θ` removes one coordinate singularity; the `L/(1 − μ²)` term in `φ` remains delicate near the axis ([numerics](06-numerical-integration.md#the-axis)).

### How a ray ends

These are the tests of the GPU tracer:

| Outcome | Test in the code |
|---|---|
| captured | `r < r+ + 10⁻³` |
| thin-disk hit | `μ` changes sign inside `[r_in, r_out]`; the crossing is located on a cubic Hermite interpolant of the step (DOP853 adds one Newton correction) |
| escaped | Kerr and Kerr-Newman: outgoing beyond a tail radius (default 1000, raised to enclose emitters), then finished analytically. With the tail off (`--rtail 0`): outgoing beyond `r_far = 10⁶`. For de Sitter, see [other metrics](05-other-metrics.md#schwarzschild-de-sitter-kottler). The CPU `kerr::trace` has no tail |
| still orbiting | step limit (default 200000; the interactive window caps it at 10000 unless `--max-steps` is given). No sky is looked up for these rays |
| naked singularity | `r < 0.05`: absorbed, drawn black |

The camera rays that would need negative or enormous local energy (possible inside the ergoregion, looking against the rotation) are also marked captured, with a numerical cut at `E_local ≥ 10³` when the derivatives are single precision (`float`, `mixed`, `df64-mixed`) and `10⁶` otherwise.

If `|L| < 10⁻⁴` it is set to `±10⁻⁴`, to avoid the exact passage through the axis (`Q` has already been computed from the original `L`). This changes the azimuthal component of the ray direction by up to about `10⁻⁴ α/ϖ` (`α`, `ϖ` as for the [camera](01-conventions-and-units.md#camera)). At camera distance 40 and `a = 0.9` that estimate is `2.5·10⁻⁶` rad at 80° inclination and `2.8·10⁻⁴` rad at 0.5°, the limit of the interactive orbit camera. The comment in `kerr.hpp` gives the second value, rounded to `3·10⁻⁴`, as the worst case "with the camera at the pole". It is not a bound for the command line: the GPU kernel accepts inclinations down to 0.001°, where the same estimate is about 0.14 rad. The effect on an image at such angles was not tested.

## Shadow and critical curve

Rays on the boundary approach an orbit of constant radius, where `R = R' = 0`. Solving gives, for each radius `r` between the two equatorial photon orbits (`a ≠ 0`):

```
ξ(r) = L = [r² (3 − r) − a² (r + 1)] / [a (r − 1)]
η(r) = Q = r³ [4a² − r (r − 3)²] / [a² (r − 1)²]
```

A distant observer at inclination `θ` sees the boundary at the following sky coordinates (in units of `M`/distance); only the radii that make the square root real contribute

```
α_sky = −ξ / sin θ         β_sky = ± sqrt(η + a² cos²θ − ξ² cot²θ)
```

(`α_sky` here is a screen coordinate, not the lapse.) The code has `ξ(r)` (`xi_photon`); `η(r)` and the sky mapping are standard expressions not used by the renderer. For these pages, `R = R' = 0` was checked numerically at five radii for `a = 0.9`. For `a = 0.94`, `θ = 17°` the curve measured 9.834 along the projected spin axis and 9.732 across it. Johnson et al. 2020 quote 9.837 and 9.737. (The paper gives them in the caption of its shadow-diameter figure, as the values for the simulations used there.) The renderer's own comparison with those two numbers is in [note 44](../physics/44-rtx5080-audit-and-phase2.md): 9.8177 and 9.7086, from a coarse pixel grid with a 1.5 % test tolerance.

| a | r+ | photon orbit (pro / retro) | ISCO (pro / retro) | `1 − E_ISCO` |
|---|---|---|---|---|
| 0 | 2 | 3 / 3 | 6 / 6 | 0.0572 |
| 0.5 | 1.866 | 2.347 / 3.532 | 4.233 / 7.555 | 0.0821 |
| 0.9 | 1.436 | 1.558 / 3.910 | 2.321 / 8.717 | 0.1558 |
| 0.998 | 1.063 | 1.074 / 3.998 | 1.237 / 8.994 | 0.3210 |

(Computed from the formulas for these pages. The last column is the thin-disk efficiency for prograde orbits.) The Boyer-Lindquist radius is a coordinate: closeness of these values as `a → 1` does not mean the orbits are at the same physical place.

## Photon rings

A ray near a photon orbit makes several half-turns before leaving. Each extra half-turn needs the ray to be closer to critical by a factor `e^{−γ}`, so successive images shrink geometrically. For Schwarzschild `γ = π`, `e^{−π} = 0.043214`.

For the **equatorial** circular photon orbit in Kerr, linearising gives (per `π` of azimuth)

```
γ = π sqrt(R''(r_ph)/2) / |dφ/dτ(r_ph)|
```

[Note 07b2](../physics/07b2-kerr-lyapunov.md) lists `e^{−γ}` = 0.29641 (prograde) and 0.01824 (retrograde) at `a = 0.9`, and 0.82362 prograde at 0.998; the formula was re-evaluated here and matches. At 0.998 prograde the measured ratio in that note was still converging (0.742) and did not reach the prediction.

These numbers count half-turns **in azimuth, for rays that stay in the equatorial plane**. The photon-ring literature counts half-turns **in the polar angle `θ`**, with `γ(r) = sqrt(R''/2) G_θ`, where `G_θ` is the Mino time of one polar half-swing (Johnson et al. 2020, eq. 29). That is a different exponent. At the two equatorial ends of the photon-orbit range, `G_θ → π / sqrt(L² − a²)`, and `R = R' = 0` with `Q = 0` gives `R''/2 = L² − a²`, so the polar exponent tends to `π` for every spin below 1 (derived and checked numerically for these pages; the paper's Figure 6, edge-on panel, shows the same end values). Neither set of equatorial values is the ring factor for a general point on the critical curve.

## The analytic oracle

[`kerr_analytic.hpp`](../../code/core/include/bhs/kerr_analytic.hpp) computes Kerr rays without stepping along them, following the structure of Gralla & Lupsasca (2020):

- polar motion in closed form with Jacobi elliptic functions (`sn`, or `dn` for rays with `Q < 0` that never cross the equator), and the azimuthal polar part with Carlson integrals;
- the radial integrals in `u = 1/r` **by numerical quadrature** (tanh-sinh), with turning points removed by a change of variable; crossing radii by Newton iteration inside a bracket.

So it is *independent of ODE integration*, but not closed form throughout. Kerr only. It declines some cases (`Q ≈ 0`, a bound radial region). It is also much slower than the integrator, so it serves as a reference, and as the engine of the [lamppost table](08-disk-models.md#x-ray-lamppost).

## In this project

| What | Source | Tests | Notes |
|---|---|---|---|
| Schwarzschild 2D | [`schwarzschild.hpp`](../../code/core/include/bhs/schwarzschild.hpp), [`observer.hpp`](../../code/core/include/bhs/observer.hpp) | [`test_schwarzschild.cpp`](../../code/core/tests/test_schwarzschild.cpp) | [02](../physics/02-light-schwarzschild-2d.md), [03](../physics/03-raytracer-cpu.md) |
| Kerr, CPU | [`kerr.hpp`](../../code/core/include/bhs/kerr.hpp) | [`test_kerr.cpp`](../../code/core/tests/test_kerr.cpp) | [06](../physics/06-kerr-cpu.md) |
| Kerr, GPU | [`kerr_cuda.cuh`](../../code/apps/v4_0-metric-api/kerr_cuda.cuh) | [`oracle_rays.py`](../../code/tests/oracle_rays.py) | [06b](../physics/06b-kerr-cuda.md) |
| Analytic oracle | [`kerr_analytic.hpp`](../../code/core/include/bhs/kerr_analytic.hpp) | [`test_kerr_analytic.cpp`](../../code/core/tests/test_kerr_analytic.cpp) | [38](../physics/38-analytic-kerr-geodesics.md) |
| Photon rings | [`photon_rings.hpp`](../../code/core/include/bhs/photon_rings.hpp), [`kerr_lyapunov.hpp`](../../code/core/include/bhs/kerr_lyapunov.hpp) | [`test_rings.cpp`](../../code/core/tests/test_rings.cpp), [`test_kerr_rings.cpp`](../../code/core/tests/test_kerr_rings.cpp) | [07b](../physics/07b-photon-rings.md), [07b2](../physics/07b2-kerr-lyapunov.md) |

## References

- Carter 1968, Phys. Rev. 174, 1559 (the separation constant), pp. around eqs. 48-56. **[part]**
- Mino 2003, Phys. Rev. D 67, 084027, arXiv:gr-qc/0302075. **[part]**: Sec. II A writes the separated equations in a parameter `λ` with proper time `τ = ∫ Σ dλ` (the paper writes `ρ²` for `Σ`).
- Gralla & Lupsasca 2020, *The null geodesics of the Kerr exterior*, PRD 101, 044032, arXiv:1910.12881. **[part]**
- Bardeen 1973, *Timelike and null geodesics in the Kerr metric*, in *Black Holes (Les Astres Occlus)*, pp. 215-239. **[exists]**
- Teo 2003, *Spherical photon orbits around a Kerr black hole*, Gen. Relativ. Gravit. 35, 1909. **[exists]**
- Luminet 1979, A&A 75, 228. **[read]**: [note](../literature/luminet-1979.md)
- Johnson et al. 2020, arXiv:1907.04329. **[read]**, one appendix skimmed: [note](../literature/johnson-2020-photon-ring.md)
- Gralla, Lupsasca & Marrone 2020, arXiv:2008.03879. **[read]**: [note](../literature/gralla-lupsasca-marrone-2020-photon-ring-shape.md)

## Limits / open questions

- The renderer traces single rays through pixel positions, not ray bundles. Point-like stars and structures thinner than a pixel can alias.
- The integrators lose precision for rays that graze the axis and for near-critical rays, where tiny differences grow exponentially. Maximum errors there are much larger than typical ones.
