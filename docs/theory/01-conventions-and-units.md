# Conventions and units

## In plain language

Relativity formulas get short if distances, times and masses share one unit. The code measures everything in units of the black hole's mass `M`. The geometry is then the same for every black hole; only the conversion to kilometres and seconds changes. A conversion is needed where gas physics enters (radio, GRMHD and polarised emission), for angles and fluxes on the sky, and for human-readable time and length labels.

## Units

`G = c = 1` and `M = 1`.

| Quantity | One unit is |
|---|---|
| length | `r_g = G M / c²` |
| time | `t_g = G M / c³` |
| angular momentum per unit mass (spin `a`) | `G M / c` (so `a` is dimensionless, 0 to 1) |
| charge `Q` (Kerr-Newman) | geometric units, in `M` |
| cosmological constant `Λ` | `M⁻²` |

The Newtonian first version ([`newton.hpp`](../../code/core/include/bhs/newton.hpp)) uses `GM = 1`. The wormhole has no gravitating mass: its length unit is whatever the throat radius `ρ` is expressed in (`ρ = 1` by default). The `M` of the "Interstellar" wormhole is a shape parameter that sets the lensing width.

### Conversion table

Computed with a script from the IAU 2015 nominal solar mass parameter `G M_sun = 1.3271244e20 m³/s²` (Resolution B3) and the exact SI value `c = 299792458 m/s`. It gives `t_g(1 M_sun) = 4.925490947e-6 s`, hard-coded in [`units.hpp`](../../code/core/include/bhs/units.hpp), and `r_g(1 M_sun) = 1.476625 km`, hard-coded (in cm) in [`render.cu`](../../code/apps/v4_0-metric-api/render.cu).

| Object / use in the project | M (M_sun) | r_g = 1 M (km) | t_g = 1 M (s) | r_g (au) |
|---|---|---|---|---|
| reference | 1 | 1.47663 | 4.92549e-6 | 9.871e-9 |
| Gaia BH1 (visibility estimate, note 26) | 9.62 | 14.2051 | 4.73832e-5 | 9.496e-8 |
| generic stellar hole (UI time hint) | 10 | 14.7663 | 4.92549e-5 | 9.871e-8 |
| Gaia BH3 (note 26) | 33 | 48.7286 | 1.62541e-4 | 3.257e-7 |
| Sgr A*, HUD and time labels (`units::sgr_a_star`) | 4.297e6 | 6.34506e6 | 21.1648 | 0.04241 |
| Sgr A*, own SANE scenario and IR study | 4.3e6 | 6.34949e6 | 21.1796 | 0.04244 |
| Sgr A*, `--source sgra` and "EHT best guess" scenario | 4.14e6 | 6.11323e6 | 20.3915 | 0.04086 |
| M87*, EHT model-library scale (reading notes) | 6.2e9 | 9.15508e9 | 30538 | 61.2 |
| M87*, default `--mbh` and `--source m87` | 6.5e9 | 9.59806e9 | 32015.7 | 64.16 |

Several Sgr A* masses coexist on purpose or by history. The UI time hint prints "4.3e6" but computes with `4.297e6`. Where the values come from (best values only, without their uncertainties unless given):

| Value | Source |
|---|---|
| Sgr A* 4.297e6 M_sun | GRAVITY Collaboration 2022: `(4.297 ± 0.012)e6` (statistical), fitted together with a distance of 8277 pc. The source comment says "GRAVITY 2021" (the year of the preprint) |
| Sgr A* 4.14e6 M_sun, 8127 pc | adopted for the models of EHT Sgr A* Paper V, as approximately the mean of Do et al. 2019 and GRAVITY 2019. An input of that model library, not an EHT mass measurement |
| Sgr A* 4.3e6 M_sun, 8178 pc | 8178 pc is the GRAVITY 2019 distance. The pairing with a rounded mass is this project's choice |
| M87* 6.2e9 M_sun, 16.9 Mpc | the values adopted by EHT M87* Paper V for its model library |
| M87* 6.5e9 M_sun, 16.8 Mpc | EHT M87* Paper VI: `6.5 ± 0.2 (stat) ± 0.7 (sys)` thousand million solar masses |
| Gaia BH1 9.62 M_sun | El-Badry et al. 2023: `9.62 ± 0.18` |
| Gaia BH3 33 M_sun | Gaia Collaboration 2024: `32.70 ± 0.82`, rounded |


Angular size of one `M` on the sky, `r_g / distance`:

| Mass, distance | µas per M | critical-curve diameter for a = 0, `2√27 M` (µas) |
|---|---|---|
| 4.14e6 M_sun, 8127 pc | 5.028 | 52.25 |
| 4.3e6 M_sun, 8178 pc | 5.190 | 53.94 |
| 6.5e9 M_sun, 16.8 Mpc | 3.819 | 39.69 |
| 6.2e9 M_sun, 16.9 Mpc | 3.621 | 37.63 |

Orbital periods of the circular orbit at the ISCO, in coordinate time (the time of a distant clock), `P = 2π (r^{3/2} + a)`:

| a | r_ISCO (M) | P (M) | at 4.297e6 M_sun | at 6.5e9 M_sun | at 10 M_sun |
|---|---|---|---|---|---|
| 0 | 6.000 | 92.34 | 32.57 min | 34.22 d | 4.548 ms |
| 0.9 | 2.321 | 27.87 | 9.83 min | 10.33 d | 1.373 ms |
| 0.9375 | 2.044 | 24.25 | 8.56 min | 8.99 d | 1.195 ms |

## Metric and coordinates

**Signature `(−,+,+,+)`** (the "mostly plus", or East Coast, signature). In the code `g_tt = −(1 − 2r/Σ)`.

**Boyer-Lindquist coordinates** `(t, r, θ, φ)` for the Kerr family, with `μ = cos θ` used as the integration variable:

```
Σ = r² + a² cos²θ
Δ = r² − 2r + a² + Q²_charge − Λ r⁴/3       (Λ only with a = 0, Q_charge = 0)
A = (r² + a²)² − a² Δ sin²θ

g_tt = −(1 − N/Σ)        g_tφ = −a N sin²θ / Σ        N = 2r − Q²_charge   (2r + Λr⁴/3 for de Sitter)
g_rr = Σ/Δ               g_θθ = Σ                     g_φφ = (r² + a² + a² N sin²θ/Σ) sin²θ
```

The GRMHD data use **Kerr-Schild** coordinates, which stay regular at the horizon. The azimuth and time differ from Boyer-Lindquist (see [the GRMHD section](09-radiative-transfer-and-grmhd.md#grmhd-snapshots)).

**Spin axis and sign.** The spin points along `+z` (`θ = 0`). For `a > 0` the hole turns toward increasing `φ`. *Prograde* means moving toward increasing `φ`. The command line clamps `a` to `[0, 0.9999]`, so `--a` offers no negative spin. The analytic disk models and the `orbit` observer are prograde. Debris can be launched retrograde (`--debris-retro`), the flown ship can be thrust into other orbits, and some library formulas accept a retrograde sense. In GRMHD mode the spin is read from the data file.

**A symbol clash:** `Q` is the electric charge in `--charge` and the **Carter constant** in the ray tracer. In the source, the charge enters as `q2 = Q_charge²` and `Q` means Carter. These pages write `Q` for Carter and `Q_charge` for charge.

## Photons

- Normalised to energy at infinity `E = −p_t = 1`; `L = p_φ` is then the angular momentum about the spin axis per unit energy.
- Rays are traced **backwards**, from the camera into the scene. The arguments `(n_r, n_θ, n_φ)` of the trace functions are the propagation direction of the **physical photon**, the opposite of the viewing direction.
- **Mino time** `τ`, defined by `dτ = dλ/Σ` (λ: affine parameter), decouples the radial and polar equations. The backward parameter is `τ' = −τ`.

## Camera

The default observer is the **ZAMO** (zero angular momentum observer): it stays at fixed `r` and `θ` but is carried around in `φ` at the frame-dragging rate `ω`. With `A` as above:

```
α = sqrt(Σ Δ / A)           lapse
ω = −g_tφ/g_φφ = a (2r − Q²_charge) / A
ϖ = sqrt(A/Σ) sin θ
```

> **The option called "static" is the ZAMO.** `--observer static` (and the UI entry "static") sets zero velocity *relative to the ZAMO*. For `a ≠ 0` that observer does move in `φ`. In much of the literature "static observer" means at rest in Boyer-Lindquist coordinates, which is a different observer (and does not exist inside the ergoregion). The UI tooltip "static = at rest" should be read with this in mind. In Fig. 12 of James et al. 2015, for example, the app's "static" corresponds to their FIDO (panel b). Their "static camera" (panel c) is the one at rest in Boyer-Lindquist coordinates, for which the app has no preset.

Photon constants from a local direction `n` (function `init_from_zamo` in [`kerr.hpp`](../../code/core/include/bhs/kerr.hpp)):

```
E_local = 1 / (α + ω ϖ n_φ)              (so that E at infinity = 1)
L  = ϖ E_local n_φ
p_r = E_local n_r sqrt(Σ/Δ)       p_θ = E_local n_θ sqrt(Σ)
Q  = p_θ² + μ² (L² / (1 − μ²) − a²)
```

**Orientation (orbit camera).** `forward = −e_r` (toward the hole), `right = +e_φ`, `up = −e_θ`. `--theta` is the inclination measured from the spin axis (0 = looking down the axis, 90° = in the equatorial plane). The kernel limits it to `[0.001°, 179.999°]`. For a screen point `(x, y)` in tangent units, `d = forward + x right + y up`, and the photon direction is `n = −d/|d|`. `--fov` is the **vertical** field of view: `y` spans `±tan(fov/2)` and `x` is scaled by width/height.

**Moving observer.** A velocity `β` (units of c, components along `e_r, e_θ, e_φ`) relative to the ZAMO is applied as a local Lorentz transformation, see [Observers](07-observers-and-flight.md).

**Sky.** An escaped ray's asymptotic `(θ, φ)` is looked up in an equirectangular map: `u = 0.5 − φ/2π` (wrapped), `v = θ/π`. `+x` is right ascension 0h, `+z` the north celestial pole ([`skymap.hpp`](../../code/core/include/bhs/skymap.hpp)). Since the Kerr family is axisymmetric, the camera azimuth is simply added to the ray's `φ`.

## Redshift

`g = ν_observed / ν_emitted`: `g > 1` is a blueshift.

```
g = (−p·u)_observer / (−p·u)_emitter
  = [(1 − ω L)/α] · (E'/E_zamo)  /  (−p·u_gas)
```

`E'/E_zamo` (called `dop` in the code) is the factor from the observer's own motion. For gas on a circular equatorial orbit, `−p·u_gas = u^t (1 − Ω L)`. Exceptions in the thin disk: Schwarzschild-de Sitter and the naked singularity use `g = 1`; `--noshift` forces `g = 1`; in the thin disk `--nodoppler` evaluates the disk formula with `L = 0` and also drops the observer factor `E'/E_zamo`; the cosmetic `--beaming` raises `g` to a chosen power (see [the caveats](09-radiative-transfer-and-grmhd.md#switches-that-change-g)). The background sky gets **no** frequency shift or brightness change.

## In this project

- Constants and formulas: [`kerr.hpp`](../../code/core/include/bhs/kerr.hpp), [`units.hpp`](../../code/core/include/bhs/units.hpp), [`lorentz.hpp`](../../code/core/include/bhs/lorentz.hpp)
- GPU copies: [`kerr_cuda.cuh`](../../code/apps/v4_0-metric-api/kerr_cuda.cuh), [`render.cu`](../../code/apps/v4_0-metric-api/render.cu) (`camera_ray`, `redshift`), [`interfaces.cuh`](../../code/apps/v4_0-metric-api/interfaces.cuh)
- Camera limits: [`camera_limits.hpp`](../../code/apps/v4_0-metric-api/camera_limits.hpp)
- Tests: [`test_kerr.cpp`](../../code/core/tests/test_kerr.cpp), [`test_units.cpp`](../../code/core/tests/test_units.cpp), [`test_boost.cpp`](../../code/core/tests/test_boost.cpp), [`test_skymap.cpp`](../../code/core/tests/test_skymap.cpp)
- Notes: [06](../physics/06-kerr-cpu.md), [07c](../physics/07c-moving-observer.md), [05b](../physics/05b-real-sky.md)

## References

- Bardeen, Press & Teukolsky 1972, ApJ 178, 347: eqs. 2.16, 2.18 and 2.21 on p. 351 (angular velocity of circular orbits, photon orbit, ISCO); locally non-rotating frames (the ZAMO) are the subject of section III. **[part]**
- James, von Tunzelmann, Franklin & Thorne 2015, CQG 32, 065001, arXiv:1502.03808 (the three cameras of Fig. 12). **[read]**: [reading note](../literature/james-2015-dngr-cqg.md)
- IAU 2015 Resolution B3, arXiv:1510.07674 (nominal `G M_sun`). **[part]**
- GRAVITY Collaboration 2022, A&A, doi:10.1051/0004-6361/202142465, arXiv:2112.07478. **[part]**
- GRAVITY Collaboration 2019, A&A 625, L10, arXiv:1904.05721. **[abstract]**
- EHT Collaboration, Sgr A* Paper V, arXiv:2311.09478 (eqs. 1-2). **[part]**
- EHT Collaboration 2019, ApJ 875, L5 (M87* Paper V, arXiv:1906.11242). **[part]**
- EHT Collaboration 2019, ApJ 875, L6 (M87* Paper VI, arXiv:1906.11243). **[abstract]**
- El-Badry et al. 2023, MNRAS, doi:10.1093/mnras/stac3140, arXiv:2209.06833. **[abstract]**
- Gaia Collaboration (Panuzzo et al.) 2024, A&A, doi:10.1051/0004-6361/202449763, arXiv:2404.10486. **[abstract]**

## Limits / open questions

- Boyer-Lindquist coordinates are singular on the axis and at the horizon; the workarounds are numerical ([integration](06-numerical-integration.md)). No camera can be placed inside the horizon.
- The mixed Sgr A* masses mean that a time or angle label should always be read together with the mass it used.
