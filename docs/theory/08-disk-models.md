# Accretion disk and emission models

## In plain language

The hole itself is dark. What you see is light from gas around it, or from the background sky. General relativity fixes how light travels. It does **not** fix what the gas looks like: that is a separate model, and the app has many. Some solve physical equations under clear assumptions; some are formulas picked to explore an effect; some exist to look good. The lensing can be accurate in all of them while the gas is invented.

## Status labels used on this page

- **Physical:** follows from stated physical assumptions; few free choices beyond the scenario.
- **Model-dependent:** physically motivated, but important parameters or sub-models are chosen by hand.
- **Phenomenological:** an imposed formula that mimics a behaviour.
- **Artistic:** chosen for appearance; makes no physical claim.

These are this page's judgement from the code. The [UI badge](#what-the-ui-badge-does-not-tell-you) is coarser.

## All models

| App name / flag | `model` | Status of the emission | Metric |
|---|---|---|---|
| None (`--nodisk`) | | sky and lensing only | any |
| Thin Novikov-Thorne (default) | 0 | physical flux profile; see the caveats below | Kerr, Kerr-Newman |
| Thin Newtonian (`--profile newtonian`) | 0 | phenomenological in curved spacetime | Kerr, Kerr-Newman, naked, de Sitter |
| X-ray lamppost (`--disk-model lamppost`) | 0 | model-dependent | Kerr |
| Thick layer (`--hr`) | 0, volume | phenomenological | Kerr |
| Radio torus (`--disk-model torus`) | 1 | model-dependent (exact hydrodynamic equilibrium, chosen electrons and field) | Kerr |
| Radio GRMHD (`--disk-model grmhd`) | 2 | model-dependent (simulated gas, modelled electrons) | Kerr |
| GRMHD "optical" (`--grmhd-optical`) | 2 | **artistic** colour and opacity on simulated gas | Kerr |
| Radio RIAF (`--disk-model riaf`) | 3 | phenomenological power laws | Kerr |
| Spherical inflow (`--disk-model spherical`) | 4 | model-dependent toy model (published) | Kerr |
| Jet walls, dual cone (`--disk-model cones`) | 5 | phenomenological (published) | Kerr |
| Debris (`--disk-model debris`) | 6 | exact test-particle orbits, **artistic** emission | Kerr |

Add-ons: turbulence, hot spot, flare, 3D filaments, surface texture, spiral arms, rings, soft or noisy edge, presets. They are listed [below](#add-ons-and-presets).

## Thin disk

Flat, opaque, in the equatorial plane, on prograde circular orbits, from `r_in` (default: ISCO) to `r_out` (default 16).

> **The default thin disk is not smooth.** Its brightness is multiplied by a two-octave value-noise pattern, `0.55 + 0.6 n` with `n` in [0, 1], that follows the Keplerian shear in disk time ([disk animation](10-disk-animation.md)). This is purely cosmetic and is on unless `--smooth-disk` is given (which replaces it by the constant 0.85) or another texture replaces it. Do not read azimuthal or fine radial brightness structure in a default thin-disk image as physics. The lamppost view has no pattern.

**Novikov-Thorne / Page-Thorne.** Energy conservation and angular momentum transport in a thin disk with zero torque at the ISCO give the flux per unit accretion rate:

```
F(r) = 1/(4π r) · (−dΩ/dr) / (E − ΩL)² · ∫_{r_isco}^{r} (E − ΩL) dL/dr dr
```

Here `F` is the flux leaving one face, and `E`, `L`, `Ω` belong to circular orbits (disk quantities, not the photon's). This is Page & Thorne's eqs. 11b and 12 with their metric factor equal to `r` in the equatorial plane. The code evaluates the integral numerically. Far from the hole it tends, slowly, to the Newtonian `3/(8π r³) (1 − sqrt(r_in/r))` (at `a = 0`, `r = 1e5` the ratio is still 0.995). For these pages, a separate script that implements the same integral was compared with Page & Thorne's closed Kerr form (eq. 15n) at several radii for spins near 0, 0.5, 0.9 and 0.998: relative differences of 2e-14 or less. It also reproduced the global energy balance `∫ 4π r E F dr = 1 − E_isco` for `a = 0, 0.9, 0.998` (0.057191, 0.155753, 0.320994 on both sides). That balance is what [`test_nt.cpp`](../../code/core/tests/test_nt.cpp) checks on the code. The far-field check in the same file does **not** test anything: its values are tiny and the default absolute scale of `doctest::Approx` lets any such value pass.

The renderer uses only the **shape** `T ∝ F^{1/4}`, normalised to 1 at its maximum, tabulated at 2048 points in `ln r`. The peak temperature `--tpeak` (default 4200 K) is a **free display choice**, not computed from a mass and accretion rate. A real disk around a stellar-mass or supermassive hole generally has a different temperature scale, so the colours do not represent a particular object.

Caveats of the physical model: it holds only for a thin disk, in a limited range of accretion rates; no returning radiation, no emission inside the ISCO. The UI says the disk is "not valid" below 1 % of Eddington and cites Shimura & Takahara (1995). What that paper says is narrower: in its calculations (Schwarzschild, stellar-mass holes), below 1 % of Eddington the **local spectrum** cannot be fitted by a diluted black body with any hardening factor. It is not a general test of the thin-disk flux profile.

**Newtonian profile:** `T ∝ [r⁻³ (1 − sqrt(r_in/r))]^{1/4}`, peak at `r = 49/36 r_in`. In Kerr and Kerr-Newman black holes the orbits and redshift remain relativistic and only the temperature shape is Newtonian. For the naked singularity and de Sitter, the thin disk is drawn **without** any frequency shift (`g = 1`).

**Options:**

| Option | Effect | Status |
|---|---|---|
| `--fcol f` | `I_ν = f⁻⁴ B_ν(fT)`: bluer colour, same total (bolometric) emission | model-dependent (one constant `f` everywhere) |
| `--limb chandrasekhar` | factor `(1 + 2.06 μ_em)/(1 + 2.06·2/3)`, flux-preserving | physical for an electron-scattering atmosphere, in a linear approximation. `eddington` on the command line is an alias of the same 2.06 law |
| `--disk-temp uniform [T]` | one temperature everywhere | artistic or test |
| `--noshift` | `g = 1` (thin disk only) | artistic or test |
| `--edge-soft`, `--edge-noise` | fading, irregular outer edge | phenomenological / artistic |

The limb angle in the gas frame is `μ_em = sqrt(Q) / (r · |u^t (1 − ΩL)|)` (Kerr circular orbits; the command line switches limb darkening off with charge or de Sitter). The 2.06 comes from Chandrasekhar's Table XXIV: `I(μ=1)/I(μ=0) = 1.26938/0.41441 = 3.063`.

## X-ray lamppost

A point source on the spin axis at height `h` lights a thin disk, which re-emits it ([notes 39](../physics/39-lamppost-corona.md), [40](../physics/40-lamppost-xray-view.md)).

- Photons leaving the axis have `L = 0` and `Q = (h² + a²)² sin²δ / Δ(h) − a²` (`δ`: emission angle). This was checked here against the ZAMO expressions near the axis.
- Tracing many `δ` with the analytic oracle gives the emissivity `ε(r)`, including photons bent back onto the disk. In flat space it reduces to `h/(h² + r²)^{3/2}`.
- Observed: `I ∝ g^{2+Γ} ε(r)` for a corona photon spectrum `N(E) ∝ E^{−Γ}`, with `ε` the photon-number emissivity (per unit disk area and disk proper time, as the gas measures them) weighted by (source-to-disk shift)^{Γ−1}. Here `g` is the disk-to-camera shift. `Γ = 2` gives the bolometric `g⁴`. The disk time dilation is already inside the photon-number rate; this is why the exponent is `Γ − 1` where Dauser et al. (2013), who write the factor separately, have `Γ`.
- `--lamppost-plunge` extends the disk toward the horizon, with gas falling on geodesics that keep the ISCO's `E` and `L`.
- `--lamppost-refl` rescales the brightness by the ratio to the geometric reflection fraction.

Chosen, not derived: a point-like static corona, grey albedo, isotropic re-emission, no ionisation or spectral lines. The corona is not drawn. **False colour** of relative `log10` intensity; it is an X-ray quantity, not something an eye would see.

## Thick layer

A semi-transparent Gaussian layer with `H/r = hr (r/10)^flare` and constant total vertical optical depth `τ`:

```
α(r, μ) = τ / (sqrt(2π) H) · exp(−z²/2H²) · edge(r)        H = (H/r) r,  z = r μ
```

zero inside the ISCO. The source function is a black body at the thin-disk temperature `T(r)`, the same at all heights; the gas moves on Keplerian orbits at all heights. Nothing solves for the vertical structure. A real optically thick disk shows a sharp photosphere; at low `τ` this looks more like a cloud. Limb darkening and `--edge-noise` do not apply.

## Radio torus

The app and its notes call this the Fishbone-Moncrief torus. **Strictly, it is not their solution.** The code holds `ℓ = −u_φ/u_t` constant, set to the Keplerian value at `r_max`. That is the constant-angular-momentum thick torus known as the "Polish doughnut" (Abramowicz & Fragile 2013, section 4.1). Fishbone & Moncrief hold `u_φ u^t` constant, which gives a different family of tori ([literature checks](../physics/lit-verification.md)). The code's torus is still an exact hydrodynamic equilibrium (no magnetic force) of an isentropic polytropic fluid. With `h` the specific enthalpy in units of `c²`:

```
h = |u_t|(inner edge) / |u_t|(r, θ)          ρ ∝ (h − 1)^{1/(Γ−1)}
```

The relation `∂ ln h = ½ u^α u^β ∂ g_αβ` was checked for these pages with a separate script (`a = 0.9`, residual about 2e-11), and [`test_torus.cpp`](../../code/core/tests/test_torus.cpp) tests the same relation on the code. The equilibrium is exact; the emission is not determined by it. Density scale `--ne0`, a purely toroidal field with constant plasma `β`, and the electron temperature are free. The field is added for the emission only; it does not enter the equilibrium. With `--theta-e-max`, `Θ_e` scales with `h − 1`; otherwise it follows from a fixed ion-to-electron temperature ratio. The torus is static and not a simulation.

## GRMHD snapshots

Density, internal energy, velocity and field come from a GRMHD simulation: Illinois library files or the project's own AthenaK runs. The electron temperature, mass scale `M_unit`, black-hole mass, observing frequency and `σ` cut are **choices**. Details on [the radiative transfer page](09-radiative-transfer-and-grmhd.md#grmhd-snapshots). Calibrating `M_unit` to an observed flux fixes the brightness, so the flux is not a prediction.

`--grmhd-optical` is a visual mode: temperature `g · tpeak · (Θ_ion/0.0025)^{0.35}`, opacity proportional to `ρ²`, cells below `ρ = 0.02` skipped, black-body colour. These laws are not derived from the simulation's physics. The UI classification still calls any GRMHD scene without the cinematic finish "model-dependent".

In the radio (synchrotron) GRMHD mode, including polarised transfer, the hot spot (`--spot`) multiplies the electron density by `1 + amp·G` around an orbiting point, leaving field and temperature unchanged. The optical mode ignores it.

## RIAF

```
n_e = ne0 (r/6)^{−p} exp(−z²/2H²)        H = (H/r) r
Θ_e = Θ_max (r/6)^{−q}
```

Toroidal field with constant plasma `β`; circular motion at `ξ Ω_K`, `Ω_K = 1/(r^{1.5} + a)`; between `r_in` and `riaf_rout`. The default exponents `p = 1.1`, `q = 0.84` are those of Broderick & Loeb (2006), eq. 4. The rest is not that model. Their density is a power law in the **cylindrical** radius `ρ`, with the Gaussian `exp(−z²/2ρ²)`; the app uses the spherical radius for the power law and `H = (H/r) r`. The normalisation radius, thickness (default `H/r = 0.3`), rotation and the missing gas inside `r_in` are also this project's choices. Not calibrated to any source.

## Spherical inflow

Optically thin, bolometric, after Narayan, Johnson & Gammie (2019): `I = ∫ g⁴ j ds`. Gas either falls freely from infinity (`u_t = −1`, `u_φ = u_θ = 0`: zero angular momentum, although in Kerr it is dragged around) or rests (static, outside the ergoregion). The emissivity is either the paper's `P(r) = 1/[(1 − 2/r)^{1/2} 4π r⁴]`, `j = P/4π` (`--sph-profile narayan`, `a = 0`; the paper takes the same emitted power for the gas at rest and for the infalling gas), or `j = r^{−α}/16π²`. The paper is for Schwarzschild; the app's Kerr free fall is the same velocity field that Papoutsis et al. (2023) use. For the gas at rest, `I(b=0) = 1/(1536 π²) = 6.596e-5` (re-derived by quadrature for these pages; infall gives 4.1569e-6).

## Jet walls

After Papoutsis et al. (2023): emission only on two thin cones,

```
j ∝ r^{−α} [ exp(−((θ − θ_c)/w)²) + exp(−((θ − π + θ_c)/w)²) ]
```

optically thin, frequency-independent, `I = ∫ g³ j ds`, with gas in free fall. This is **not** a jet: there is no outflow.

## Debris test particles

Particles follow exact Kerr geodesics ([observers](07-observers-and-flight.md#test-particles-debris)). To draw them, they are binned on a `(ln r, μ, φ)` grid, or drawn as Gaussian blobs (gridless, optionally with OptiX ray tracing). `I = ∫ g³ j ds` with `j = gain × particle density`; each grid cell uses the mean velocity, which is wrong where streams cross. The gain is arbitrary. `--debris-overlay` and `--sph-debris` add particle glow onto another disk and are visual compositing. In the current code the glow is added only on the layer path with `--disk-filaments` (and gridless particles); a thin surface disk or a plain layer does not show it.

The separate laboratory programs in [`v4_0-rtx5080-lab`](../../code/apps/v4_0-rtx5080-lab/) (a GPU GRMHD solver and a particle-hydrodynamics code, [note 46](../physics/46-interstellar-3d-grmhd-gpu-and-grsph.md)) are experiments. Their code was not examined for these pages, and their throughput figures are not validations. According to [note 46](../physics/46-interstellar-3d-grmhd-gpu-and-grsph.md), the particle code uses a pseudo-Newtonian potential with an added frame-dragging term, not Kerr geodesics.

## Add-ons and presets

| Add-on | Applies to | What it is | Status |
|---|---|---|---|
| `--turb` | layer | lognormal noise on density | phenomenological, **not** a turbulence simulation |
| `--spot`, `--spot-flare` | layer (temperature); GRMHD (density, no flare in that path) | orbiting Gaussian, optional time pulse | phenomenological |
| `--slowlight` | layer | emission time includes light travel time | physical delay applied to a phenomenological pattern |
| `--disk-filaments` | layer | warped, sheared noise filaments and dark "dust" absorption (a self-shadow factor that lowered the gas temperature was removed on 2026-11-28: it left the cool outer disk almost black). The `interstellar3d` preset fixes the look shown in the app and the videos | artistic |
| `--disk-tex` | thin | multi-octave filament noise | artistic |
| `--disk-arms`, `--disk-rings` | thin, layer | imposed spiral and radial bands | artistic |
| `--hr-var` | layer | noise in the thickness | artistic |
| `--preset interstellar` | thin | see below | artistic |
| `--preset cinematic2` | thin | the above with rings, two arms and a crisper edge | artistic |

**The Interstellar preset today** ([`presets.hpp`](../../code/apps/v4_0-metric-api/presets.hpp)): `a = 0.6`, no frequency shift, Novikov-Thorne falloff with `tpeak = 4800`, filament texture, soft edge, `r_out = 24`, plus cinematic post-processing. It is a look inspired by the film, **not** the disk of James et al., which the paper describes as made by the studio's artists, with a position-independent temperature of 4500 K, and rendered without frequency shifts. [Note 29](../physics/29-riaf-and-interstellar-preset.md) describes an earlier uniform-temperature version.

> **`--noshift` does not reach volume disks.** The "Interstellar 3D" scenario starts from `cinematic2`, which sets `noshift`, then switches on the thick layer. The volume code does not read that flag, so the 3D version **does** include Doppler and gravitational shifts (then weakened by the cinematic `beaming = 0.5`). The same holds for the uniform-temperature and smooth-disk flags.

## What the UI badge does not tell you

The panel labels each scene *observed / tested*, *model-dependent*, *hypothetical* or *aesthetic* (`ui::classify` in [`ui.cpp`](../../code/apps/v4_0-metric-api/ui.cpp)). It works from a few parameters:

- A thin disk with the Newtonian profile, the X-ray lamppost view, or a disk with texture, arms or `noshift` (all without the cinematic finish, in a Kerr scene) gets the explanation text about the **Novikov-Thorne** disk.
- The default surface noise does not change the label.
- A thick layer with 3D filaments and no cinematic finish is labelled model-dependent, as is the optical GRMHD mode.
- "Observed / tested" for the shadow refers to general relativity's lensing being consistent with observations, not to an image matching a telescope's.

## In this project

| Model | Core source | Tests | Notes |
|---|---|---|---|
| thin, Newtonian | [`disk.hpp`](../../code/core/include/bhs/disk.hpp) | [`test_disk.cpp`](../../code/core/tests/test_disk.cpp) | [04](../physics/04-accretion-disk.md) |
| Novikov-Thorne | [`novikov_thorne.hpp`](../../code/core/include/bhs/novikov_thorne.hpp) | [`test_nt.cpp`](../../code/core/tests/test_nt.cpp) | [07a](../physics/07a-novikov-thorne.md) |
| spectrum, limb, edge | [`disk_emission.hpp`](../../code/core/include/bhs/disk_emission.hpp) | [`test_disk_emission.cpp`](../../code/core/tests/test_disk_emission.cpp) | [09a](../physics/09a-disk-spectrum.md), [09a2](../physics/09a2-soft-edge.md) |
| layer | [`volume.hpp`](../../code/core/include/bhs/volume.hpp) | [`test_volume.cpp`](../../code/core/tests/test_volume.cpp) | [09b](../physics/09b-thick-disk.md) |
| turbulence, spot | [`turbulence.hpp`](../../code/core/include/bhs/turbulence.hpp) | [`test_turbulence.cpp`](../../code/core/tests/test_turbulence.cpp) | [09c](../physics/09c-turbulence-hotspot.md) |
| torus | [`torus.hpp`](../../code/core/include/bhs/torus.hpp) | [`test_torus.cpp`](../../code/core/tests/test_torus.cpp) | [22b](../physics/22b-radio-torus.md) |
| lamppost | [`lamppost.hpp`](../../code/core/include/bhs/lamppost.hpp) | [`test_lamppost.cpp`](../../code/core/tests/test_lamppost.cpp) | [39](../physics/39-lamppost-corona.md), [40](../physics/40-lamppost-xray-view.md) |
| GPU emitters, all volume models | [`render.cu`](../../code/apps/v4_0-metric-api/render.cu), [`interfaces.cuh`](../../code/apps/v4_0-metric-api/interfaces.cuh) | the app's `--selftest` in [`main.cpp`](../../code/apps/v4_0-metric-api/main.cpp), [`debris_render.py`](../../code/tests/debris_render.py), [`disk_filaments_anim.py`](../../code/tests/disk_filaments_anim.py) | [31](../physics/31-spherical-inflow.md), [35](../physics/35-jet-walls-dual-cone.md), [42](../physics/42-debris-test-particles.md), [46](../physics/46-interstellar-3d-grmhd-gpu-and-grsph.md) |

## References

- Page & Thorne 1974, ApJ 191, 499, eqs. 11-14. **[part]**
- Novikov & Thorne 1973, in *Black Holes (Les Astres Occlus)*. **[part]** (as recorded in the project's references)
- Shakura & Sunyaev 1973, A&A 24, 337. **[exists]**
- Shimura & Takahara 1995, ApJ 445, 780 (abstract, eq. 1, section 3). **[part]**
- Chandrasekhar 1960, *Radiative Transfer*, Table XXIV. **[part]**
- Fishbone & Moncrief 1976, ApJ 207, 962 (p. 966). **[part]**
- Abramowicz & Fragile 2013, *Foundations of Black Hole Accretion Disk Theory*, arXiv:1104.5499, eq. 7c and section 4.1. **[part]**
- Abramowicz, Jaroszyński & Sikora 1978, A&A 63, 221 (an original paper on such tori). **[exists]**
- Broderick & Loeb 2006, arXiv:astro-ph/0509237; Yuan, Quataert & Narayan 2003, arXiv:astro-ph/0304125. **[part]**
- Narayan, Johnson & Gammie 2019, ApJL 885, L33, arXiv:1910.02957. **[part]**
- Papoutsis et al. 2023, arXiv:2212.06281. **[part]**
- Wilkins & Fabian 2012, arXiv:1205.3179; Dauser et al. 2013, arXiv:1301.4922; Dauser et al. 2014, arXiv:1408.2347; Mummery & Balbus 2022, arXiv:2209.03579. **[part]**
- James et al. 2015, CQG, arXiv:1502.03808. **[read]**: [note](../literature/james-2015-dngr-cqg.md)

## Limits / open questions

- No model here computes the accretion physics and the radiation together: no radiation GRMHD, no returning radiation, no scattering transport.
- Thin-disk temperatures are not tied to a mass and accretion rate.
