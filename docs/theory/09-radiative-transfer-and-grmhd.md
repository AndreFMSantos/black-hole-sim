# Radiative transfer, redshift, radio and GRMHD

## In plain language

Along each light path, gas can add light and can block light from behind. The renderer walks the path from the camera outward, adding each bit of emission dimmed by whatever lies in front of it. Because gas moves fast and sits deep in gravity, its light arrives shifted in colour and changed in brightness.

## The invariant

In vacuum `I_ν/ν³` is constant along a ray, for every observer. With `g = ν_obs/ν_em`:

```
I_obs(ν) = g³ I_em(ν/g)
```

Consequences used in the code:

- A black body at `T` is seen as a black body at `g T` (also the hardened form).
- Integrated over all frequencies, intensity scales as `g⁴`.
- With emission along a path, the invariants are `j_ν/ν²` and `ν α_ν`.

| Quantity computed | Weight | Used by |
|---|---|---|
| visible colour of a black body | look up colour at `g T` | thin disk, layer |
| intensity at one observed frequency | `∫ g³ j(ν/g) ds` | torus, RIAF, GRMHD |
| bolometric | `∫ g⁴ j ds` | spherical inflow |
| frequency-independent emissivity | `∫ g³ j ds` | jet walls, debris |

Here `ds` is a length measured in the gas rest frame: `ds = E_gas Σ dτ_Mino`, with `E_gas = −p·u` for the photon normalised to unit energy at infinity (`Σ dτ_Mino` is the affine step).

**Where `g³ j ds` comes from.** In vacuum plus emission, `d(I_ν/ν³) = (j_ν/ν³) ds`, with `ν`, `j_ν` and `ds` all taken in the local gas frame. Multiplying by `ν_obs³` gives each element's contribution `ΔI_obs = g³ j ds`.

## Switches that change g

- `--noshift`: `g = 1`, **thin surface only**.
- `--nodoppler`: sets the photon's `L` to zero inside the redshift formula, which removes the term that depends on `L` and leaves the rest. On the thin surface it also drops the Doppler factor of a moving camera; volume modes keep that factor. It is a diagnostic, not a physical observer. In volume modes the substituted `L` is also used where GRMHD and the other moving-gas models rebuild the photon momentum, which then no longer matches the ray. Treat volume-mode images with this switch as non-physical.
- `--beaming s`: replaces `g` by `g^s` in the thin disk (X-ray lamppost view included) and the thick layer. The radio, GRMHD (optical mode included) and other volume models ignore it. Aesthetic. In the black-body path it changes colour as well as brightness.
- Schwarzschild-de Sitter and naked singularity thin disks: `g = 1`.

## Transfer along the ray

Front to back, with transmittance `T` starting at 1, for each sample of optical depth `dτ`:

```
black-body layer:   I += T · B(g T_gas) · (1 − e^{−dτ})
radio:              I += T · g³ j ds · (1 − e^{−dτ}) / dτ         dτ = α ds,  α = j / B_ν(T_e)
both:               T *= e^{−dτ}
```

The radio absorption is Kirchhoff's law, valid for a thermal electron distribution (the code sets `α = 0` where `hν/kT_e > 80`). Tracing stops when `T < 10⁻³`. Spherical inflow, jet walls and debris are optically thin (no attenuation).

Images are **fast light** (the gas is frozen while the ray crosses it) except with `--slowlight` in the thick layer. There the flight time `∫ dt/dτ_Mino dτ_Mino` is integrated and the pattern is evaluated at `t_obs − (T_flight − T_reference)`; the reference is a Schwarzschild radial travel time that only sets the time origin. **GRMHD images are fast light.**

## Thermal synchrotron

Two published fits for the total emissivity (`--emission`), cgs, with `ν_B = eB/(2π m_e c)`, `j` per steradian and per hertz:

**Dexter (2016), appendix A** (`dexter`, the command-line default), ultra-relativistic electrons:

```
x = ν / ν_c        ν_c = (3/2) ν_B sin θ_B Θ_e²
I(x) = 2.5651 (1 + 1.92 x^{−1/3} + 0.9977 x^{−2/3}) exp(−1.8899 x^{1/3})
j = n_e e² ν / (2 √3 c Θ_e²) · I(x)
```

These are Dexter's eqs. A12 and A18. For these pages the fit was compared with a numerical evaluation of its defining integral (eq. A15) at eight values from `x = 0.01` to `100`: within 0.4 %. That tests the fit against the integral only, not the ultra-relativistic approximation itself; Dexter states that the fits are within about 20 % of the full emissivities for `Θ_e > 3` and `ν/ν_c > 1`.

> One UI scenario goes outside that range: "Own GRMHD SANE as Sgr A*" uses this fit with `--theta-e-min` set to 0, so cold electrons also emit with the ultra-relativistic formula.

**Leung, Gammie & Noble (2011), eq. 72** (`leung`), keeps `K_2(1/Θ_e)`:

```
ν_s = (2/9) ν_B Θ_e² sin θ_B        X = ν/ν_s
j = n_e √2 π e² ν_s / (3 c K_2(1/Θ_e)) · (X^{1/2} + 2^{11/12} X^{1/6})² exp(−X^{1/3})
```

with a polynomial approximation of `K_2` on the GPU (in double precision it agrees with SciPy's `K_2` to about 1e-7 for arguments from 0.001 to 30). The formula was compared with the quotation in Pandya et al. (eq. 24); Leung et al. itself was not opened for these pages. Below `--theta-e-min` (default 0.3) nothing is emitted. `θ_B` is the angle between photon and field **in the gas rest frame**.

## Radio display and calibration

- Brightness temperature `T_b = I c²/(2kν²)`, shown in false colour on a `log10` scale between `--tb-range` limits. The sky is not drawn.
- The false colours then go through the same tone mapping and gamma as every image, so screen pixels are not the plain colour ramp ([colour page](11-colour-hdr-cosmetics.md#from-light-to-pixels)).
- `--radio-cal` computes flux in Jy and angular sizes, using each ray's sky coordinates; `--fit-ne0` adjusts the density scale (`ne0` or `M_unit`) to a target flux.
- The CGS length scale is `--mbh` × 1.476625e5 cm.
- Ring diameters depend strongly on the estimator. The project's gap with the EHT's ratio `d/θ_g` is discussed in [the literature checks](../physics/lit-verification.md): an earlier section calls it unexplained, a later one attributes it to the estimator. The later test did not reproduce the EHT's fitting pipeline, so treat that explanation as likely, not established.

## GRMHD snapshots

**Conversion.** Python scripts turn HDF5 (Illinois, FMKS grid) or AthenaK output (Cartesian Kerr-Schild, resampled to spherical) into a common `.bgm` file with, per cell: `ρ`, `Θ_ion = (Γ−1) u/ρ`, `|b|`, plasma `β`, four-velocity and unit field in Kerr-Schild components.

**Grid map (FMKS).** `r = e^{X1}`; `θ` is a blend of two functions of `X2`, inverted numerically. See [`grmhd.hpp`](../../code/core/include/bhs/grmhd.hpp). For these pages the `θ(X1, X2)` formula and its `X2` derivative were compared by reading with the `FMKS` class in pyharm's `coordinates.py` (current main branch). AthenaK data are resampled to a simpler grid that the same reader treats as a special case (`θ = π X2`).

**Coordinates.** The ray is integrated in Boyer-Lindquist; the data are Kerr-Schild:

```
φ_KS = φ_BL + ∫ a/Δ dr          t_KS = t_BL + ∫ 2r/Δ dr
p_r(KS) = p_r(BL) + (2r − aL)/Δ          (photon with p_t = −1)
```

For these pages, a separate script transformed the Boyer-Lindquist inverse metric and a covector with this map and recovered the Kerr-Schild inverse metric and `p_r` to rounding error.

**Sampling.** Hardware trilinear interpolation in 3D textures, then velocity and field are re-projected to satisfy `u·u = −1`, `b·u = 0`. This does not preserve the divergence-free condition of the magnetic field.

**To physical units:** `ρ_unit = M_unit/r_g³`, `B = |b| c sqrt(4π ρ_unit)`, `n_e = ρ ρ_unit/(m_p + m_e)`.

**Electron temperature** (a model, not simulation output):

| `--electrons` | `Θ_e` |
|---|---|
| `const` (default) | `Θ_ion (m_p/m_e) / (1 + T_i/T_e)` |
| `rhigh` | `(m_p/m_e)(2/9) / (2/3 + R/3) · u/ρ`, with `R = (R_high β² + 1)/(1 + β²)` |
| `rhigh-single` | `Θ_ion (m_p/m_e)/(1 + R)` (the convention before note 41) |
| `prop` | constant × `Θ_ion` |

`β` is the plasma `β` and `R_low = 1`. The ion-to-electron temperature ratio `R` is Mościbrodzka et al. (2016), eq. 1, with `β_crit = 1`. `rhigh` converts it to `Θ_e` assuming electron and proton adiabatic indices 4/3 and 5/3, the convention found in ipole ([note 41](../physics/41-ipole-comparison.md)). The code's coefficient reduces to the expression in the table for any snapshot `Γ` (algebra checked here).

**σ cut.** `--grmhd-sigma-cut S` removes emission where `b²/ρ > S`. The command-line default is **off** (0).

> **Not every UI path applies the cut.** Choosing "Radio: GRMHD" in the Disk menu sets it to 1, and so does the own-SANE scenario. The scenarios "Own GRMHD (M87*…)", "Own GRMHD as Sgr A*" and the polarised showcase leave it **off**. [Note 34](../physics/34-grmhd-sigma-cut.md) measured, on one snapshot of the project's MAD run, that a cut of 1 removes 70.4 % of the flux. So whether the cut is on matters a lot. The Disk menu also sets an older `M_unit` (7.361e24) that [note 41](../physics/41-ipole-comparison.md) describes as a stale calibration.

**Speed-up cap.** `--grmhd-rcap` (default 60; some scenarios use 30 or 100) skips gas beyond that radius. [Note 22f-b](../physics/22f-b-grmhd-reader.md) validated 30 at 230 GHz only.

**Time.** A snapshot is static. v4.0 can interpolate between two snapshots, reading each shifted in azimuth by a "pattern speed" of 0.2 × Keplerian, a value fitted on triplets from one run at one frequency. It is a display interpolation, not gas dynamics.

## Polarisation

`--polarized` (GRMHD only) transports the four Stokes parameters.

**Faraday fits.** Two dimensionless functions of `X = Θ_e sqrt(√2 sin θ_B · 10³ ν_B/ν)` correct the high-frequency formulas. `f(X) = 2.011 e^{−X^1.035/4.7} − cos(X/2) e^{−X^1.2/2.73} − 0.011 e^{−X/47.2}` multiplies the **conversion** `ρ_Q`; it changes sign near `X ≈ 24`. For `X ≳ 120` it is replaced, through a smooth switch, by its low-frequency limit (Dexter eq. B13). `g(X) = 1 − 0.11 ln(1 + 0.035 X)` multiplies the **rotation** `ρ_V` (Shcherbakov 2008, eqs. 37-38). Both are in [`faraday_fits.hpp`](../../code/core/include/bhs/faraday_fits.hpp), used by the CPU library and the GPU kernel. Dexter's arXiv preprint prints `X^{1/2}` in the second exponent (eq. B6); Shcherbakov's original has `X^1.2`, which is what ipole and this code use. Dexter's separate low-frequency modification of `ρ_V` (eqs. B14-B15) is not applied, as in ipole's polarised transport.

> **Corrected on 2026-11-27.** Until then the code used `f` for the rotation and `g` for the conversion, kept `f ≥ 0`, and had no low-frequency term. Results produced by the polarised mode before that date are affected, mostly in circular polarisation `V`. Re-rendering five GRMHD views (384² pixels) with the old and the corrected code gave: total intensity changed by at most 0.4 % (summed absolute pixel differences); `(Q, U)` by 0.1-0.2 % at 17° inclination and 4-12 % at 70-78°, with the polarisation angle in bright pixels changing by at most about 6° (90th percentile, weighted by polarised intensity); `V` by 4 % to several times its own size. In the most affected view (Illinois MAD, `a = 0.94`, 78°) the net circular polarisation had been 19 times too large. These numbers describe those five views only.

- Thermal polarised emissivities: total intensity from the chosen `--emission` fit. Linear polarisation uses the ratio of Dexter's `I_Q` and `I_I` fits (eqs. A18-A19). Circular polarisation uses Dexter's eq. A14 with **the project's own fit** in place of his `I_V` (eq. A20); here it was within 0.9 % of the defining integral for `x ≤ 3` and about 3 % low at `x = 100` (his fit stayed within 0.3 %). The same ratios are applied when the Leung total emissivity is chosen, and the polarised part is capped at 99 % of the total. Absorption is Kirchhoff's law for each Stokes component.
- Faraday rotation and conversion: Shcherbakov's (2008) formulas with Bessel-function prefactors and the fits above.
- the polarisation direction is carried by the **Walker-Penrose** constant. For `f` perpendicular to the photon momentum `k`:

```
A = (k^t f^r − k^r f^t) + a sin²θ (k^r f^φ − k^φ f^r)
B = sin θ [ (r² + a²)(k^φ f^θ − k^θ f^φ) − a (k^t f^θ − k^θ f^t) ]
κ = (r − i a cos θ)(A − i B)
```

  Its conservation under parallel transport along a null geodesic at `a = 0.9` was checked numerically for these pages with separate scripts (relative change of order 1e-10 or smaller). Expanded, the two real parts match the coefficients in Dexter's eqs. 14-22 term by term, except that the sign of the second one is reversed (a convention);
- each step splits Faraday effects from emission and absorption (Strang splitting): half a Faraday rotation, an exact absorption-plus-emission step, half a Faraday rotation. A separate Python version of the algorithm showed the expected second-order convergence when both are present. That checks the scheme, not the coefficients fed into it.

The sign and basis conventions are written at the top of [`polarized_rt.hpp`](../../code/core/include/bhs/polarized_rt.hpp). The signs of the coefficients, the screen basis and the EVPA orientation were **not** verified against a primary source for these pages. [`test_polarized_rt.cpp`](../../code/core/tests/test_polarized_rt.cpp) checks signs and physical bounds, and compares `ρ_V` and `ρ_Q` at twelve points (`X` from 0.5 to 500) with the values of ipole's two functions compiled with this project's constants (added on 2026-11-27, with the fix).

## Checked against ipole

ipole is an independent transfer code. Flux differences recorded in the notes, for matched setups (one snapshot each):

| Case | ours vs ipole | Source |
|---|---|---|
| Illinois MAD, a = 0, constant temperature ratio | −1.6 % (160² pixels), −0.7 % (640² averaged) | [41](../physics/41-ipole-comparison.md) |
| Illinois MAD, a = +0.94, constant ratio | +0.47 % | [41](../physics/41-ipole-comparison.md) |
| same, `R_high = 20` | −8.4 % (a = 0), −5.8 % (a = 0.94) | [41](../physics/41-ipole-comparison.md) |
| Illinois SANE, constant ratio / `R_high = 20` | −1.2 % / −5.8 % | [43](../physics/43-sane-hotspot-ir.md) |
| polarised, `R_high = 20` (Illinois MAD, a = 0 and 0.94, corrected code) | total flux 4.36 % and 5.03 % apart; pixel correlation of `V` 0.97 and 0.96; other Stokes metrics in the note | [44](../physics/44-rtx5080-audit-and-phase2.md) |

With the swapped fits the same comparison gave `V` correlations of 0.93 and 0.79 and still passed, because it only required 0.75. The limit is now 0.95, with a tighter limit on the net circular polarisation; both reject the old code. A passing comparison shows agreement within its limits, on these snapshots, and no more.

For `a = 0`, [note 41](../physics/41-ipole-comparison.md) shows that interpolating `Θ_e` itself, as ipole does, brings the difference to −0.34 %. The note calls this proof that the whole `R_high` offset is interpolation order; the direct test was on the `a = 0` snapshot only.

## In this project

- [`synchrotron.hpp`](../../code/core/include/bhs/synchrotron.hpp), [`grmhd.hpp`](../../code/core/include/bhs/grmhd.hpp), [`polarized_rt.hpp`](../../code/core/include/bhs/polarized_rt.hpp), [`volume.hpp`](../../code/core/include/bhs/volume.hpp)
- GPU: [`render.cu`](../../code/apps/v4_0-metric-api/render.cu) (`VolAccT`, `torus_emit`, `riaf_emit`, `grmhd_sample`), [`polarized_cuda.cuh`](../../code/apps/v4_0-metric-api/polarized_cuda.cuh)
- Tools: [`convert_grmhd.py`](../../code/tools/convert_grmhd.py), [`convert_athenak.py`](../../code/tools/convert_athenak.py), [`ipole/`](../../code/tools/ipole/), [`ring_diameter.py`](../../code/tools/ring_diameter.py)
- Tests: [`test_synchrotron.cpp`](../../code/core/tests/test_synchrotron.cpp), [`test_grmhd.cpp`](../../code/core/tests/test_grmhd.cpp), [`test_slowlight.cpp`](../../code/core/tests/test_slowlight.cpp), [`test_polarized_rt.cpp`](../../code/core/tests/test_polarized_rt.cpp), [`polarized_ipole.py`](../../code/tests/polarized_ipole.py), [`grmhd_spot.py`](../../code/tests/grmhd_spot.py)
- Test strength: the fit-against-integral, total-power, scaling and Kirchhoff assertions in [`test_synchrotron.cpp`](../../code/core/tests/test_synchrotron.cpp) and the unpolarised-limit case of the polarised tests are relative checks since 2026-11-27 ([before that several could not fail](12-verification.md#a-tolerance-trap-in-the-c-tests)).
- Notes: [09c2](../physics/09c2-slow-light.md), [22b](../physics/22b-radio-torus.md), [22b3](../physics/22b3-radio-calibration.md), [22f-b](../physics/22f-b-grmhd-reader.md), [22g](../physics/22g-run-own-grmhd.md), [45](../physics/45-grmhd-diagnostics-and-james2015.md)

## References

- Dexter 2016, MNRAS 462, 115, arXiv:1602.03184, appendix A (eqs. A12-A20) and B2 (eqs. B4-B15). **[part]**
- Leung, Gammie & Noble 2011, ApJ 737, 21. **[part]**
- Pandya et al. 2016, ApJ 822, 34, arXiv:1602.08749, eq. 24 (quotes the Leung fit; the preprint has a typo in its `K_2` argument). **[part]**
- Mościbrodzka, Falcke & Shiokawa 2016, arXiv:1510.07243, eq. 1 (`R_high`). **[part]**
- Mościbrodzka & Gammie 2018, arXiv:1712.03057 (ipole). **[part]**
- Walker & Penrose 1970, Commun. Math. Phys. 18, 265. **[exists]**
- Shcherbakov 2008, ApJ 688, 695, arXiv:0809.0012, sections 2.4-2.5 (eqs. 34-38). **[part]**
- Dhruv et al. 2025, arXiv:2411.12647 (Illinois library). **[part]**
- Stone et al. 2024 (AthenaK), arXiv:2409.16053. **[read]**, back matter excluded: [note](../literature/stone-2024-athenak.md)
- Porth et al. 2019, arXiv:1904.04923. **[read]** except appendices: [note](../literature/porth-2019-ehtc-code-comparison.md)
- Narayan et al. 2003 **[read]** [note](../literature/narayan-2003-mad.md); Tchekhovskoy et al. 2011 **[read]** [note](../literature/tchekhovskoy-2011-mad-jets.md); Narayan et al. 2012 **[read]** [note](../literature/narayan-2012-sane-outflows.md)

## Limits / open questions

- The polarisation signs, screen basis and EVPA orientation rest on the comparison with ipole, not on a primary source checked here.
- No non-thermal electrons, scattering or radiative cooling in the transfer. [Note 43](../physics/43-sane-hotspot-ir.md) reports that the purely thermal model falls far short of the near-infrared flux of Sgr A*.
- Calibrations are made on single snapshots; simulated flows vary strongly in time.
- Resolution: the SANE run's MRI quality factors are below the usual criteria ([note 45](../physics/45-grmhd-diagnostics-and-james2015.md)). The simulations should not be called converged.
