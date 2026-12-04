# Glossary

Lengths and times are in units of `M` ([conventions](01-conventions-and-units.md)). Numbers are for the Kerr black hole unless stated.

## Spacetime and orbits

**Metric.** The rule giving the spacetime interval between nearby events. Gravity in general relativity is encoded in it.

**Geodesic.** The path of something on which no non-gravitational force acts. Light follows *null* geodesics, massive particles *timelike* ones.

**Schwarzschild / Kerr.** The black hole without / with rotation. `a` is the spin, from 0 (none) to 1 (the maximum with a horizon).

**Event horizon.** The surface from inside which nothing returns. `r+ = 1 + sqrt(1 − a²)`: 2 for `a = 0`.

**Ergosphere (ergoregion).** The region outside the horizon, `r+ < r < 1 + sqrt(1 − a² cos²θ)` (2 at the equator), where nothing can stay at fixed `φ`: everything is dragged around.

**Frame dragging.** A rotating mass makes nearby free-falling frames rotate with it. An observer with zero angular momentum there still moves in `φ`, at the rate `ω`.

**ZAMO.** Zero angular momentum observer: fixed `r` and `θ`, carried round at `ω`. The camera's reference frame. The app calls it "static".

**Lense-Thirring precession.** An orbit tilted with respect to the spin does not keep its plane: the plane slowly turns around the spin axis, in the sense of the spin. See [its own page](04-frame-dragging-and-precession.md).

**Periapsis advance.** The closest point of an eccentric orbit shifts from one orbit to the next. Present without spin too.

**Photon orbit / photon sphere.** An orbit of light at constant radius. Schwarzschild: a sphere at `r = 3`. Kerr: a range of radii ("photon shell"); in the equatorial plane there is one prograde and one retrograde circle, `r_ph = 2 [1 + cos((2/3) arccos(∓a))]` (upper sign prograde). These orbits are unstable.

**Impact parameter `b`.** How far off-centre a ray would pass if gravity were absent. For an equatorial ray it is `|L|/E`. For a tilted ray, `L/E` is only the part associated with rotation about the spin axis.

**Critical curve.** The curve on the observer's sky separating rays that came from far away from rays that, traced back, reach the horizon. It corresponds to light that approaches a photon orbit. A circle of radius `√27 M` in impact parameter for `a = 0`.

**Shadow.** The dark region inside the critical curve when nothing between the hole and the observer shines. With gas in front or falling in, the dark area in an image need not coincide with it.

**Photon ring.** Thin, stacked images of the surrounding emission just next to the critical curve, made by light that orbits one or more times. They are images, not a ring of gas. Definitions vary between papers on which image orders count.

**Lyapunov exponent `γ`.** How fast a ray near a photon orbit drifts off it: successive ring images get narrower by about `e^{−γ}` each half orbit. `γ = π` for Schwarzschild.

**ISCO.** Innermost stable circular orbit of a massive particle: 6 for `a = 0`, 2.32 for prograde `a = 0.9`. Thin-disk models put the disk's inner edge here.

**Plunging region.** Between horizon and ISCO, where gas falls quickly instead of orbiting.

**Carter constant `Q`.** A third conserved quantity of Kerr motion (besides energy and `L`), related to motion in `θ`. It makes the ray equations separable.

**Affine parameter / Mino time.** Ways of labelling points along a ray. Mino time is chosen so that radial and polar motion decouple.

**Naked singularity.** A solution with no horizon (`a² + Q_charge² > 1`). Not expected in nature (cosmic censorship, a conjecture).

**Kerr-Newman / Reissner-Nordström.** Charged black hole with / without spin.

**Schwarzschild-de Sitter, `Λ`, cosmological horizon.** A black hole in a universe with a cosmological constant, which adds a second, outer horizon.

**Wormhole, throat, lensing width.** A hypothetical geometry connecting two regions through a narrow "throat" of radius `ρ`. No horizon. The lensing width `W` sets how gradually it opens.

## Light and brightness

**Redshift factor `g`.** Observed over emitted frequency. Combines gravitational redshift and Doppler shifts.

**Doppler beaming.** Gas moving toward the observer looks brighter as well as bluer: integrated over all frequencies, the intensity scales as `g⁴`. This makes one side of a disk much brighter.

**Aberration.** A moving observer sees directions shifted toward the direction of motion.

**Specific intensity `I_ν`.** Brightness per unit frequency. `I_ν/ν³` is the same for every observer along a ray in vacuum.

**Optical depth `τ`.** How opaque a path is: `exp(−τ)` of the light behind gets through. `τ ≪ 1` is optically thin, `τ ≫ 1` thick.

**Emissivity / absorptivity (`j_ν`, `α_ν`).** Light added / removed per unit path length.

**Kirchhoff's law.** For thermal matter, `j_ν / α_ν = B_ν(T)`, the black-body intensity.

**Brightness temperature `T_b`.** Intensity expressed as a temperature, `T_b = I_ν c² / (2 k ν²)`. Radio images are coloured by it.

**Jansky (Jy), µas.** Radio flux unit (1e-26 W m⁻² Hz⁻¹) and micro-arcsecond.

**Hardening factor `f_col`.** Models a disk whose spectrum looks hotter than its effective temperature: `I_ν = f⁻⁴ B_ν(f T)`.

**Limb darkening.** An atmosphere looks dimmer when seen at a grazing angle.

**Slow light / fast light.** Taking into account, or ignoring, that light from different places left at different times.

**Synchrotron radiation.** Light from relativistic electrons spiralling in a magnetic field; the radio emission model here.

**Stokes I, Q, U, V; EVPA.** Total intensity, two linear-polarisation components and circular polarisation. EVPA is the angle of the linear polarisation, drawn as ticks.

**Faraday rotation / conversion.** Magnetised plasma rotates the linear polarisation / turns linear into circular.

**Walker-Penrose constant.** A conserved complex number that gives the polarisation direction along a Kerr ray without integrating it.

## Accretion

**Accretion disk.** Gas spiralling into the hole.

**Novikov-Thorne (Page-Thorne).** The relativistic model of a thin, radiating disk on circular orbits down to the ISCO, with no torque there. It gives the radial brightness profile.

**Eddington rate.** The accretion rate at which radiation pressure becomes decisive. Thin-disk models apply to a limited range of fractions of it.

**RIAF.** Radiatively inefficient accretion flow: hot, puffed-up, tenuous gas at low accretion rates.

**GRMHD.** General-relativistic magnetohydrodynamics: simulating magnetised gas in curved spacetime. A *snapshot* (dump) is its state at one time.

**SANE / MAD.** Two states of such flows. SANE ("standard and normal evolution"): the magnetic field stays dynamically weak near the horizon. MAD (magnetically arrested disk): magnetic flux piles up until it chokes the inflow in bursts. They are told apart by the dimensionless horizon flux `φ = Φ_BH / sqrt(Ṁ r_g² c)`. MAD flux saturates at about 15 in Heaviside-Lorentz units, about 50 in Gaussian units, while `φ` of order 1 is conventionally called SANE (EHT M87* Paper V, arXiv:1906.11242, p. 4 and footnote 111 **[part]**).

**MRI.** Magnetorotational instability, a main driver of turbulence in these flows. *Quality factors* `Q_θ, Q_φ` measure how many cells resolve it.

**Plasma `β`.** Gas pressure over magnetic pressure (not to be confused with a velocity `β = v/c`).

**Magnetisation `σ`, σ cut.** `σ = b²/ρ` (code units). The optional cut switches emission off above a chosen `σ`, because in the strongly magnetised jet funnel the simulated density is set largely by artificial floors. `--grmhd-sigma-cut 0` (the command-line default) means no cut.

**`Θ_e`, `R_high`.** Electron temperature in units of the electron rest energy. The simulations do not give it; `R_high` is a model parameter for the ion-to-electron temperature ratio in gas-pressure-dominated regions.

**`M_unit`.** The mass unit of a snapshot, in grams; it sets the physical density. Usually chosen so the image has a wanted total flux.

**FMKS.** A distorted version of Kerr-Schild coordinates used as the grid of the Illinois snapshots.

**Torus.** An exact equilibrium of a rotating, pressure-supported gas ring. The renderer's analytic torus has constant `ℓ = −u_φ/u_t`. The source code calls it Fishbone-Moncrief, but the constant in Fishbone & Moncrief's 1976 paper is a different one, `u_φ u^t` ([details](08-disk-models.md#radio-torus)).

**Corona, lamppost.** Hot gas that emits X-rays above a disk; the lamppost idealises it as a point on the spin axis. **Photon index `Γ`** is the slope of its spectrum `N(E) ∝ E^{−Γ}`; **reflection fraction** compares photons hitting the disk with photons escaping.

**Debris.** In the app, independent test particles; not a gas.

**Tidal stream.** Here, particles on orbits sharing a closest approach, like the remains of a disrupted star.

## Numerics and image

**Tolerance.** Allowed error per integration step; not the error of the final image.

**DP45, DOP853.** Adaptive Runge-Kutta methods of order 5 and 8.

**float / double / mixed / df64.** 32-bit; 64-bit; 64-bit state with 32-bit derivatives; an emulation of higher precision using pairs of 32-bit numbers (`df64-mixed` combines it with 32-bit derivatives).

**Oracle.** An independent way of getting the right answer, used to test the code.

**Samples (spp).** Jittered rays per pixel, averaged.

**Exposure, tone mapping (Reinhard, ACES), gamma.** Steps that turn physical light into screen values.

**Bloom, glare, grain, vignette, chromatic aberration.** Imitations of camera and eye artefacts.

**HDR10, PQ.** A high-dynamic-range video format and its brightness encoding.

**Badges.** The UI labels a scene *observed / tested*, *model-dependent*, *hypothetical* or *aesthetic*. See [the caveat](08-disk-models.md#what-the-ui-badge-does-not-tell-you).
