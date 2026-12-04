---
title: "Reading notes: Johnson et al. 2020, Science Advances (Universal interferometric signatures of a black hole's photon ring)"
created: 2026-11-22
tags: [black-hole-sim, literature, reading-notes, photon-ring]
---

# Johnson, Lupsasca, Strominger, Wong, Hadar, Kapec, Narayan, Chael, Gammie et al. 2020 (arXiv:1907.04329v2)

PDF: `data/papers/refinement/johnson-2020-photon-ring-signatures.pdf` (11 pp). Status: **read in full on 2026-11-22** (appendix C, the sensitivity budget, only skimmed; figures from captions).

## Content in one paragraph
The photon ring is an infinite sequence of self-similar **subrings** indexed by the number n of photon half-orbits (turning points in θ) between source and screen. They converge exponentially to the shadow edge, each narrower by e^{−γ} and, for the same ring angle, with about the same brightness. On long interferometric baselines each subring dominates a distinct range and gives a damped oscillation with universal features, so mass, spin and tests of GR are possible with a sparse (space) array. The interferometry is not what we need; the **ring physics and numbers** are.

## Formulas and numbers (candidate oracles for our ray tracer)
- **Photon shell** r_±^γ = 2M[1 + cos((2/3) arccos(±a/M))], bound orbits at fixed r in [r_-^γ, r_+^γ] (same expression as James et al. A.6 and as our `observer == "orbit"` limit). Schwarzschild: r = 3M. Polar oscillation limits θ_± = arccos(∓√u_+) with u_± in their eq. 4; ℓ(r) in eq. 6 (my notation here is partly lost in the text extraction: copy equations from the PDF, not from this note).
- **Lyapunov exponent** γ governs δr_n = e^{γn} δr_0 (eq. 7), n ≈ (1/γ) ln(δr_n/δr_0); in the screen, n ≈ −(1/γ) ln(δρ/ρ_c) (eq. 11); subring width δρ_n/ρ_c ≈ e^{−γn} (eq. 12); successive subring flux ratio F^{n+1}/F^n ≈ e^{−γ} (eq. 14). **Schwarzschild: γ = π (Luminet 1979), e^{−π} ≈ 4 %.** For a = M at θ_obs = 17° the factor reaches 13 % on the side where the hole spins toward the observer. Fig. 6 plots γ(φ_ρ) for a = 0, 0.5, 0.94, 1 and θ_obs = 90°, 60°, 17°, 0°.
- Subring contribution is universal only for large enough n; at small n there are matter-dependent effects (Appendix A.3 argues via geodesic deviation that photons (a) and (b) arrive with the same intensity for an equatorial, axisymmetric, optically thin emitter).
- **Flux share:** the n = 1 subring gives ~10 % of the total flux (order of magnitude from e^{−γ} and from GRMHD); in their Fig. 1 (M87 MAD, a = 0.94, θ_obs = 163° ≡ 17°, R_high = 10) the thin bright ring holds **~20 %** of the flux and their definition includes n = 1 and 2 (their footnote 15; Gralla et al. 2019 define the photon ring differently).
- **Shadow size (a = 0.94, θ_obs = 17°, their GRMHD paper set-up):** d_∥ ≈ 9.837 M/D and d_⊥ ≈ 9.737 M/D, fractional asymmetry A = 1 − d_⊥/d_∥ = 1.02 % (their Fig. 7 caption). The shadow-edge curve is eq. 10 (ρ = D⁻¹√(a²(cos²θ_obs − u_+u_-) + ℓ²) with the screen angle from ℓ).
- Used the GRMHD code ipole for the figures (Mościbrodzka & Gammie 2018, already in `data/papers/eht/`); no Kerr-specific numbers in the text are given for the individual subring fluxes beyond the above.

## What this means for black-hole-sim
1. **A new independent check of our shadow:** render a = 0.94, i = 17° (pure geometry, no disk) and measure the shadow diameters along and across the projected spin axis; the paper predicts 9.837 M and 9.737 M (in units of M/D), i.e. 1.02 % asymmetry. Not done yet. Our current oracle is Bardeen/Chandrasekhar's analytic Kerr shadow, which is the same physics; this gives an external number with a stated precision.
2. **Subring check for a = 0 (Schwarzschild):** with a thin equatorial emitter, the n = 1 and n = 2 images should have widths in the ratio e^{−π} ≈ 0.043 and similar peak brightness. A cheap test if our renderer can output per-order contributions (it can separate "direct" and "secondary" images already, per `physics/` notes; to be verified).
3. In public texts, "photon ring" should be used with their definition (n ≥ 1 subrings) or Gralla et al.'s, and say which; our renders show the n = 1 and n = 2 structure, not an infinite sequence.
4. For the visuals: the paper explains why our renders look like they do: the bright thin ring at the shadow edge is the n ≥ 1 subrings, not a physical ring of gas.
