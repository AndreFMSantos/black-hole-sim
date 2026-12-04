---
title: "Reading notes: Gralla, Lupsasca & Marrone 2020 (The shape of the black hole photon ring)"
created: 2026-11-22
tags: [black-hole-sim, literature, reading-notes, photon-ring]
---

# Gralla, Lupsasca & Marrone 2020, *The Shape of the Black Hole Photon Ring: A Precise Test of Strong-Field General Relativity* (arXiv:2008.03879v2)

PDF: `data/papers/refinement/gralla-lupsasca-marrone-2020-photon-ring-shape.pdf` (20 pp). Status: **read in full on 2026-11-22** (main text, appendices A–C; reference list skimmed; figures judged from captions). Companion to Johnson et al. 2020 ([johnson-2020-photon-ring](johnson-2020-photon-ring.md)). Related papers we already have: Gralla & Lupsasca 2020 *Lensing by Kerr black holes* (arXiv:1910.12873) and *Null geodesics of the Kerr exterior* (1910.12881) are cited here as the analytic ray-tracing source; the `refinement/gralla-lupsasca-2020-geodesics.pdf` we already hold is one of them (not re-read now).

## Claims
- A proposed **space-VLBI test of GR**: measure the projected diameter d_φ of the n = 2 photon ring of M87* on baselines u ≈ 285–330 Gλ at 230 GHz. Forecast: the shape is a prediction of GR at **0.04 %** (eq. 16) with σ ≈ 0.017 µas per angle, 36 angles, 2-h runs, 0.14 mJy per visibility, fiducial orbit of 720 h.
- **Shape result:** for all ~100 equatorial models, d_φ fits a "circlipse" d_φ = R_0 + √(R_1² cos²(φ−φ_0) + R_2² sin²(φ−φ_0)) with RMS < 0.001 % (best-guess model: 4×10⁻⁶ of the mean diameter); an ellipse works at the percent level. The shape is **independent of the emission profile** (Fig. 7) and close to the critical curve to ~1 %.
- Visibility amplitude: |V| = (1/√u)·√(α_L² + α_R² + 2 α_L α_R sin(2π d u)) (eq. 4), fitted at 285–315 Gλ; the fitted diameter changes by 0.004 % between fitting windows at 300 and 500 Gλ while α_L, α_R change by 6 %.
- Expected flux on those baselines ≈ 0.1–1 mJy; the best-guess model 0.1–0.3 mJy. For models with emission near the horizon the n = 2 ring dominates at 300 Gλ; with an ISCO edge, the n = 1 ring does.
- Definitions (their footnotes): "photon ring" = any observable ring feature associated with orbiting photons; n counts approximately half-orbits; in Gralla–Holz–Wald's wording n = 1 is the "lensing ring" and n ≥ 2 the "photon ring", in Johnson et al. the n are "subrings" of the photon ring.
- Widths: the asymptotic ratio between successive rings is **e^γ ≈ 10–20** depending on spin and inclination, so ring 1 is 10–20× narrower than the main structure and ring 2 is 100–400× narrower.
- Inclination: models with θ_o > 30° are in tension with the EHT visibility null at u ≈ 3.5 Gλ and are "deemed ruled out" in their set-up (a statement about M87*, not general).

## Their forward model (relevant to ours)
- Equatorial approximation: I_obs(α, β) = Σ_{m=0}^{N} f_m g(r_m, α)⁴ I_em(r_m), f_0 = 1, f_{m>0} = f (a "fudge factor" for geometric thickness; they use f = 1.5 for the best-guess M87* model), g = ν_obs/ν_em, g⁴ for the bolometric intensity (g³ would be the broadband alternative; "very small differences").
- Matter on circular prograde geodesics outside the ISCO, on plunging geodesics with the ISCO's conserved quantities inside it: redshift factors **Cunningham 1975**: g_orbit (B7) and g_infall (B15), ISCO radius r_ms (B6), four-velocity and constants (B2–B5), plunging four-velocity (B8–B14). These formulas can be copied from the PDF when needed.
- **Analytic ray tracing** (Gralla–Lupsasca): r_s(I_r) (C1–C2), maximum number of equatorial crossings N(α, β) (C8), crossing radius r_m(α, β) = r_s(G_θ^m) (C7): closed forms in elliptic integrals, no numerical geodesic integration. Resolution: the image is stored on non-uniform "lensing bands" (rays crossing the equator once, twice, three times); a uniform grid for the n = 2 ring would need ~10¹² pixels.
- Emission profile family from Johnson's SU distribution J(r; γ, µ, σ) (eq. 12), three profiles (γ = −3/2 and 0 with µ = r_-, σ = M/2; γ = −2 with µ = r_ms − M/3, σ = M/4).
- Canonical M87*: M = 6.2×10⁹ M_sun, D = 16.9 Mpc ⇒ M/D = 1.76×10⁻¹¹ rad = 3.62 µas (ψ = 1); gas-dynamical mass corresponds to ψ = 0.56; the best-guess model uses a = 0.94, θ_o = 17° (EHT-like, aligned with the jet).
- Statement about tilted disks (footnote 3): a misaligned disk would still produce a regular structure after time-averaging (modelled by a stationary, non-axisymmetric phenomenological model); the appearance of tilted flows is in White, Dexter, Blaes & Quataert 2020 (arXiv:2001.02361). **Relevant to our Lense–Thirring clip** (a candidate paper to read next).

## Relevance and checks for black-hole-sim
1. **Analytic oracle for equatorial crossings:** (C8) N(α, β) and (C7) r_m(α, β) are exactly what a thin-disk renderer needs for its n-th image of the disk. We could compare our per-pixel "number of disk crossings" and the crossing radius against (C7)/(C8) for a = 0.94, θ_o = 17° and 60°. This is a new, genuinely independent test (our present oracle is the Bardeen/Chandrasekhar analytic shadow and `v4_0_oracle_rays`). Not done.
2. **Redshift oracle:** Cunningham's g_orbit and g_infall (B7, B15) are the formulas behind our Novikov–Thorne + plunging profile; compare at a few (r_s, α). Not done.
3. Suggested wording: "the thin bright ring in the image is a stack of images of the disk that went around the hole once, twice…, each ~10–20× narrower" with this citation, and the definitions above, instead of calling it a ring of gas.
4. The brightness in the **GRMHD-like emission (our `--emission dexter`)** is volumetric, so the f-factor and thickness effects they mention are naturally included; our thin-disk NT profile is the equatorial case and has f = 1.
