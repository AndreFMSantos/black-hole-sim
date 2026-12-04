---
title: "Reading notes: Luminet 1979, A&A 75, 228 (Image of a spherical black hole with thin accretion disk)"
created: 2026-11-22
tags: [black-hole-sim, literature, reading-notes, classics]
---

# Luminet 1979, *Image of a Spherical Black Hole with Thin Accretion Disk*, Astron. Astrophys. 75, 228–235

PDF: `data/papers/classics/luminet-1979-image-of-a-spherical-black-hole.pdf` (8 pp, ADS scan, **no text layer**). Status: **read in full on 2026-11-22 from the page images** (all 8 pages viewed; the equations were transcribed by eye, so quote formulas from the PDF, not from here).

## Content
- Schwarzschild (static, electrically neutral) hole + **geometrically thin, opaque disk** in circular geodesic orbits (v⊥ = (M/r³)^½, inner edge at r_min = 6 M), Page–Thorne (1974) flux, bolometric only (no spectrum), "valid for black holes with any mass accreting matter at any moderate rate". He says Kerr would be more realistic but the isoradial curves of Cunningham & Bardeen 1973 and Pineault & Roeder 1977 show only small deviations (mainly in the lower part of the secondary image).
- Photon orbits via u = 1/r: (du/dφ)² = 2Mu³ − u² + 1/b² (his eqs. 2–3), turning to complete elliptic integrals K(k) and F(ζ, k) for the deflection (eqs. 4–6, 11–13, k² = (Q−P+6M)/2Q, Q² = (P−2M)(P+6M), b = P^{3/2}/(P−2M)^{1/2}, with P the periastron distance).
- **Critical impact parameter b_c = 3√3 M** and apparent diameter ≈ 10.38 M (σ_capture = 27πM²). For b near b_c, the deflection obeys b = b_c + 3.4823 M e^{−μ} (eq. 7) and the n-circuit images sit at b_n = b_c + 3.4823 M e^{−(μ+2nπ)}: successive extra rings are exponentially closer to the shadow edge, with the contribution to the differential cross section falling as e^{−2nπ}; "only the external ring is practically distinguishable".
- **Direct (primary) and ghost (secondary) images** of the disk: the ghost image is the one that wraps under/over the hole; he draws isoradial curves for r = 6, 10, 20, 30 M and r = ∞ at inclinations 30°, 10° (Figs. 5–6, 60° and 80° from the pole in the plots), and shows the secondary image of the disk reduces to a nearly circular line at b ≈ 5.25 M just above b_c.
- **Flux and redshift:** F_S(r*) = (3MṀ/8π) (1/((r*−3) r*^{5/2})) [√r* − √6 + (√3/3) log{ ((√r*+√3)(√6−√3))/((√r*−√3)(√6+√3)) }] (Page–Thorne, eq. 15), maximum at r* ≈ 9.55 with (8π/3MṀ)F_S,max ≈ 1.146×10⁻⁴; most of the radiation from r ≈ 6–30 M. Observed bolometric flux F_0 = F_S/(1+z)⁴ (Ellis 1971: gravitational + Doppler + time dilation + solid angle), with **1 + z = (1 − 3M/r)^{−1/2} (1 + (M/r³)^{1/2} b sin θ_0 sin α)** (eq. 19).
- Result: the approaching side is blueshifted and brighter (the Doppler blueshift can exceed the gravitational redshift); Figs. 9–10 are contours of F_0/F_S,max (the maximum within the plotted area at 10° is 2.62 and F_0 = 2.10 is the highest contour drawn); Fig. 11 is the "simulated photograph" (a grainy dotted black-and-white image; James et al. 2015 call this "pioneering work"), with the lopsided bright left side and the secondary image above the shadow.

## Numerical check I did (not from the paper)
- Integrating the null geodesic numerically (Simpson, pure Python, validated against the weak-field limit 4M/b + 15πM²/(4b²)): b_c = 5.196152 M. **The paper prints b_c = 5.19695 M**; that is 0.015 % high (a typo or rounding; 3√3 = 5.196152).
- The deflection of a ghost-type ray with total azimuth 2π (μ = π) occurs at b = 5.357 M exactly; eq. 7 gives 5.347 M; the text says "b₁ = 5.341 M". For n = 1 extra circuit the exact value is b_c + 0.00028 M = 5.19643 M, matching eq. 7 and the paper's "0.00028 M" for the next ring. So eq. 7 is fine near b_c and the quoted 5.341 M is slightly off. Both are ~0.2–0.3 % effects in a 1979 paper; irrelevant to the post but worth knowing if we reproduce the figure.

## Relevance
- Historical anchor: this is the "modern-era" ancestor of our thin-disk render; James et al. 2015 cite it as the pioneering such simulation (their text says a modern colour version is their Fig. 15c). The e^{−π} ring-ratio in Johnson et al. 2020 comes from this analysis (Luminet's per-half-orbit factor e^{−π} → per full circuit e^{−2π} on the impact-parameter offset).
- Oracle candidates for our Schwarzschild/NT renders: b_c = 5.196152 M (shadow edge), the 1 + z formula (eq. 19) for g of a Keplerian ring with the observer at inclination θ_0, and F_S(r*) (the Page–Thorne profile we already use; to compare with `--profile nt`).
