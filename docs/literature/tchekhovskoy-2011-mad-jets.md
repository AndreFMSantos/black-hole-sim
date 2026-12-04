---
title: "Reading notes: Tchekhovskoy, Narayan & McKinney 2011, MNRAS 2011 (arXiv:1108.0412v2) (Efficient jets from MAD accretion)"
created: 2026-11-22
tags: [black-hole-sim, literature, reading-notes, grmhd]
---

# Tchekhovskoy, Narayan & McKinney 2011, *Efficient Generation of Jets from Magnetically Arrested Accretion on a Rapidly Spinning Black Hole* (arXiv:1108.0412)

PDF: `data/papers/grmhd/tchekhovskoy-2011-mad-jets.pdf` (6 pp). Status: **read in full on 2026-11-22** (figure panels judged from captions).

## Result
- 3D, non-radiative GRMHD with **HARM** (Gammie, McKinney & Tóth 2003), Kerr–Schild horizon-penetrating coordinates, outer boundary 10⁵ r_g.
- Energy outflow efficiency η = (⟨F_M⟩ − ⟨F_E⟩)/⟨F_M⟩ (their eq. 5): **a = 0.5: η ≈ 30 ± 5 %; a = 0.99: η ≈ 140 ± 15 %**. η > 100 % can only come from the hole's spin (Penrose–Blandford–Znajek): the first unambiguous GRMHD demonstration in an astrophysically plausible set-up (their claim).
- BZ power P_BZ = (κ/4πc) Ω_H² Φ_BH² f(Ω_H), κ = 0.053 (split monopole) or 0.044 (parabolic); f = 1 up to a ≈ 0.95; 6th-order f ≈ 1 + 1.38(Ω_H r_g/c)² − 9.2(Ω_H r_g/c)⁴ above. For their run: φ_BH ≈ 47, ⟨φ_BH²⟩ ≈ 47², η_BZ ≈ 135 %, κ = 0.044, magnetization Υ ≈ 9.5.
- Run history for a = 0.99: accretion starts at t ≈ 2000 r_g/c, Ṁ saturates by ≈ 4000, the horizon flux φ_BH saturates at ≈ 6000 r_g/c; runs to > 30 000 r_g/c without the high efficiency fading. Flux eruptions give quasi-periodic dips in Ṁ and φ_BH (suggested origin of QPOs); accretion never fully halts in 3D.

## Set-up (what makes it MAD)
- Chakrabarti/De Villiers–Hawley equilibrium torus, r_in = 15 r_g, pressure maximum at r_max = 34 r_g, h/r ≈ 0.2 there, density 1 (arbitrary units).
- The trick: a **much larger poloidal flux** than the usual loop. Flux function Φ = r⁵ρ² normalised for constant β, then a second function Φ₂ from ∫B_r dA, with min β = 100; the loop is centred at r ≈ 300 r_g. Their words: a "convenient trick" to reach the MAD state within the time a simulation can run; in nature flux would come from > 10⁵ r_g over a very long time.
- Resolution 288 × 128 × 64 (r, θ, φ) for the fiducial; doubled in φ at t = 14 674 for A0.99fh; ∆φ = π also tried; efficiencies agree within errors (their convergence check). Density floor ρ_floor c² = p_mag/ξ_max, u_floor = 0.1 ρ_floor c²; ξ_max = 25 or 250 gave little difference; floor contributions are removed from the flux calculation.

## Relevance to black-hole-sim
- Gives a definite **independent benchmark for our own AthenaK MAD run** (22g, a = 0.94, 2.1 M cells): the BZ scaling η ∝ Φ_BH² Ω_H² and the saturation of φ_BH ≈ 47 (in their normalisation, φ_BH = Φ_BH/√(⟨Ṁ⟩ r_g² c)) are quantities we could measure from our dumps and compare. Not done yet.
- Our MAD resolution is lower than theirs per decade of radius in φ (to be checked against `physics/22g-run-own-grmhd`); worth stating the limitation when saying "our MAD".
- Cite for "MAD can extract spin energy (η > 100 % at a = 0.99)", not for the visual appearance.
