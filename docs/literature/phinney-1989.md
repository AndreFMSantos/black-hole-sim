---
title: "Reading notes: Phinney 1989, IAU Symp. 136, 543 (Manifestations of a massive black hole in the Galactic Center)"
created: 2026-11-22
tags: [black-hole-sim, literature, reading-notes, tde, classics]
---

# Phinney 1989, *Manifestations of a Massive Black Hole in the Galactic Center*, in *The Center of the Galaxy* (ed. M. Morris), IAU Symp. 136, 543–553

PDF: `data/papers/tde/phinney-1989-manifestations-massive-bh-galactic-center.pdf` (11 pp, ADS scan, **no text layer**). Status: **read in full on 2026-11-22 from the page images** (all 11 pages viewed; equations transcribed by eye: copy them from the PDF before using them).

## What it is
A deliberately sceptical review: is a ~10⁶ M_sun black hole at the Galactic Center needed? It argues that the evidence (stellar kinematics, gas kinematics, the 1740.7-2942 hard source, the 511 keV line, the UV source, Sgr A* radio source, proper motion) is circumstantial, lists what would convince a sceptic, and discusses stellar collisions ("demolition derby", sec. 3.2), relaxation (sec. 3.3), black-hole growth (sec. 5) and the fate of gas (sec. 6). Conclusion: unless most of the cooling gas is ejected, a ≳ 10⁵ M_sun hole is hard to avoid; "The black hole, if present, is well disguised, but could shine forth at any time." Not a tidal-disruption paper as such, but **Section 5.1 contains the debris-energy argument**, which answers my earlier worry ("check it contains the argument before citing it for TDE streams").

## Section 5.1 (the part we cite)
- Disruption when the star passes within d_dis = R_*(k/f)^{1/6}(M_p/M_*)^{1/3} (eq. 5.1.1; k/f ≈ 0.3 convective, 0.02 radiative); tides are dynamical, and the envelope starts to be overwhelmed already at d ~ 2(M_p/M_*)^{1/3} R_*.
- The mean specific energy of the debris is lowered by about GM_*/R_* ≡ v_esc²/2, but the **dispersion Δε is much larger**, Δε ~ (G M_p/d)(R_*/d) ~ (G M_*/R_*)(M_p/M_*)^{1/3} (from Lacy et al. 1982). Roughly half the mass is unbound, ejected at ~(M_p/M_*)^{1/3} v_esc; the other half is bound with apocentre radii as small as r_a ~ R_*(M_p/M_*)^{2/3}.
- Since ε = 0 is not special, **dM/dε should be roughly constant** (~ M_*/Δε) near −ε = G M_p/r_a ≈ 0, and the fall-back time is T = π(r_a³/2GM_p)^{1/2}; hence (eq. 5.1.2) **dM/dT ≃ (dM/dε)(GM_p)^{2/3} T^{−5/3}** (his text gives the intermediate chain dM/dT = dM/dε · dε/dr_a · dr_a/dT; the prefactor must be read from the PDF). He notes "This differs from Rees 1988, who gave Ṁ ∝ T^{−5/2}". (This is the origin of the now-standard T^{−5/3} fall-back law as I understand the later literature; the later literature itself I have not read.)
- Understanding of accretion is "inadequate to tell whether the black hole captures most of this gas or ejects it in a wind"; accretion of only 10⁻³ M_6^{1/3} of the disrupted material would suffice to unbind the rest.
- Rate (eq. 5.2.2): Ṁ_dis ~ 0.2 (σ³/G)(d_dis/r_f) ~ 10⁻³ σ_80⁴ M_6^{−0.8} M_sun yr⁻¹ (loss-cone filling outside r_f ≃ 0.3 r_h (σ/v_esc)^{8/9} M_6^{4/27}); may be ~10 M_6^{1.1}× lower if stellar collisions flatten the density inside 0.3 pc.
- Eddington limit for a captured star: a 10⁶ M_sun hole would stay Eddington-limited for ~10 ε^{3/5} M_6^{−2/5} yr as it accretes the debris with radiative efficiency ε; a mean time between captures ≥ 10⁴ η yr, probably 10⁴–10⁵ yr (so the disruption duty cycle is ≲ 3 %).
- "Skeptics ... would be convinced ... if the UV luminosity rose to ≳ 10⁴² erg s⁻¹ for more than a month (ruling out a supernova)" if the hole tidally disrupts a star.

## Consequences for black-hole-sim
- **Citation for our tidal-stream clip:** cite Phinney 1989 for "approximately flat dM/dε ⇒ fall-back ∝ T^{−5/3}" and for the specific-energy spread Δε, not for the GR/Kerr orbit dynamics (we integrate exact Kerr geodesics). Rees 1988 (not obtained, paywalled) is the usual first citation for tidal disruption of stars by supermassive holes; I have only Phinney's statement about it.
- Our "tidal stream falls in" is a **test-particle gravity-only** model; the debris energy distribution we assume has not been checked against this flat-dM/dε statement. To check in `physics/42-debris-test-particles`: how the stream's energies are drawn.
- Nothing here constrains the video; only wording if the stream's energy spread is described.
