---
title: "Reading notes: Porth et al. 2019, 2019 (The Event Horizon GRMHD Code Comparison Project, arXiv:1904.04923)"
created: 2026-11-22
tags: [black-hole-sim, literature, reading-notes, grmhd, validation]
---

# Porth et al. 2019 (EHT Collaboration), *The Event Horizon General Relativistic Magnetohydrodynamic Code Comparison Project* (arXiv:1904.04923v2)

PDF: `data/papers/grmhd/porth-2019-ehtc-grmhd-code-comparison.pdf` (51 pp). Status: **read** on 2026-11-22: sections 1–6 and the start of 7 read in full, except the long figure-only stretches (figures judged from captions), the author/affiliation block and the reference list; **Appendices A–D (from line ~2229 of the text extraction) were not read**, only located. Where I cite an appendix below it is through the main text.

## What it is
Nine GRMHD codes (Athena++, BHAC, Cosmos++, ECHO, H-AMR, iharm3D, HARM-Noble, IllinoisGRMHD, KORAL) run the **same SANE benchmark** at 96³, 128³, 192³ in the domain of interest (plus BHAC 256*, 384, and H-AMR at 1608×1056×1024) and compare a fixed set of diagnostics. Conclusion: the codes agree within temporal variations at high resolution; the spread in mean accretion rate is ~1.7 between lowest and highest; "the community of GRMHD codes is mature, capable, and consistent on these test problems".

## The benchmark set-up (the one our SANE follows in spirit, see also Stone+2024 Fig. 14)
- Kerr a = 0.9375; Fishbone–Moncrief/Kozłowski constant-ℓ torus with r_in = 6 M, r_max = 12 M; γ̂ = 4/3; single weak poloidal loop A_φ ∝ max(ρ/ρ_max − 0.2, 0), 2p_max/(B²)_max = 100; 4 % white-noise pressure perturbation (X_p uniform in [−0.02, 0.02]); floors suggested ρ_fl = 10⁻⁵ r^{−3/2}, p_fl = (1/3)10⁻⁷ r^{−5/2}; domain r ∈ [r_h, 50], t up to 10⁴ M; the diagnostics average over t ∈ [5000, 10 000] M and over θ ∈ [π/3, 2π/3] for disk quantities.
- Horizon-penetrating fluxes: Ṁ, Φ_BH = ½∮|*F^{rt}|√−g dθdφ, L̇, Ė; normalised "MAD parameter" φ = Φ_BH/√Ṁ. **Their critical value φ_max ≈ 15 "in the units adopted here"** (spin 0.9375, H/R ≈ 0.3; Tchekhovskoy 2012); SANE runs have φ ∼ few (0.5–6 across codes/resolutions in Table 2; "φ ≃ 2" for their benchmark in the outlook).
  - **Units warning for our φ_BH check:** Tchekhovskoy+2011 and Narayan+2012 quote the MAD threshold as ≈ 50 (Gaussian units), Porth quotes ≈ 15 with a 1/√4π absorbed in B. My conversion check: 50/√(4π) = 14.1, consistent with ≈ 15. So when I compute φ_BH from our dumps I must state which unit system, and compare to 15 (Heaviside–Lorentz, AthenaK's convention likely, to be checked in the code/input) or 50 (Gaussian). **This reconciliation is mine, not in the papers.**

## Convergence findings (numbers)
- Table 2 (time-averaged, 5000–10 000 M): spread across codes (max/min) shrinks from 96³ to 192³: ⟨Ṁ⟩ 3.9 → 1.8, ⟨Φ_BH/√Ṁ⟩ 17 → 2.8, ⟨L̇/Ṁ⟩ 1.45 → 1.25 (angular momentum flux is the most robust, ≈ 1.9–2.1), ⟨(Ė−Ṁ)/Ṁ⟩ 7.1 → 1.4 (≈ 5 % of Ṁ at high res). At 192³: ⟨Ṁ⟩ = 0.13–0.24 (code units), ⟨φ⟩ = 0.5–1.4.
- A critical mid-plane proper resolution Δθ_p ≈ 0.0125–0.25 M [as printed; the exact range reads oddly in the text] below which Ṁ and Φ_BH converge to the same answer.
- **MRI quality factors** (BHAC): Q^(r,θ,φ) averages ≈ (2.9, 3, 14) at 96³, (3, 3.8, 17) at 128³, (7.3, 7.9, 19.7) at 192³, (21.3, 24.5, 40.9) at 384³; H-AMR 1056: ≥ (120, 100, 190). Criteria quoted: Q(z) ≥ 10, Q(φ) ≥ 20–25 (Hawley+2011, 2013); Q(z)Q(φ) ≥ 200–250; Sano+2004 six cells for the saturation level. **Only the highest-resolution PPM runs keep the MRI turbulence alive to the end**; low-resolution BHAC forms an unphysical "mini-torus". For the Cartesian runs the Q factor drops below six at r ~ 10 M and the disk magnetisation falls to ~0.01 inside r ~ 10 M (vs 0.04–0.1 for the spherical runs), attributed to the coarse resolution near the hole.
- Disk expansion (⟨r⟩ barycentre) converges around 192³; the Maxwell-stress α and the magnetisation keep rising with resolution up to ~1024³ (β⁻¹ up by ×3 from lowest to highest), confirming Shiokawa+2012 (to N_θ = 384) by ×2.75. α(r) ≈ 3× lower than the stress-to-pressure shown by β⁻¹; no stress edge at the ISCO (r_ISCO = 2.04 M for a = 0.9375).
- Scale height H/R = 0.25–0.3 recovered by all codes over r_KS ∈ [10, 50]; rotation law ≈ r^{−1.75} (steeper than Keplerian); disk B ∝ r⁻¹ (toroidal dominance).
- Jet-disk boundary σ = 1: only recovered by all codes at high resolution; polar angle 10°–15° at r = 50 M with a spread of ~5° (2.5° around the mean at high res); funnel wall follows the paraboloidal BZ shape (κ = 1); Nakamura+2018 find κ = 0.75 for higher φ.
- Variability: emission proxy L ∝ ∫ρ³p⁻² exp(−C(ρ²/(B²p))^{1/3})√−g with C = 0.2 (validated against a BHOSS GRRT 230 GHz light curve scaled to Sgr A*, 3.4 Jy at i = 60°, T_i/T_e = 3); PSD of L ≈ red noise β ≈ 2 with steepening at f ≈ 0.1/M; Ṁ PSD flatter (β ≈ 1 below f ≈ 0.01/M); **rms–flux relation k = RMS/⟨Ṁ⟩ → ≈ 1.3** (1.2–1.6 across all codes). ISCO frequency for this spin f₀ = 0.041/M (8 minutes for Sgr A*; 1 h ≈ 180 M).
- Boundary and floor systematics: outflow boundary near the torus edge (r = 50) shrinks the torus (Athena++, iharm3D, KORAL); excised polar caps with open boundaries leak B^r flux (Cosmos++, HARM-Noble at medium resolution lost the magnetised funnel); floor treatments change the funnel plasma-β/σ a lot but the jet opening angle only a little ("the plasma parameters of the Poynting dominated jet region should not be taken at face value"). The EHT library (43 simulations) was built with iharm3D, KORAL, H-AMR and BHAC.

## Consequences for black-hole-sim
1. **Reference points for our SANE (a = 0.9375, AthenaK, CKS):** Ṁ(t) and φ(t) histories against Porth's Table 2/Figs. 2–4 and Stone+2024's overlay, same torus parameters, 10⁴ M. We do not know yet that our setup equals theirs (r_in, r_max, loop, perturbation): check `physics/43` and the AthenaK input.
2. **Resolution caveat for a Cartesian CKS mesh:** Porth's two Cartesian runs (BHAC Cart., IllinoisGRMHD) are the ones that under-resolve the MRI at r ≲ 10 M and show low inner magnetisation. Our meshes are Cartesian with nested refinement and 1.2–2.1 M cells (far below 192³ ≈ 7 M of the domain of interest in the spherical runs, though the cell counts are not comparable); the post should not claim convergence. **Measure Q(θ), Q(φ) from our dumps** (needs B, ρ, Ω on the mesh) if the data allow; Narayan+2012 gives the same Q criteria.
3. Suggested wording: our results are "one realisation at modest resolution of the standard benchmark class"; time-averaged Ṁ and φ between codes vary by factors of 2–4 at 96³–128³ in the code comparison, so absolute numbers (Jy, Ṁ) are tuned by `--munit` anyway (we scale M_unit to 2.4 Jy at Sgr A*).
4. The rms–flux k ≈ 1.3 and the red-noise PSD are cheap checks on our light curve from the 489-frame LT clip / SANE dumps (flux vs time at fixed i): **not done**; the LT clip is tilted, so it is not the benchmark case.

## Not covered / not read
- Appendices A–D (Q-factor details, rescaled profiles, stress coordinate dependence): not read.
- No MAD comparison (explicitly deferred to future work; they cite White+2019 for MAD resolution difficulties).
