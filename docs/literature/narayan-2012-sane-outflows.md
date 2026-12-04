---
title: "Reading notes: Narayan, Sądowski, Penna & Kulkarni 2012, MNRAS (arXiv:1206.1213v2, 2012) (ADAF SANE and MAD, non-spinning, outflows)"
created: 2026-11-22
tags: [black-hole-sim, literature, reading-notes, grmhd]
---

# Narayan, Sądowski, Penna & Kulkarni 2012, *GRMHD simulations of magnetized advection-dominated accretion on a non-spinning black hole: role of outflows* (arXiv:1206.1213)

PDF: `data/papers/grmhd/narayan-2012-sane-nonspinning-outflows.pdf` (22 pp). Status: **read in full on 2026-11-22** (text to the end of the discussion; reference list skimmed; figures judged from captions).

## What the paper is
Two very long HARM runs (a = 0, Γ = 5/3, no radiation): **ADAF/SANE** (200 000 M) and **ADAF/MAD** (100 000 M). Question: how much mass is lost in outflows, and is the flow convective? Answer: out to r ≈ 100, little outflow (upper limit Ṁ_out ≈ 0.6 Ṁ_BH at r ≈ 100 for both; at r = 50: 0.07 SANE, 0.2 MAD), poor convergence of Ṁ_out in time (so these are upper limits), and no convincing convection (Høiland criteria stable for SANE, formally unstable in parts of the MAD but probably "frustrated convection").

## Definitions we can reuse (important for our wording)
- **SANE** ("standard and normal evolution") = field is just the agent of angular-momentum transport, no dynamical role. They get it with **eight alternating-polarity poloidal loops** (each loop the same flux, so the hole cannot gather net flux), min β ≈ 100 per loop; a purely toroidal field would avoid the MAD regime even better (Igumenshchev+2003 model A; McKinney+2012 A0.0BtN10).
- **MAD**: one poloidal loop centred at r = 300 (min β ≈ 50), same-sign flux accumulates. Diagnostic: φ_BH = (1/(2√Ṁ)) ∮|B^r| dA_θφ at the horizon; the flow is MAD once φ_BH reaches a critical value **≈ 50** (Tchekhovskoy+2011, 2012). In their SANE run φ_BH stays small except for one spike at t ≈ 140 000 M (a brief "detour" near the MAD limit).
- Torus: Polish doughnut, r_in = 10, extends to r ~ 1000, constant angular momentum inside r_break = 42 and 71 % of Keplerian outside; entropy p/ρ^Γ = 0.00766; Bernoulli −10⁻² to −10⁻³; grid 256 × 128 × 64, log-r then hyper-log near 10⁵; outer radius ~10⁵.

## Numerical-quality criteria (useful as an external yardstick for our runs)
- **MRI resolution quality factors** Q_θ = 2π|b_θ|/(Ω dx_θ √(4πρ)), Q_φ likewise; Hawley et al. 2011: Q_θ ≳ 10 and Q_φ ≳ 20, or Q_θ Q_φ ≳ 200, plus dx_φ/dx_r ≲ 4 near the midplane (Sorathia+2012: stricter, ≲ 2). Their SANE run has Q_θ Q_φ ≈ 200 (borderline sufficient); the MAD run Q_θ > 100, Q_φ ~ 50.
- **Inflow equilibrium radius**: t_visc(r) = r/|v_r| (midplane gas within one scale height); strict criterion t_visc(r_strict) = t_chunk/2 = t_tot/4, loose t_visc = t_chunk (= Penna+2010's t_tot/2). Table 1 (SANE): chunk 3000–6000 M → r_strict 19, r_loose 23; 6000–12 000 → 25, 43; 12 000–25 000 → 29, 45; … 100 000–200 000 → 86, 113. MAD (Table 2) reaches much further because v_r ≈ 0.1 v_ff: 170 (strict) after 50 000–100 000 M.
- At r = 100 in SANE: |v_r| ≈ 0.002 against v_ff ≈ 0.14, h/r ≈ 0.4, α ≈ 0.05 (v_r ~ α(h/r)² v_ff).
- Ṁ in the SANE run falls secularly with time (a consequence of the finite torus, not physics); they say a steadier Ṁ would need a different initial torus or continuous mass injection (Igumenshchev+2003).
- Binding-energy flux (1−e) is 2–3× larger in MAD than in SANE; angular momentum flux j is about an order of magnitude smaller in MAD (so a MAD barely spins the hole up).

## Method warnings
- Outflow must be measured on **time- and φ-averaged** streamlines with µ = ⟨T^t_p⟩/⟨ρu^p⟩ − 1 ≥ 0 (not on snapshots: turbulence makes half the gas move outward in any snapshot but it does not escape). The paper argues earlier "strong outflow" claims partly come from counting eddies in snapshots.

## Relevance and caveats for black-hole-sim (items to check, not done)
1. Our own SANE run (`physics/43`, 1.2 M cells, 10⁴ M) is **much shorter** than 200 000 M. By analogy with their Table 1, the **inflow-equilibrium region at t ≈ 10⁴ M is r ≲ 20–25 M** (the chunks 3000–6000 M and 6000–12 000 M have r_strict 19 and 25). The 230 GHz emission is dominated by r ≲ 20 M, so the images are probably in the converged zone, but this is a statement by analogy with a different code and torus: **measure it on our dumps** (v_r profile, t_visc) before writing it in the post as a fact.
2. φ_BH ≈ 50 is a **direct test of "our SANE is SANE and our MAD is MAD"**: compute φ_BH(t) from the dumps (B^r at the horizon, Ṁ from the mass flux). If our dumps include B, this is an afternoon's work and a strong figure for the post.
3. One can cite this paper for the SANE/MAD definitions and the eight-loop initial condition, and for "outflows are small inside r ~ 100".
4. They explicitly did not explore spin dependence; our runs are a = 0.94 (MAD) and tilted a = 0.94 (SANE): outside this paper's range.
