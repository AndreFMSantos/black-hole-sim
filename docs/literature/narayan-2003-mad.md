---
title: "Reading notes: Narayan, Igumenshchev & Abramowicz 2003, PASJ 55, L69 (Magnetically arrested disk)"
created: 2026-11-22
tags: [black-hole-sim, literature, reading-notes, grmhd]
---

# Narayan, Igumenshchev & Abramowicz 2003, *Magnetically arrested disk: an energetically efficient accretion flow* (astro-ph/0305029)

PDF: `data/papers/grmhd/narayan-2003-magnetically-arrested-disk.pdf` (4 pp, a Letter). Status: **read in full on 2026-11-22.** It is an analytic, Newtonian-style argument plus a Schwarzschild energy bookkeeping, not a simulation paper.

## What it says
- Model originally due to **Bisnovatyi-Kogan & Ruzmaikin 1974, 1976**; confirmed by 3D MHD simulations of radiatively inefficient flows (Igumenshchev & Narayan 2002; Igumenshchev, Narayan & Abramowicz 2003, "Model B"). The name "MAD" and the efficiency argument are from this paper.
- Mechanism: accreting gas drags a poloidal field to the centre; the accumulated field is dynamically dominant and disrupts the axisymmetric flow at a magnetospheric radius R_m = r_m R_S. Inside r_m the gas falls in as blobs/streams diffusing through the field (interchange + reconnection) at v_r = ε v_ff, with ε ≈ 0.1 in the simulations (probably an overestimate: numerical resistivity) and 10⁻²–10⁻³ from reconnection estimates (v_diff ~ α_R (λ_m/R_m) v_A). The black hole "wants the plasma but not the field" (Punsly), so the flux stays outside.
- Estimates: B_z ∼ 1.5×10⁵ ε_-2^{-1/2} m_8^{-1/2} ṁ^{1/2} r^{-5/4} G; r_m ∼ 8.2×10³ ε_-2^{2/3} m_8^{-2} ṁ^{-2/3} (Φ/0.1 pc² G)^{4/3} (their eq. 2). A flux of 0.1 pc² G (an ISM-scale coherent patch) would put the disruption radius very far out; even a small fraction of that flux would still produce a MAD "given enough time".
- Efficiency: no free-fall region inside the ISCO because the field arrests the gas down to the horizon. For a **non-rotating** hole they get η_rad = 0.4375 f_disk + f_jet and η_energy = 1 − 0.5625 f_disk (about half of the rest mass or more returns to infinity). Reference points quoted: thin disk a = 0, η_rad = 0.057; Thorne's limiting Kerr (a ≈ 0.998), η_rad ≈ 0.30.
- Analogy with the Geroch–Bekenstein engine (the field as the wire: efficiency 1 − √(1 − 1/r) for lowering to radius r). The old objection (Gibbons: no wire survives the tides) is bypassed by a field topology like this one (Znajek).
- Caveats stated by the authors: assumes the field-dragging is efficient (not obvious for radiatively efficient, neutral, thin disks: ambipolar diffusion or turbulent diffusivity may let the field slip) and that the inner gas moves slowly; the opposite-polarity case (field reversals) is only mentioned.

## Relevance to black-hole-sim
- It defines the term our docs use ("MAD") and the physical reason a MAD differs visually from a SANE: a dynamically dominant field, strong ordered flux at the horizon, blobs/streams inside r_m. **For the post:** attribute the idea to Bisnovatyi-Kogan & Ruzmaikin (1974, 1976) and the name to this paper.
- Nothing in it is directly comparable with our numbers (no simulation, no spin dependence), so it does not need an oracle in the code.
