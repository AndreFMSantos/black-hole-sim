---
title: "Reading notes: Stone et al. 2024, AthenaK (arXiv:2409.16053)"
created: 2026-11-22
tags: [black-hole-sim, literature, reading-notes, grmhd, cost]
---

# Stone, Mullen, Fielding, Grete, Guo, Kempski, Most, White & Wong 2024, *AthenaK: A Performance-Portable Version of the Athena++ AMR Framework* (arXiv:2409.16053v1)

PDF: `data/papers/grmhd/stone-2024-athenak.pdf` (29 pp). Status: **read in full on 2026-11-22** (sections 1–6; acknowledgements and the reference list not read; figures judged from captions; two PDF syntax warnings from poppler did not affect the text).

## What the code is (as relevant to us)
- Kokkos rewrite of the Athena++ block-based AMR framework (MeshBlocks grouped into MeshBlockPacks to cut kernel launches); physics chosen at run time from the input file; BSD-3 licence; all data stay on the device except for output.
- **Cartesian coordinates only.** No 2D axisymmetric runs, no spherical grids. GRMHD uses Cartesian Kerr–Schild (CKS, Visser 2007) with √−g = 1, i.e. a full 3D grid (our "mesh" of cells is a 3D Cartesian box with nested refinement, not an (r, θ, φ) grid; compare Narayan 2012/Tchekhovskoy 2011 with HARM on spherical grids).
- **Angular momentum is not conserved to machine precision** (unlike HARM), because the scheme is Cartesian (their statement, Sec. 3.6).
- GRMHD uses the HARM "trick" of subtracting ρu^t from the energy equation, the Kastaun et al. 2021 C2P solver (shared with SRMHD), constrained transport on face-centred fields, and **first-order flux correction (FOFC)**: if a cell's density or pressure would go negative, its fluxes are recomputed at first order with the LLF solver; claimed to cut the need for floors "significantly" in GRMHD accretion runs.
- **Excision:** inside r ≤ ½(r_H,outer + r_H,inner) the primitives are reset to floor values (ρ_excision, p_excision, ũ^i = 0).
- Reconstruction: PLM, PPM4, PPMX, WENOZ (always on primitives; characteristic reconstruction not implemented). Riemann: LLF, HLLE, HLLC, HLLD, Roe. Time: RK1–RK4 SSP. CFL ≤ 1/N_dim typically.

## Validation shown
- GR tests: Bondi accretion on Schwarzschild in CKS (second-order convergence with RK2+PLM+HLLE; cubic domain of 20 M, a = 0); **Blandford–Znajek monopole test** (a = 1/2, σ_c = 100, 256×256×128 cells over [−10,10]²×[0,10] M, 10 M): Ω_field/Ω_H recovers the expected ½, compared with iharm3d.
- **SANE EHT code-comparison run** (Porth et al. 2019): Fishbone–Moncrief torus r_in = 6, r_max = 12, a = 15/16, weak poloidal loop, γ = 4/3, 4 % pressure perturbation, run to 10⁴ M; their Fig. 14 overlays Ṁ and φ_BH/√|Ṁ| on the 128³ results of the other codes. They warn that most of the other codes use logarithmic radial grids so a 1 : 1 comparison with the CKS grid is "less straightforward". **This is the same kind of run as our SANE (a = 0.9375 in `physics/43`) and the only published AthenaK validation of it.**
- Radiation GRMHD module exists (tilted 45° Chakrabarti torus, a = 15/16, N_level = 2 geodesic grid with 42 angles, nested SMR) — shown only as a production example; we do not use it.
- Test-particle module with a GR pusher (Bacchini et al. 2019): not used by us (our debris particles are our own code).

## Performance numbers (relevant to the cost estimate of a richer disk)
- Table 1 (cell updates per device-second, Mzcps, 3D linear-wave test on a uniform mesh, 128³ blocks on CPUs, 512×256×256 grid tiled with 128³ blocks on GPUs): NVIDIA A100 hydro 614, MHD 298; V100 298/158; H100 677/290; Grace Hopper 1077/565; AMD MI250 405/190; Apple M1 Pro (8 cores) 34/11; Xeon Gold 6326 (32 cores) 63/33.
- **Table 2:** GR-MHD **120 Mzcps on an A100**, 227 on Grace Hopper, 12 on the Xeon; GR-hydro 281 (A100); rad-GR-hydro 109 (A100). The paper says 120 Mzcps for GRMHD on an A100 "is comparable to the performance reported for the highly optimized H-AMR code (Liska et al. 2022)". **So the value I had marked "unverified, from a research summary" in the cost note is confirmed (Table 2), with these caveats:** it is a 3D shocktube test on a uniform mesh with large blocks, not a production accretion run with AMR and floors; the text I read does not state the floating-point precision (presumably double).
- Block size matters strongly: on an A100, shrinking MeshBlocks from 128³ to 64³, 32³, 16³ at fixed grid drops hydro from 614 to 413, 242, 126 Mzc/s ("running small problems on GPUs is not an effective use of resources"). Implication: our own 8.35 Mzcps (RTX 5080, double, 2.1 M cells) is not directly comparable: small problem, consumer FP64.
- AMR overhead on GPUs: a 2D MHD blast wave runs at 181 Mzcps uniform vs 141 Mzcps with AMR (≈ 20 % overhead) but AMR needs only 18 % of the wall-clock (5.4× faster) for the same effective resolution.
- Weak scaling: ~80 % parallel efficiency on 65 536 GPUs (Frontier, hydro and MHD); on Perlmutter ~70 % at 4096 GPUs after a drop at small node counts. The compute-cost law of the project cost estimate (H-AMR, (h/r)^-5…-6) is not from this paper.

## Consequences for black-hole-sim
1. **Cost estimate:** the A100 GR-MHD figure (120 Mzcps) is the paper's Table 2 number, caveats above; the 35 Mzcps KHARMA figure still comes from elsewhere (not in this PDF).
2. **Suggested wording** for our own GRMHD: "AthenaK (Stone et al. 2024), Cartesian Kerr–Schild with nested refinement, FOFC, excision inside the horizon; angular momentum is not conserved to machine precision". (How our own converter and ray tracer treat the Cartesian CKS mesh was not re-checked while reading this paper.)
3. **Candidate validation to run ourselves:** reproduce the Porth et al. SANE comparison quantities (Ṁ(t), φ_BH/√|Ṁ| for a = 15/16 torus r_in = 6, r_max = 12, t = 10⁴ M) with our own SANE setup and compare with their Fig. 14 and Porth et al.'s figures (note for the Porth reading). Not done.
4. They advise reading Stone et al. 2020 (Athena++ paper, S20) for the AMR/MHD algorithms; not in `data/papers/`.
