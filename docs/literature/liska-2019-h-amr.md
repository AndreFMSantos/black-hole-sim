---
title: "Reading notes: Liska et al. 2022, ApJS (H-AMR, arXiv:1912.10192v3)"
created: 2026-11-22
tags: [black-hole-sim, literature, reading-notes, grmhd, cost]
---

# Liska, Chatterjee, Issa, Yoon, Kaaz, Tchekhovskoy et al., *H-AMR: A New GPU-accelerated GRMHD Code for Exascale Computing With 3D Adaptive Mesh Refinement and Local Adaptive Time-stepping* (arXiv:1912.10192v3, 27 Oct 2022 version)

PDF: `data/papers/grmhd/liska-2019-h-amr.pdf` (22 pp; the file name keeps the 2019 arXiv id, the content is the v3 of October 2022). Status: **read in full on 2026-11-22** (text, tables; figures from captions; reference list skimmed).

## What it is
GPU (CUDA) GRMHD code descended from HARMPI/HARM2D (Gammie, McKinney & Tóth 2003). Spherical logarithmic grid with 3D AMR in each dimension independently, static mesh refinement (external and internal) near the pole to avoid cell squeezing, **local adaptive timestepping (LAT)**. HLLE (also HLLC, HLLD), PPM reconstruction, VL2-like predictor–corrector, constrained transport, entropy-based fallback for the conserved-to-primitive inversion, floors b²/ρ < 50, b²/u_g < 750 (Kerr–Schild, jet-drift-frame mass injection). >40 000 lines of C and >10 000 lines of CUDA; single GPU V100 ≈ 1.0×10⁸ zone-cycles/s on a 150³ uniform block.

## Cost law and numbers (what the project's cost estimate quoted)
- **Confirmed (Sec. 1):** cost scales as **(h/r)⁻⁵ with AMR** and **(h/r)⁻⁶ without** (derived in Sec. 3.4 / 3.5 reasoning: ×10 resolution per dimension, ×30 more timesteps, ×100 longer for the viscous time t_visc ∝ (h/r)⁻²). "A thin, tilted disk would increase the cost of a simulation by a factor of 10⁵–10⁶" in going from a typical thick h/r ≈ 0.3 low-luminosity disk to a thin h/r ≈ 0.03 quasar disk misaligned by ~1 rad.
- **Table 2 (hardware cost, V100 GPU-hours):** TD-4608 (tilted thin disk, h/r = 0.02, a = 0.94, 65° tilt, toroidal β ≈ 10; effective 13 440 × 4608 × 8192, 12–22×10⁹ cells, 1.5×10⁵ r_g/c, 5400 V100 GPUs) **3.8×10⁶ GPU-h** ("around 4 million" in Sec. 7); TD-1728 (aligned thin disk, 0.44×10⁹ cells, 10⁵ r_g/c, 128 GPUs) 3.3×10⁴ GPU-h; **EHT-192** (thick disk, 304×192×192 = 9.2×10⁶ cells, 10⁴ r_g/c, 1 GPU, no AMR) **18 GPU-h**; EHT-2304 (thick, 22×10⁹ cells, 6000 GPUs) 1.1×10⁶ GPU-h. Total speed-ups vs a 20-core Skylake: 83 (EHT-192), 208 (EHT-2304), 2.3×10⁴ (TD-1728), 1.9×10⁵ (TD-4608).
- **An earlier estimate in this project said "about 5 million GPU-hours" for the tilted disk: wrong (3.8–4 million). Corrected.**
- Their reference for ordinary EHT-library runs: ~192³ cells in ~18 V100 GPU-hours. Order-of-magnitude comparison with ours (no more than that): our MAD run is 2.1×10⁶ cells, 10⁴ M, 22.7 h on one RTX 5080 in double (≈ 22.7 GPU-h on a consumer card), i.e. the same decade of GPU-hours as their 18 V100-h for 4× more cells; plausible, not a like-for-like benchmark.
- Weak scaling: ~80 % efficiency on 5400 GPUs for a simple 150³-per-GPU case; 60 % for the complex AMR grid; LAT lowers raw scaling to ~35 % but speeds the run up by ~9×, so ~200 % effective. Memory: a 16 GB GPU holds ~256³ cells (consistent with the 3.3 KB/cell we measured: 16 GB / 3.3 KB ≈ 4.8 M cells ≈ 170³ in double: **our figure is ~4× smaller per GPU than their 256³**; possible reasons not investigated).
- Performance caveat (Sec. 4.4): efficiency stays near maximal only for ≳ 125³ cells per GPU; 50³ per GPU gives ~40 % of peak; blocks ≳ 50³ cells are needed to keep MPI from dominating; ≳ 15 blocks per GPU for load balancing.

## Physics results (not our results, but relevant to the LT clip)
- A thin (h/r = 0.02), strongly tilted (65°) disk **tears** into independently precessing sub-disks; the innermost sub-disk intermittently aligns with the black-hole spin (Bardeen–Petterson) even with no initial poloidal flux; a ≳ 4 tearing cycles seen; the thin disk made **no jets**. (Fig. 10: tearing at t ≈ 47 500 r_g/c, inner sub-disk ~20 r_g.)
- Our tilted run (15°, thick SANE torus) precesses as a rigid body; that is the standard behaviour for thick tori and is **not** what a thin disk would do (it would warp/tear and align). The LT clip caption says "the whole disk precesses as one body": consistent with a thick torus, but should say "thick torus" if the post uses it for general claims. (I have not read the original rigid-precession literature, e.g. Fragile et al. 2007: still a candidate to fetch.)

## Resolution criteria quoted
- ≥ 20 cells per MRI wavelength, 25–30 cells per scale height (TD-4608). Porth et al. 2019 found even 384³ insufficient to converge α for MAD-type flows (their words in the introduction), which contrasts with the 192³ EHT-library runs.

## Not covered
- No radiation module results (deferred), no two-temperature thermodynamics here. No numbers for thick h/r ≈ 0.1 disks specifically, so my h/r ≈ 0.1 estimate in the cost note remains our own extrapolation from the (h/r)⁻⁵…⁻⁶ law.
