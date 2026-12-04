---
title: "Reading notes: James, von Tunzelmann, Franklin & Thorne 2015, CQG 32, 065001 (DNGR / Interstellar)"
created: 2026-11-22
tags: [black-hole-sim, literature, reading-notes]
---

# James et al. 2015, *Gravitational lensing by spinning black holes in astrophysics, and in the movie Interstellar* (arXiv:1502.03808)

PDF: `data/papers/design/james-2015-dngr-interstellar-cqg.pdf` (47 pp). Reading status: **read in full on 2026-11-22** (text, all appendices A.1–A.7; the reference list only skimmed; figures judged from captions, the PDF images were not inspected).

## Claims verified against the text
| Claim | Verdict | Where |
|---|---|---|
| The Interstellar disk is an artist's disk at a uniform T = 4500 K, black-body, physically thin, "marginally optically thick", not accreting | **Confirmed** | Sec. 4.1.1, p. 26 |
| Doppler and gravitational frequency shifts were left out of the film's disk | **Confirmed**, with the reason: the fully realistic image (Fig. 15c) is "exceedingly lopsided, with the hole's shadow barely discernible", judged unacceptable for a mass audience by Nolan and Franklin | Sec. 4.2, p. 26 |
| Film spin 0.6 instead of ~1 | **Confirmed**: spin slowed from a/M ≃ 1 (needed for the film's time dilation) to 0.6 "for visual purposes": the flattened left shadow edge, multiple disk images and off-centred disk "would be too confusing". All the other figures in the paper use a/M = 0.999 | Sec. 1.2 and 4.1.1 |
| Ray bundles, geodesic deviation | **Confirmed**: a slightly modified Pineault–Roeder (1970s) procedure, equivalent to the Sachs optical-scalar equations; each pixel carries an initially circular bundle that becomes an ellipse on the celestial sphere (δ+, δ−, angle µ) | Sec. 2.2, App. A.2 |
| Lens flare by PSF | **Confirmed**: convolution with a measured point-spread function (HDR photographs of a point source through the 35 mm / 65 mm lenses); a "veiling flare" look | Sec. 4.3.1 |

Nuance: the paper says the frequency-shift colour AND brightness changes were omitted from the movie; it shows both separately in Fig. 15b (colour only) and 15c (colour + brightness, I_ν ∝ ν³, Liouville). It does not say the shift was "omitted for technical reasons".

## Numbers worth quoting
- Doppler + ~20 % gravitational redshift: factors ≈ 1.5 (approaching side) and ≈ 0.4 (receding), disk speeds ≈ 0.55 c (Sec. 4.1.2).
- Camera at r_c = 74.1 M, θ_c = 86.56° for the paint-swatch disk (Fig. 13); disk radii 9.26 M to 18.70 M.
- Caustics (a = 0.999, camera r_c = 6.03 M, circular equatorial geodesic): primary caustic an astroid of 0.45° × 0.45°; secondary caustic 263° in φ0 and 72° in θ0. At r_c = 2.60 M the secondary wraps one full circuit and the tertiary more than six.
- Multiple galactic-plane images near the flat left shadow edge (r_c = 2.60 M): 3 between primary and secondary critical curves, 8 between secondary and tertiary. The count is independent of camera velocity (caustics depend only on camera position).
- Aberration (Fig. 12, r_c = 2.60 M, a = 0.999): relative to the prograde circular geodesic observer, the FIDO moves at −0.546 c and the static observer at −0.813 c; the shadow grows so much that the static observer sees it cover "somewhat more than half the sky". Candidate **independent check of our `--observer` modes** (static, FIDO, orbit, infall).
- Ray count/size: IMAX frame 23 Mpixel; DNGR runs on a CPU render-farm, not GPUs (Sec. 1.1).

## Technical content useful to our code
- Boyer–Lindquist, FIDO frame, camera direction B and speed β relative to the FIDO; the aberration step (A.9), initial momenta (A.11), constants b and q (A.12).
- **Blueshift formula (A.16):** f_c/f_0 = [√(1−β²)/(1−βN_y)]·[(1−bω)/α]. Cross-check candidate against our redshift factor g.
- Photon-orbit range r1 ≤ r0 ≤ r2 with r1,2 = 2[1 + cos((2/3) arccos(∓a))] (A.6): the prograde and retrograde photon orbits, same formula as our `observer == "orbit"` limit in `camera_limits.hpp`.
- Test for "does this ray come from the horizon or the celestial sphere" (A.13–A.14) using (b, q) alone: a possible analytic oracle for our escape/horizon classification.
- Super-Hamiltonian form of the ray equations (A.15) is "well behaved and robust at turning points", against the (±√R, ±√Θ) form of MTW 33.32. Our integrator uses a Hamiltonian-type form: check which.
- They found and fixed a bug in DNGR by comparing against Riazuelo's code and the Cornell/Caltech SXS imaging code (Bohn, Hebert, Throwe): another case for independent oracles.

## Not in this paper
- The wormhole (it is in the companion AJP paper, 1502.03809: separate note).
- Any accretion-disk physics: "There are no new astrophysical insights in this accretion-disk section" (abstract).

## Appendix details (A.2–A.7)
- **Ray bundle (A.2):** five extra functions u, v, g, h, χ integrated with the ray (A.22–A.24), the Weyl scalar Ψ0* along the ray (A.19–A.21), output δ+, δ−, µ (A.25–A.27). Pineault–Roeder's null vector l changed from (1,−1,0,0)/√2 to (1,+1,0,0)/√2 so that 1/(p_t̂ + p_r̂) becomes 1/(p_t̂ − p_r̂), finite at the celestial sphere for ingoing bundles. Evolving the bundle **triples** the time per integration step.
- **Filtering (A.3):** stars are point sources fed into every beam that contains them, beam radius = 2 pixel spacings, truncated Gaussian weight; the sum varies by at most 2 % between a star on a pixel centre and between four pixels ("not noticeable"). Where beams change shape between pixels, several beams per pixel and resampling (their words). Motion blur is **analytic** (the swept ellipse), costs about 2× (Fig. A1: 1 : 4 : 2 for none : Monte Carlo with 4 samples : analytic), at the price of a hard shadow edge if the camera pans fast during the exposure.
- **Implementation (A.4–A.5):** C++, command line, **~40 000 lines**, custom **Runge–Kutta–Fehlberg** with adaptive step and empirical tolerances (tighter on the ray position than on its shape); 23 Mpixel per IMAX frame; **30 minutes to several hours per frame on 10 CPU cores**; London render-farm of 1633 two-socket blade servers (several hundred used); the close-up disk through Mantra was the slowest. They say renders near the shadow are the slowest. For scale: our 4K frames take 1.8–12.5 s on one GPU (measured 2026-11-21), with a different goal (single rays, no bundles).
- **Disk implementations (A.6):** thin artist-image disk, a ~17 M-voxel volumetric disk (Houdini, extinction-based sampling with mipmaps), and a procedural-texture close-up disk via Mantra. For the frequency-shifted versions: constant-T black body, shifted spectra convolved with the film's spectral sensitivity into R, G, B, white balance 6500 K; the brightness-removed version divides RGB by 0.30R + 0.59G + 0.11B.
- **Comparison (A.7):** they claim DNGR is the only code using light-beam (geodesic-deviation) mappings; GRay is the GPU, single-ray, throughput-oriented counterpart; Müller–Frauendiener map point stars forward for Schwarzschild.

## Corrections to what the project notes said before
- `references.md` said "thin disk at a uniform T of 4500 K, frequency shift omitted for artistic reasons, spin 0.6, ray bundles with geodesic deviation, flare by PSF": all five items confirmed by the text. The only imprecision: "frequency shift omitted" applies to the **film's final images**; the paper does implement and show it (Fig. 15b, c, and A.6).

## Open points to cross-check in our code (not done)
1. Our redshift factor against (A.16) for a camera with velocity β, b and ω.
2. The `--observer` modes against the aberration numbers of Fig. 12 (−0.546 c for the FIDO, −0.813 c for the static observer relative to the circular geodesic observer at r = 2.6 M, a = 0.999).
3. An analytic (b, q) classification of "comes from the horizon" rays (A.13–A.14) as an extra oracle for the escape test.
