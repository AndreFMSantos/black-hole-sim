---
title: "Reading notes: James, von Tunzelmann, Franklin & Thorne 2015, Am. J. Phys. 83, 486 (Visualizing Interstellar's wormhole)"
created: 2026-11-22
tags: [black-hole-sim, literature, reading-notes]
---

# James et al. 2015, *Visualizing Interstellar's Wormhole* (arXiv:1502.03809v3)

PDF: `data/papers/design/james-2015-interstellar-wormhole-ajp.pdf` (14 pp). Reading status: **read in full on 2026-11-22** (text, appendix; the reference list skimmed; figures judged from captions). The PDF had a damaged xref table (poppler reconstructed it) and the text extracted cleanly.

## Metric (the paper's Sec. II), as implemented in our code
- Ellis 1973 drainhole: ds² = −dt² + dℓ² + r²dΩ², r(ℓ) = √(ρ² + ℓ²).
- Dneg wormhole (three parameters ρ, a, M): r = ρ for |ℓ| ≤ a (cylinder of length 2a); outside, r = ρ + M[x arctan x − ½ ln(1 + x²)], x = 2(|ℓ| − a)/(πM) (eq. 5). Chosen to look like the Schwarzschild throat-to-exterior transition; "somewhat arbitrarily".
- Lensing width W (lateral distance in the embedding space over which the surface goes from vertical to 45°): **W = 1.42953 M** (eq. 7). I recomputed it: x45 = tan(π/(2√2)) = 2.01799 and W/M = 1.4295268, so **1.42953 is right**. Footnote 19 of the arXiv v3 prints "1.42053…", which is a **typo inside the paper** (its own formula gives 1.42953). Our code uses `wh_M = W/1.42953` (`apps/v4_0-metric-api/main.cpp:462`): correct.
- Film choice (Nolan): ρ = 1 km, 2a = 0.01ρ, W = 0.05ρ (so M = 0.03498 ρ): matches our `--wormhole interstellar`. Longer wormholes give confusing multiple images for a mass audience; W between 0.014ρ and 0.43ρ was explored (Fig. 9).
- Gravity: a Newtonian potential Φ in g_tt, |Φ| ≲ 10⁻¹² (g ≲ 10 m/s², ρ = 1 km), ignored when tracing rays. Our `physics/23-wormhole-gpu` does the same.

## Attribution
- Footnote 14: the "Morris–Thorne wormhole" metric is really **Ellis 1973**; Morris & Thorne (1988) wrote it down unaware of Ellis and "apologize"; it is "sometimes called the Morris–Thorne wormhole". So credit Ellis for the metric, and Morris–Thorne for the teaching use. (My earlier note listed Morris–Thorne as the origin: corrected here.)
- The wormhole is **not** in the CQG paper (1502.03808): confirmed, that one only points to this one.

## Ray equations (appendix) vs ours
- Hamiltonian (A.4): H = ½[−p_t² + p_ℓ² + p_θ²/r² + p_φ²/(r² sin²θ)]; p_t = −1 so ζ = t; b = p_φ, B² = p_θ² + p_φ²/sin²θ (total angular momentum, conserved because of spherical symmetry).
- Ray equations (A.7): dℓ/dt = p_ℓ, dθ/dt = p_θ/r², dφ/dt = b/(r² sin²θ), dp_ℓ/dt = B² (dr/dℓ)/r³, dp_θ/dt = b² cos θ/(r² sin³θ) (the 1/r² is split across lines in the text extraction; it is also what follows from the Hamiltonian). They state the system is stable except at the poles.
- Camera frame: e_x = e_ℓ, e_y = e_φ, e_z = −e_θ (A.8); incoming direction from N (A.9a–b); momenta (A.9c); **a ray is assigned to the upper (s = +) or lower (s = −) celestial sphere by the sign of ℓ at t → −∞** (A.9 step 6).
- Camera assumed at rest in (ℓ, θ, φ) because speeds are ≪ c ("aberration and Doppler unimportant"). **Our video-2 wormhole clips go beyond this**: the free-fall clip has the camera moving at 0.6 c, so our aberration treatment is an extension, not something the paper validates.
- Thorne's own implementation: Mathematica, a table of {θ0, φ0, s}(θcs, φcs), `ListInterpolation` plus `ImageTransformation`: i.e. a **map-then-resample** approach, unlike our per-pixel tracing. Independent oracle idea: reproduce their Figs. 7 and 9 (length 2a/ρ = 0.01, 1, 10 at W = 0.05ρ; W/ρ = 0.014, 0.43 at 2a = ρ, camera at ℓ = 6.25ρ + a) with `--wormhole`: the paper itself suggests this check.

## Qualitative results to compare with our renders
- Short wormhole: one large distorted primary image filling about half the mouth, plus a thin lenticular secondary image near the left edge; lengthening moves images inward and adds new lenticular ones alternately from the right and left (tertiary from the right via rays wrapping once, a fourth from the left wrapping 1.5 times).
- Einstein ring: the image of the caustic point diametrically opposite the camera on its own side; two images of a star circulate in opposite directions inside/outside the ring (same as the black-hole case).
- Trip through the wormhole: for the film's short wormhole the transit is "quick and not terribly interesting"; a clip with a/ρ = 0.5, W/ρ = 0.05 looks like a zoom into the centre because there is no parallax once inside the new galaxy. The film used artistic effects for the actual passage, not DNGR. (Our "free fall that crosses the throat" clip is therefore the thing the film did not show.)
- The distant galaxy was painted: bright stars removed to avoid recognisable constellations, other brightnesses boosted and shuffled (so the other side "looks different from our own sky"). Relevant to our `--sky2`.

## Facts not in this paper
- No frequency shifts, no ray bundles specifics (it refers to the CQG paper), no numbers on cost.
