# 47. Animating a textured disk under differential rotation without a visible reset

Status (2026-11-26): scheme D is in the renderer for the 3D filaments only (last section); the author to judge it in motion. Thin disk and thick-layer turbulence unchanged.

## Requirement (the author)
Fluid motion, visible texture, no sudden change of the texture. Judged in motion, also at high disk rates.

## Why there is a trade
A fixed pattern carried by a differential Omega(r) stretches without bound (`psi = phi - Omega(r) t`; wind-up measured on 2026-11-26). Keeping both texture and differential rotation requires structures to be born and to die. The problem is making that unnoticeable.

## What the current schemes do
Thin disk (`shear.hpp`) and 3D filaments (`9274fe7b`): two copies and **one clock for all radii** (cycle 28 M). With a = 0.9 the gas turns, in one 28 M life:

| r (M) | 2.5 | 4 | 6 | 9 | 12 | 16 |
|---|---|---|---|---|---|---|
| orbital period (M) | 30 | 56 | 98 | 175 | 267 | 408 |
| degrees turned | 331 | 180 | 103 | 58 | 38 | 25 |

Hypothesis (to be confirmed by eye): the reset is visible because (1) all radii renew at the same instants and (2) outside, a structure is replaced after turning very little, so the eye sees replacement instead of rotation.

## Literature
- **Lee & Gammie 2021** (ApJ 906, 39) [read: model and disk application sections, from the NSF PAR copy]: disk brightness fluctuations as an anisotropic Gaussian random field whose correlation follows the Keplerian flow; correlation time l0 ∝ 1/Omega_K, correlation lengths ∝ r, spiral opening angle 20°. No renewal instant exists. Solved as an SPDE on a grid (HYPRE; "a few minutes" for their 2D+time example): not a per-pixel real-time method. Code: github.com/AFD-Illinois/inoisy.
- **Neyret 2003, "Advected Textures"** (SCA) [summary only: the sites refused automated access]: layers of periodically regenerated advected coordinates, combined according to the accumulated deformation.
- **Heitz & Neyret 2018**, histogram-preserving blending [summary only]: for Gaussian inputs it reduces to preserving mean and variance, which is what `shear::blend` does.

## Prototype (`code/tools/anim_prototype/disk_anim.py`)
2D, face-on, no lensing or Doppler, the thin-disk noise. Not the renderer.

- A: rigid rotation (one Omega).
- B: what the thin disk does now (2 copies, one 28 M clock).
- C: 4 staggered copies, one 28 M clock.
- D / E: overlapping radial bands (spacing 0.25 in ln r), each with its own clock and offset; a copy lives while its band turns 3 rad (D, 3 copies) or 6 rad (E, 4 copies): life ∝ 1/Omega, as in Lee & Gammie.

Measurements (change seen by an observer rotating with the local gas, 224 M, dt = 1 M). "Surge": (p98 - p2) / mean over time of the change of the whole disk. "Per radian": RMS change, relative to the pattern, per radian of local rotation.

| method | surge | per radian at r = 3 / 6 / 10 / 15 | contrast min..max |
|---|---|---|---|
| A | 0.0 % | 5.27 / 0.12 / 8.58 / 22.85 (does not follow the gas) | 1.00..1.00 |
| B | 274.5 % | 0.55 / 1.43 / 3.02 / 5.87 | 0.95..1.05 |
| C | 31.6 % | 0.57 / 1.48 / 2.97 / 5.42 | 0.95..1.04 |
| D | 39.4 % | 0.90 / 0.95 / 0.91 / 0.72 | 0.95..1.06 |
| E | 37.8 % | 0.42 / 0.45 / 0.48 / 0.45 | 0.95..1.05 |

Reading: B renews in bursts. More copies (C) removes most of the bursts but keeps the 10x imbalance between inside and outside. Radial clocks (D, E) also balance the radii; E changes half as fast as D (with more stretching of each structure, by construction). The residual surge of D/E did not fall below ~38 % in five variants (copies 3-4, spacing 0.18-0.25, life 1.5-6 rad); cause not isolated. These numbers do not measure what the eye notices: the videos decide.

Videos (outside Git): `data/anim_prototype/disk_anim_10Mps.mp4` and `..._40Mps.mp4` (panels B, C, D, E).

```bash
cd code/tools/anim_prototype
uv run --with numpy --with pillow python disk_anim.py metrics
uv run --with numpy --with pillow python disk_anim.py video ../../../data/anim_prototype/disk_anim_10Mps.mp4 --rate 10 --seconds 20
```

## Cost and consequences if ported (estimates, not measured)
- Pattern evaluations per shaded sample: B 2, C 4, D 6 (2 bands x 3 copies), E 8. For the 3D filaments one evaluation is up to 5 fbm calls plus the warp (6 in total), per volume sub-step, so D/E would cost 3-4 times the present filament noise.
- D/E change the t = 0 image (every band has its own offset): thin-disk goldens and earlier filament stills would no longer match.
- Thick-layer turbulence has an oracle in `core/turbulence.hpp` that would need the same scheme.

## Not tried
Particle-like eddies with random birth times (continuous version of D); a precomputed Lee & Gammie field used as a texture (it has to be periodic in time and needs memory in r, phi, t).

## Port of D to the 3D filaments (2026-11-26)

The author on the videos: the current scheme (first panel) is obviously visible, C slightly, D and E indistinguishable at those speeds. D chosen (fewer evaluations, less stretching).

- `core/include/bhs/shear.hpp` (`radial_copy`): bands 0.25 in ln r, life = 3 rad of the orbit at the band centre, golden-ratio offsets, 3 copies per band, w = band weight x sin^2(pi phase), new noise every life (192 regions, wraps after 32 lives). `disk_filaments_eval` mixes the raw noises (variance-preserving) before the ridges and the shadow; copies with w < 1e-3 are skipped.
- `core/tests/test_shear.cpp`: weights, shear bound, continuity in t and across bands, no common renewal, new noise every life, float = double.
- `tests/disk_filaments_anim.py` (face-on). Beat = amplitude, at the periods 14 and 28 M, of the series "mean squared change from t to t + 0.5 M", over 56 M. Old kernel: the series swings 0.67 .. 1.33 of its mean with period 14 M, identically at all radii.

| | 9274fe7b | radial clocks |
|---|---|---|
| beat at 14 / 28 M | 33.0 % | 2.7 % |
| spread p98 - p2 of the series | 65.4 % | 11.0 % |
| t = 14 k identical to t = 0 | yes | no |
| contrast at 507 / 2000 M (x t = 0) | 0.94 / 0.97 | 0.86 / 0.93 (test limit 0.85) |
| Interstellar 3D parameters, 1920x1080, float, 1 spp, RTX 5080, ms/frame at t = 0 / 7 / 100 | 20.2 / 19.7 / 19.8 | 35.3 / 35.8 / 33.2 |

The first version of the beat metric (spread of the series, limit 80 %) passed the old kernel; it was replaced after looking at the series.

The t = 0 image changed (no instant shows a single copy). No golden image uses filaments. Video 2 segment `t05e` would render differently. Metal has no 3D filaments.
