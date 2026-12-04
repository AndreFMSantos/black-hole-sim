---
title: "Cost of the 3D filaments after the radial clocks"
created: 2026-11-26
tags: [black-hole-sim, performance, gpu]
---

# Cost of the 3D filaments after the radial clocks

The radial clocks ([47-disk-texture-animation](47-disk-texture-animation.md)) removed the visible texture reset but raised the Interstellar 3D frame from ~20 ms to ~35 ms (1080p, float, 1 spp, RTX 5080): a point now mixes up to 6 copies of the noise instead of 2.

## Rule for this work

A change is kept only if it is faster **and** the image stays the same. The render is deterministic (two runs: difference 0), so every candidate is compared pixel by pixel with the previous binary (`code/tools/perf_filaments/perf.py`, 3 views x 4 times).

## Kept

1. **`vnoise_f` rewritten**: the three per-axis hash products are computed once instead of 8 times, trilinear blend as nested fused lerps. Same lattice and hash. Alone: ~9 % faster.
2. **`fbm_f` declared `__noinline__`**: ~7 % more. 1 + 2: image within 1 grey level (a few pixels 2): floating-point rounding.
3. **Negligible samples skip the filament noise** (`kFilMinDepth = 1e-4`): if `trans x (largest optical depth the filaments can give)` is below 1e-4, the sample returns before the noise. The bound assumes |mixed noise| <= 1; it is a practical bound, not a strict one (the variance-preserving mix could in principle reach sqrt(6)). The geometric factors (u^t, g) moved before the noise, which also skips it where u^t does not exist.

## Result (ms/frame, 1080p, t = 7 M, GPU idle, minimum of 3 interleaved runs)

| View (theta) | Before | After | Change |
|---|---|---|---|
| Edge, 80° | 35.7 | 29.2 | -18 % |
| Tilted, 60° | 67.5 | 53.7 | -20 % |
| Near face-on, 5° | 97.4 | 73.3 | -25 % |

Interstellar 3D benchmark at t = 0 / 7 / 100: 35.5 / 36.1 / 33.4 → 28.8 / 29.3 / 26.9 ms (about 28 → 34 fps). Before the radial clocks it was 20.2 / 19.7 / 19.8 ms: **the cost is only partly recovered**. Same frame without filaments: 10.4 ms.

## Image difference against the previous binary

- 12 reference images: maximum 11 grey levels of 255 (isolated pixels), mean over lit pixels <= 0.006, pixels differing by more than 1 level <= 0.015 %.
- Stress settings (tau 0.6 and 8, filament strength 3, exposure 8, with turbulence): maximum 6.
- Thin disk, torus, RIAF: identical. Thick layer with turbulence (same noise functions): within 1 level, 12.0 → 11.5 ms.
- Animation metrics unchanged: renewal beat 2.7 %, contrast x0.86 at 507 M and x0.93 at 2000 M. `ctest` 48/48.

## Tried and rejected

| Candidate | Result |
|---|---|
| Compute the dust noise only where dust lanes exist (r > 0.42 rout) | identical image but **17 % slower**: less arithmetic, but a branch that splits the warp |
| Force-inline `disk_filaments_noise` | 14 % slower; with change 1, 29 % slower |
| `__noinline__` on `vnoise_f` | worse than `__noinline__` on `fbm_f` |
| `vnoise_f` not force-inlined | same as change 1 |
| `kFilMinDepth = 1e-3` | faster (27.2 / 47.7 / 62.9 ms) but up to 20 grey levels |

Not tried, because they change the look or are a large change: fewer copies per band or narrower band overlap, fewer fbm octaves, noise from a 3D texture (different lattice and filtering), a wavefront path for the volume.

## Measurement trap

The Omarchy screensaver (a 120 fps terminal animation) started during the session and inflated every timing by up to 55 %. Check `nvidia-smi dmon` before benchmarking and compare binaries interleaved.

## Reproduce

```bash
cd 01-Projects/black-hole-sim/code
python3 tools/perf_filaments/perf.py shots OLD_BINARY /tmp/ref
python3 tools/perf_filaments/perf.py shots build/apps/v4_0-metric-api/v4_0-metric-api /tmp/new
uv run --with numpy --with pillow python tools/perf_filaments/perf.py cmp /tmp/ref /tmp/new
python3 tools/perf_filaments/perf.py ab OLD_BINARY build/apps/v4_0-metric-api/v4_0-metric-api
```
