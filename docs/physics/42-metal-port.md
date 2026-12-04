---
tags: [coding, black-hole-sim, performance, macos, metal]
created: 2026-11-18
status: step 1 done (Kerr integrator); step 2 done (v4.0 host on Metal, every UI scenario)
---
# v4.0 integrator improvements ported to Metal (`apps/v0_6b-kerr-metal`)

The Metal app was a port of the v2.x CUDA code (2026-11-16) and kept none of the later integrator work. This note records what was ported, what was not and why, and the measurements (Mac, Apple M3 Pro). Branch `claude/metal-port`.

## What was ported (Kerr family only; the Metal app has no KN/SdS/wormhole yet)
| Item | CUDA origin | In Metal |
|---|---|---|
| O1 analytic escape tail | notes 30 | `escape_tail<S,F>`: 8-point Gauss-Legendre in u = 1/r (nodes/weights as hi/lo float pairs, so the df64 path keeps ~14 digits), then the angular DP45 over the remaining Mino time. Only without a volume model; starts at `max(r_tail, 10 rout)`. |
| O2 step control on the way out | notes 32 | `h *= min(1, r_prev/r)` after an accepted outgoing step, only for rtol >= 1e-6 (float path) |
| Velocity reprojection only where well conditioned | notes 33 s.4 | condition `y'^2 >= 200 |k7| (atol + rtol |x|)`, pole guard sigma < 0.1 |
| NaN step errors rejected | notes 27 | `!(err <= 1)`; 40 NaN rejections end the ray absorbed |
| Directions with E_loc <= 0 or E_loc > 1e3 (float) / 1e6 | notes 27, v4.0 | ray absorbed (ergoregion, looking against the frame dragging) |

Not ported: DOP853 (pure double only; Metal has no FP64, its "double" is df64 emulation, where an order-8 method does not pay), the FP64 residue profile of note 36 (GeForce-specific), Metric tags (no KN/SdS here), wormhole, lamppost, interactive UI of v4.0 (step 2).

## Switches (A/B and bisection)
`BHS_METAL_LEGACY=1` restores the pre-port integrator exactly; `BHS_RTAIL=R` sets the tail radius (default 100 -> effective max(100, 10 rout); 0 = off).
New diagnostic modes: `--bench-rays` (per-ray accuracy and speed against `kerr::trace` in double at tol 1e-12, r_far 1e10) and `--audit-float N [--audit-seed S]` (the note-27 audit for the Metal integrator).

## Results (9216-ray grid, reference CPU double tol 1e-12; sky direction in rad)
Kerr a = 0.9, theta = 80, D = 40:
| precision | steps/ray before -> after | sky dir max before -> after | p99 before -> after | median before -> after |
|---|---|---|---|---|
| float (tol 2e-5) | 56.9 -> 24.8 | 6.9e-4 -> 4.8e-5 | 2.9e-4 -> 1.7e-5 | 1.2e-5 -> 5.7e-6 |
| mixed (tol 1e-8) | 252 -> 106 | 2.8e-5 -> 2.5e-5 | 2.3e-5 -> 4.0e-7 | 1.7e-5 -> 9.7e-8 |
| double/df64 (tol 1e-8) | 250 -> 135 | 2.7e-5 -> 3.8e-6 | 2.3e-5 -> 1.5e-7 | 1.6e-5 -> 6.1e-8 |
The old double/mixed floor (~2e-5 rad) was the O(b/r_far) error of stopping at r_far = 1e6, not the integrator; the tail removes it. Same pattern for a = 0.7 D = 500 and a = 0.998 theta = 30 (`--bench-rays`). Fate mismatches: 0 in all cases.

Frame time, 1920x1080, a = 0.9, theta = 80, no sky, mean of 5 (tail at 1000 for this table; the default is now 100, which saves another ~10 % steps in mixed with identical accuracy):
| precision | before | after |
|---|---|---|
| float | 104.5 ms (9.6 fps) | 38.2 ms (26 fps) |
| mixed | 581 ms | 442 ms (393 ms with the 100 tail) |
Mixed gains less than float: the longest rays (max 985 steps, photon-ring orbiters, which the tail does not touch) set the warp time. For comparison the CUDA app does the same float frame in 3.5 ms on an RTX 5080 (data/bench CSV, 31.4 steps/ray; Metal now 24.8 with the same algorithm).

Robustness (`--audit-float`): 1200 random extreme scenarios (spin up to 0.9999, camera 1.0005 r+ ... 2000, poles at 0.001 deg, ergoregion, FOV up to 170): **0 problems** with the port; the old integrator had 4 of 200 (seed 1) and 6 of 400 (seed 2), all rays that never end for a camera inside the ergoregion.

## Test changes
`--selftest` check 1 (GPU vs `kerr::trace`) now uses the CPU reference with r_far = 1e10: a CPU ray stopped at 1e6 has its own ~1.7e-5 rad error, which the GPU no longer shares.
Known, not caused by the port (fails with `BHS_METAL_LEGACY=1` too, appeared once `data/bgm/` was present locally): `photon null condition in KS along 256 rays` returns 0 for every ray (`grmhd_null_batch` on Metal).

## Data
The Mac now has `data/bgm/` (the two converted GRMHD snapshots) and `data/bench/` (CUDA timing CSVs) copied over the LAN from omarchy; heavy data (AthenaK runs 118 GB, time-lapse) stays there.

## Step 2: the v4.0 app on Metal (`apps/v4_0-metric-api-metal`, 2026-11-18)
**Architecture.** The host half of v4_0-metric-api (`main.cpp`: CLI, ImGui panel, flight, routes, videos, selftests; `ui.cpp`; `combos.hpp`) is pure C++ that only talks to `render.hpp`. The Metal app compiles those files **unchanged** (a few `#ifdef __APPLE__` / `BHS_BACKEND_METAL` spots) and implements `render.hpp` in `render_metal.mm` + `kerr_metal.metal` (an evolved copy of the v0_6b Metal files, which stay as the older frozen app with the step-1 integrator). Every host feature of v4.0 therefore exists on the Mac by construction, and a new host feature needs no Metal work unless it needs a new kernel.
- `kcuda::supported(p, why)` (new in `render.hpp`; CUDA returns true): a backend must refuse what it does not implement instead of drawing another scene. The CLI exits with the reason, `--ui-scenarios` marks the scenario SKIPPED, the interactive loop draws a black frame with the reason. This caught a real hazard on the first run: before the guard, Kerr-Newman, wormhole and lamppost scenarios "passed" the UI test while rendering plain Kerr.
- GL 4.1 shim (`gl_loader_mac.hpp`): the DSA calls of the 4.5 path of `main.cpp` emulated with bind-to-edit; core profile + forward compat; ImGui GLSL 150. The frame is produced by Metal and only presented by GL (`glTexSubImage2D`).
- Selftests use `GPU_LIM(cuda_limit, metal_limit)`: FP64 vs FP64 limits (1e-12) become the float limits of the pre-v4.0 Metal app. CUDA build unchanged.

**What was ported, in the agreed order**
| Milestone | Content | Check against CUDA |
|---|---|---|
| Kerr / UI | thin-disk filaments, arms, rings, `--disk-time`, Interstellar options (noshift, uniform, smooth), glare cap, GRMHD sigma cut and R_high electrons, GRMHD azimuth, parametric RIAF, spherical inflow, dual-cone jets, layer thickness variation | every Kerr scenario of the panel: MAE <= 0.16 (volume models 0.000) |
| Kerr-Newman, SdS | metric tag per ray (`M` template argument of the tracer: the Kerr path carries no Lambda/charge test), Delta with q2 and Lambda in R, dR, dphi and the initial conditions, SdS exit on the Hermite crossing of 0.9999 r_c and half-distance step cap, KN Novikov-Thorne table and circular orbits, E_loc guard | all KN / RN / naked / SdS disk cases OK (MAE 0.000-0.004); the SdS shadows CLOSE (sky) |
| Wormhole | float tracer (RK4 in l), observer with travel through the throat and aberration, second sky texture, quad-gradient guard when neighbours end on different skies | selftest: 0 side mismatches, psi 5.7e-5 (limit 2e-4); `wormhole_travel.py`: mirror symmetry bit-exact, far side, aberration |
| Lamppost | emissivity table (shared host code), plunging region redshift, false colour | MAE 0.000 (default, plunge, Gamma/R_f) |
Final golden count (`tests/golden/metal_compare.py`, 33 cases, CUDA images as the oracle): **23 OK, 10 CLOSE, 0 DIFF, 0 N/A**. The 10 CLOSE are exactly the cases that show the real star field (Schwarzschild shadow, Kerr with sky, SdS shadow, the four wormholes in float and double): see the sky filtering point below.

**Known differences and open points**
- Sky filtering: tiles with the real star field differ from CUDA by MAE 0.4-0.7 (0.25-0.75 % of pixels > 8 levels, star cores). CUDA samples with its own anisotropic filter, Metal with the hardware sampler (16x). The disk and all non-sky content agree to 0.000-0.16. Not investigated further.
- Performance (M3 Pro, 1080p, float, 1 sample): thin NT 35.5 ms, Kerr-Newman 36.6 ms, thick layer 111 ms, mixed 408 ms, **wormhole 242 ms** (the float RK4 loop; CUDA does 15.7 ms on the 5080; a lookup of psi(alpha) would cut it, not done), Retina window 3600x2048: ~8 fps (the interactive `--move-scale` and the planned render resolution decoupled from the window apply).
- Not ported: DOP853, OptiX denoiser, GRMHD time interpolation (`grmhd_load_next` and friends are stubs that answer "not available", the panel's playback needs them), `--grmhd-half`.
- CUDA side: the five shared v4_0 files were edited (see the commit); built and run on omarchy before pushing.

## Tests (`ctest -R metal`, 9)
selftest (v4 host), no-OptiX stub, golden vs CUDA, wormhole travel, UI scenarios (22, 0 skipped), audit-float 200 scenarios, ergoregion camera, plus the two of the v0_6b app.


## Addendum (2026-11-24) — GRMHD Blend, Prefetch, Half-Float & Deterministic Anisotropic Sky Sampler
- Implemented in `apps/v4_0-metric-api-metal/{metal_shared.hpp, kerr_metal.metal, render_metal.mm}` (awaiting macOS build & hardware verification):
  - Rotation-following GRMHD time interpolation (`g_blend`, `g_tau`, `g_dtM`, `g_pat`, second-snapshot `g_tex2_0..2` bindings) plus background `std::async` snapshot prefetch (`O5b`/`O5c`: `grmhd_load_next`, `grmhd_prefetch`, `grmhd_adopt_prefetch`, `grmhd_advance`) and `grmhd_set_half` (`MTLPixelFormatRGBA16Float`).
  - Deterministic `sample_sky_aniso()` in `kerr_metal.metal` computing 2×2 Jacobian SVD in texel space and multi-tap trilinear accumulation (`1..16` taps along the major axis) to align the 10 `CLOSE` star-field cases (`MAE 0.4–0.7`) with CUDA's `tex2DGrad`. Set `BHS_METAL_HW_ANISO=1` to A/B test against Apple's hardware `gradient2d` sampler on the Mac.
