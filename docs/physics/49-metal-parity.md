---
tags: [coding, black-hole-sim, macos, metal, performance]
created: 2026-11-30
status: merged into main on 2026-11-30; every port compared with CUDA
---
# Metal parity: porting the CUDA-only features (Apple M3 Pro, macOS 27)

Starting point (2026-11-29): the Metal app silently drew `--preset interstellar3d` without filaments and dust (`look_interstellar3d.py` 6/6 FAIL, mean 12.6-16.0 grey levels). `main` now refuses what Metal lacks; this branch ports it.

## State
| Feature | On this branch | Verified against | Result |
|---|---|---|---|
| 3D filaments + dust lanes (`interstellar3d`) | enabled | CUDA, 5 full-SSAA renders (`tests/golden/metal_features/interstellar3d`) and the 3 approved adaptive images | MAE <= 0.001; approved look passes with the tolerance meant for CUDA against itself |
| Adaptive sampling (`--adaptive`) | enabled | full supersampling (self) and the approved images | PSNR 68-70 dB; with it Metal is closer to the approved images (mean 0.006 -> 0.002) |
| Optical GRMHD (`--grmhd-optical`) | enabled | CUDA, 3 renders (`tests/golden/metal_features/grmhd_optical`); also float = df64 (MAE 0.006), sky shows through | MAE <= 0.001, max difference 1 grey level |
| Gridless debris + disk overlay (`--debris-gridless`, `--debris-overlay`) | enabled | CUDA, 4 renders (`tests/golden/metal_features/gridless`, CUDA with `--no-debris-rt`); also the physics of `debris_render.py` (Doppler +0.129 / retrograde -0.119, ring flux 0.979 at t = 700 M) | MAE <= 0.001, no pixel more than 8 levels apart |
| Polarized GRRT | not ported | needs the `ipole` oracle (or CUDA images) | see below |
| DOP853 | not applicable | | needs FP64; Apple GPUs have none |
| OptiX denoiser, OptiX RT debris, wavefront | not ported | | NVIDIA APIs / NVIDIA-specific register-spill fix; gridless uses the compact spatial hash |

**Closing the two gated ports (2026-11-30).** The last two were refused behind `BHS_METAL_UNVERIFIED=1` while no CUDA reference existed. With the NVIDIA machine back on, `code/tools/make_metal_refs.sh USER@HOST REMOTE_REPO` (its first end-to-end run) rendered the 7 references, copied them and compared: 7 of 7 within tolerance on the first run, with no change to the kernels. The CUDA and `core/` sources of the two checkouts were identical and the GRMHD snapshot had the same SHA-256 on both. The gate and the variable are gone.

Do the references tell the features apart? Metal renders with the feature removed, against the CUDA image: overlay off MAE 3.30 (16.98 % of the pixels > 8 levels), debris time 0 instead of 700 MAE 1.71 (9.40 %), optical off MAE 29.5 (100 %): all fail the criterion, as they should. A fourth mutation did **not** fail: the case then called `thermal` passed `--electrons prop`, and the image was the same without it. The optical branch returns before the electron model is applied, in CUDA too; the case was renamed `azimuth` and the option removed. Metal GPU validation over the 7 cases, with and without `--adaptive` (14 renders): no finding.

**Why polarized was not ported:** 634 lines (`polarized_cuda.cuh`) whose one decisive check is the black-box comparison with `ipole`. It is how the swapped Faraday fits were found after the internal checks had passed. Neither `ipole`, its HDF5 dumps nor CUDA were available.

## Performance (1920x1080, float, 1 sample, no sky, mean of 10; theta 80.5, D = 43)
| Scene | First faithful port | After tuning |
|---|---|---|
| `interstellar3d` | ~492 ms | ~430 ms |
| thick layer (`--hr 0.06 --tau 4 --a 0.9`) | ~91.7 ms | ~87.6 ms |
| `cinematic2` | 35.7 ms | 35.7 ms |

**Final branch, re-measured on 2026-11-30:** `cinematic2` 36.3-38.6 ms and the thick layer 89.8-90.0 ms (two runs), but `interstellar3d` about 470 ms. Alternating four times with the build of the tuning commit `2cef9a33`: 440-450 ms there against 469-473 ms on the final one, so a later commit of this branch costs this scene about 6 %. Which one was not isolated (suspect, not tested: the kernel code added by the later ports).

Where the time goes (temporary variants, not committed): about 480 ms total, 136 ms with the filament noise replaced by a constant, so the noise is ~340 ms (up to 6 copies x 6 fbm x 3 octaves per sample).

| Tried | `interstellar3d` | Verdict |
|---|---|---|
| noise written as on CUDA (vectorised hash, FMA) | -2.7 %; thick layer +2.6 % | only as the filaments' own copy |
| `noinline` fbm + `#pragma METAL fp math_mode(fast)` on shared noise | -10 %; thick layer +9 % | no |
| function constant `kFil` (own pipeline for filaments) | -5 %; thick layer -5 % | kept |
| own noise copy (`fbm_fil`, noinline, fast math inside it only) + `kFil` | **-12 %**; thick layer -4 % | kept |
| fast math for the whole library | -28 % | **rejected**: breaks df64 (error-free transforms) and the NaN step rejection `!(err <= 1)` |

Adaptive, 640x360, 16 spp: thin disk 2.5x, thick layer 2.5x, `interstellar3d` 1.13-1.28x (39 % of its 2x2 quads need all samples, against 9 % on the thin disk; they are the long rays). Sorting the quad list for SIMD coherence changed nothing.

## Metal capabilities: MetalFX (spike, not integrated)
Device query: ray tracing yes, Apple9 family yes, MetalFX spatial and temporal yes. Spatial scaler (perceptual mode) on tone-mapped 1-spp frames to 1080p; truth = native 1080p, 16 spp. Scaler cost 0.35-0.36 ms.

| PSNR (dB) | `interstellar3d` | `cinematic2` | thin disk + stars |
|---|---|---|---|
| native 1080p, 1 spp | 46.25 (489 ms) | 48.47 (48 ms) | 42.83 (36 ms) |
| 720p bilinear / Lanczos / MetalFX | 38.20 / 37.98 / 35.85 | 41.38 / 40.83 / 38.41 | 38.78 / 39.65 / 37.50 |
| 540p bilinear / Lanczos / MetalFX | 35.27 / 35.40 / 34.56 | 39.68 / 39.38 / 38.27 | 36.11 / 36.85 / 36.18 |

The speed comes from the lower resolution (`interstellar3d`: 225 ms at 720p, 132 ms at 540p), which `--res` already offers. In a crop of `interstellar3d` MetalFX looks sharper than bilinear but adds a faint staircase and dots on the photon ring; its PSNR is not higher. Whether it looks better is the author's call; not integrated.

Not tried: the temporal scaler / denoiser (needs motion vectors of lensed light, which means differentiating the geodesic map between frames); hardware ray tracing for debris (curved rays would be traced as short segments against particle boxes; the CUDA gain from RT cores was on its own grid, so it has to be measured here).

## A bug the images could not show
With `--adaptive`, the one-sample-at-a-time path (routes, video, interactive window) told the kernel to store per-pixel data in a buffer that only `render()` allocates; the fallback bound there was the 12-byte statistics buffer. Introduced and fixed on this branch. All tests passed; Metal GPU validation (`MTL_SHADER_VALIDATION=1`) reported `Invalid store ... kernel_trace`. It is now a check in `tests/metal_adaptive.py`.

## Tests
`ctest` on the Mac: 19/19 (2026-11-30). New on this branch: `v4_0_metal_unsupported`, `v4_0_metal_look_interstellar3d`, `v4_0_metal_feature_interstellar3d`, `v4_0_metal_feature_gridless`, `v4_0_metal_adaptive`, `v4_0_metal_gridless`, and with `data/bgm/MAD_a0_5500.bgm` also `v4_0_metal_feature_grmhd_optical` and `v4_0_metal_grmhd_optical`. CUDA was not built with this branch (the references come from the build of the same CUDA sources on the NVIDIA machine); no file under `apps/v4_0-metric-api/` or `core/` changed, and `tests/debris_render.py` is as on `main`.
