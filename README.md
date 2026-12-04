# black-hole-sim

A black-hole simulator built one version at a time, **from Newton to Interstellar**: it starts as Newton + Euler in 2D and ends as a real-time Kerr ray tracer on the GPU, with an interactive panel, a flight mode with thrusters, radio images from a GRMHD simulation and an X-ray view. Every version still builds and runs, and much of the physics is checked against independent oracles (what is checked against what, and how tightly: [docs/theory/12-verification.md](docs/theory/12-verification.md)).

![X-ray lamppost view](docs/img/v4-xray-lamppost-h3.jpg)

*X-ray view: a point corona on the spin axis (h = 3 M) lights the disk of a spinning hole (a = 0.9, inclination 70°); bolometric reflected intensity, plunging region included.*

| | |
|---|---|
| ![Own GRMHD, radio](docs/img/v22g-own-mad-th17.jpg) | ![Interstellar look](docs/img/v4-interstellar-look.jpg) |
| Radio image of our own GRMHD simulation (MAD, a = 0.9375) | The "Interstellar look" preset (artistic, labelled as such in the app) |

## Videos

- [Video 1: from Newton to Interstellar](https://youtu.be/m4-2K7MBbd0)
- [Video 2: what is new since video 1](https://youtu.be/qlk52w3HG9U) (own GRMHD, tilted torus and Lense-Thirring precession, debris, wormhole entry, free fly, true scale, Interstellar 3D)

## What it does

- **Metrics:** Schwarzschild, Kerr (exact Carter geodesics), Kerr-Newman, Reissner-Nordström and the naked singularity, Schwarzschild-de Sitter, the Ellis and Interstellar wormholes (two skies).
- **Emission:** thin Novikov-Thorne / Page-Thorne disk with limb darkening and colour correction; thick disk with radiative transfer; turbulence and a hot spot with slow light; Fishbone-Moncrief torus and parametric RIAF in thermal synchrotron; GRMHD snapshots (the Illinois library and our own AthenaK run) calibrated in Jy to M87* and Sgr A*; spherical inflow; jet walls; X-ray lamppost reflection (bolometric or a power-law band, reflection fraction).
- **Rendering:** CUDA kernels in float or double, adaptive DP45 / DOP853 integration with an analytic escape tail, progressive samples, bloom and ACES, HDR10 video, an optional OptiX denoiser.
- **Newer additions:** polarised transfer through GRMHD snapshots (Stokes I, Q, U, V and polarisation-angle ticks; compared with ipole on two snapshots); clouds of up to a million test particles on Kerr geodesics (tidal stream, rings, disk), with an optional OptiX path; free fall through the wormhole with the camera looking along its velocity; an artistic 3D "Interstellar" disk (`--preset interstellar3d`, not physics); a Metal backend for macOS (`code/apps/v4_0-metric-api-metal`), with reduced capabilities compared with the CUDA app ([details](#macos-apple-silicon-metal)).
- **Interaction:** a Dear ImGui panel with every version and variant labelled by epistemic status (observed, model-dependent, hypothetical, aesthetic); camera orbit; a flight mode on Kerr geodesics with thrusters, orbital controls and an autopilot.
- **Validation:** an independent analytic oracle for Kerr light rays (Gralla & Lupsasca 2020), golden images, photon-number conservation, comparisons with published numbers; almost 50 CTest suites (a few need optional data) and a CPU core library with about 260 test cases.

## About accuracy

The documentation (theory pages, lab notes and reading notes) was written with AI assistance. A real effort went into checking it against the code, primary sources and independent calculations, but not every statement is guaranteed to be correct; it may change and be corrected. Please check the cited sources before relying on a result, and report mistakes.

## Checked against ipole

The same GRMHD snapshot (Illinois library, MAD, a = 0) imaged by [ipole](https://github.com/AFD-Illinois/ipole) (Mościbrodzka & Gammie 2018), the code used for the Event Horizon Telescope image libraries, and by this renderer with the same physics (230 GHz, i = 17°, σ cut 1). With a constant T_p/T_e: total flux **0.0374 vs 0.0380 Jy (−1.6 %, −0.7 % at 4× resolution)**, images 6.5 % apart (L1), less than our own image differs from itself at 4× resolution. With the EHT R_high = 20 electron model (adopted here after this comparison): 0.0240 vs 0.0262 Jy (−8 %), the rest most likely from interpolating β before computing T_e instead of after. Details, the investigation of a first ×2 mismatch (a wrong reference setting) and the script: [docs/physics/41-ipole-comparison.md](docs/physics/41-ipole-comparison.md), `code/tools/ipole/run_compare.sh`.

## Build

Linux with an NVIDIA GPU and the CUDA toolkit (developed on an RTX 5080 with CUDA 13.x; set `-DBHS_CUDA_ARCH` for other cards). The core library and the CPU versions build without a GPU, also on macOS.

```bash
code/tools/fetch_imgui.sh            # Dear ImGui (the interactive panel); needed: the current app does not build without it yet
code/tools/fetch_sky.sh              # NASA star map, ~125 MB: optional to run (without it the sky is black), needed by the golden and regression tests
code/tools/fetch_optix.sh            # optional: OptiX headers for the denoiser (NVIDIA licence)
cmake -S code -B code/build -DCMAKE_BUILD_TYPE=Release
cmake --build code/build -j
ctest --test-dir code/build          # needs the GPU and the star map; suites that need GRMHD data or ipole are only registered when those are present
code/build/core/bhs_core_tests       # the CPU core only
```

### macOS (Apple Silicon, Metal)

The v4.0 app also runs on macOS, **with reduced capabilities**: the CUDA app on an NVIDIA GPU is the reference. **Tested on one machine only, an Apple M3 Pro** (macOS 27.0.1).

```bash
code/tools/fetch_imgui.sh
code/tools/fetch_sky.sh              # optional to run (without it the sky is black)
cmake -S code -B code/build -DCMAKE_BUILD_TYPE=Release
cmake --build code/build -j --target v4_0-metric-api-metal
code/build/apps/v4_0-metric-api-metal/v4_0-metric-api-metal --move-scale 0.5     # 0.5 suits a Retina screen
```

What is different from the CUDA app:

- **No polarised transfer** (Stokes I, Q, U, V): `--polarized` is refused with a message.
- **No hardware FP64** on Apple GPUs: `--prec double` runs on emulated double precision, and the self-tests compare the GPU with the CPU at looser, single-precision limits.
- **No OptiX** (NVIDIA only): no denoiser and no ray-tracing path for the particle debris; gridless debris uses the spatial hash.
- `--integrator dop853` and `--wavefront` are accepted but **have no effect**: the integrator is always DP45.
- **Slower.** One sample per pixel at 1920x1080 in float, without the sky, on the M3 Pro: about 36 ms per frame for the `cinematic2` preset, 90 ms for a thick disk and 470 ms (about 2 frames per second) for `interstellar3d`. A lower render resolution (`--res 720` or `--res 0.5`) and `--adaptive` help.

The images of the 3D filament disk (`interstellar3d`), GRMHD in visible light and gridless debris with its disk overlay are compared with images rendered by the CUDA app (mean difference at most 0.001 grey levels of 255 in the 12 reference views). Other scenes are compared with CUDA golden images with a looser, statistical criterion, because the two filter the sky differently. Those comparisons run in CTest (they need [uv](https://docs.astral.sh/uv/); the GRMHD ones also need a snapshot): `ctest --test-dir code/build -R v4_0_metal`.

## Run

```bash
cd code
build/apps/v4_0-metric-api/v4_0-metric-api            # interactive: the panel lists every version and variant
build/apps/v4_0-metric-api/v4_0-metric-api --help     # every option
build/apps/v4_0-metric-api/v4_0-metric-api --a 0.9 --theta 70 --size 1920x1080 --shot disk.png
build/apps/v4_0-metric-api/v4_0-metric-api --disk-model lamppost --lamppost-h 3 --lamppost-plunge --shot xray.png
```

In the window: drag to orbit, the wheel for the distance, **F1** hides the panel, **F** flies the ship, **Esc** quits; everything else is in the panel.

### Data

Large inputs are not in Git. They live in `data/` at the root of the repository (or wherever `BHS_DATA` points):

- **Illinois GRMHD library snapshots**: `code/tools/fetch_grmhd.sh MAD 0 5500`, then `code/tools/convert_grmhd.py` into `data/bgm/`.
- **Our own GRMHD run**: see [athenak/](athenak/README.md) (AthenaK, about 18 h on one GPU); the converted snapshots go to `data/athenak/run_d/bgm_hi/`.
- **Our own converted snapshot** (SANE, a = +0.94, t = 8000, 151 MB; GitHub Release `data-v1`): `code/tools/fetch_own_grmhd.sh` downloads it into `data/bgm/` and checks its sha256.

## Layout

| Folder | What |
|---|---|
| `code/core/` | the physics library (header-only C++20): geodesics, disks, the analytic oracle, GRMHD readers, the lamppost model; CPU tests |
| `code/apps/` | **one folder per milestone**, each with the code of that version (`v0_1-newton-euler` … `v2_x-variants-cuda`), the frozen `v3_1-kerr-cuda-ui` (oracle of the golden images) and the current app `v4_0-metric-api` |
| `code/tools/` | fetch scripts, converters, validation and benchmark scripts, the timelapse pipeline |
| `code/tests/` | golden images and end-to-end tests |
| `docs/theory/` | **start here for the physics**: conventions and units, glossary and topic pages, each pointing to the code, tests and notes ([index](docs/theory/README.md)) |
| `docs/physics/` | the physics and engineering notes written along the way (decisions, derivations, measurements, failed attempts) |
| `docs/literature/` | reading notes on the main papers |
| `code/apps/v4_0-rtx5080-lab/` | experiments on RTX 5080 hardware features (not part of the app) |
| `docs/REFERENCES.md` | the papers, codes and data used, with links |
| `athenak/` | how our GRMHD simulation was built and run |

## Versions

| Version | What you see | New technique |
|---|---|---|
| v0.1 | 2D particles in orbit | Newton with Euler, Verlet and RK4; energy drift |
| v0.2 | 2D light bending | Schwarzschild null geodesics (Binet) |
| v0.3 | 3D shadow | CPU ray tracer |
| v0.4 | Accretion disk | ISCO, black body, redshift and Doppler |
| v0.5 | Real time | GLSL compute shader, NASA HDR sky |
| v0.6 | Rotating black hole | Kerr in Mino time, adaptive RK45, CUDA port |
| v0.7 | Cinematic GPU | Novikov-Thorne LUT, moving observer, bloom, ACES, video |
| v0.8 | Flight | timelike geodesics with thrust, HUD; OptiX denoiser (measured: not worth it) |
| v0.9 – v2.7 | Thick disk, turbulence, offline routes, radio and GRMHD, Kerr-Newman, de Sitter, wormhole, HDR10 | see `docs/physics/` |
| v3.1 | Interactive UI | Dear ImGui panel with epistemic-status badges |
| v4.0 | Refactor and refinement | Metric / DiskModel / Observer templates, analytic oracle, faster float path, asynchronous GRMHD playback, spherical inflow, jets, X-ray lamppost, orbit-assisted flight |
| v4.1 and later | Newer additions | polarised GRMHD transfer, test-particle debris (OptiX), 3D filamentary disk (artistic), wormhole free fall, Metal backend |

## Licence

MIT (see [LICENSE](LICENSE)). Third-party code and data keep their own licences and are fetched, not redistributed: see [CREDITS.md](CREDITS.md). If you use this work, please also cite what it builds on ([CITATION.cff](CITATION.cff), [docs/REFERENCES.md](docs/REFERENCES.md)).
