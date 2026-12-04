# Theory notes

What the physics in this ray tracer means, which equations the code uses, and where each piece is implemented and checked. Written for a programmer who knows some physics but is not a relativist.

The pages describe the current app, [`v4_0-metric-api`](../../code/apps/v4_0-metric-api/), and the shared library [`code/core`](../../code/core/). Older folders under `code/apps/` are historical versions. Where a lab note and the code disagree, these pages follow the code and say so.

## Reading order

| # | Page | Read it for |
|---|---|---|
| 1 | [Conventions and units](01-conventions-and-units.md) | units, signature, coordinates, camera, redshift, M in km and seconds |
| 2 | [Glossary](02-glossary.md) | one-paragraph meaning of each term (use it as a lookup) |
| 3 | [Geodesics](03-geodesics.md) | how light moves: Schwarzschild, Kerr, shadow, photon rings |
| 4 | [Frame dragging and precession](04-frame-dragging-and-precession.md) | Lense-Thirring precession, and what our tilted-torus measurement shows |
| 5 | [Other metrics](05-other-metrics.md) | Kerr-Newman, naked singularity, Schwarzschild-de Sitter, wormholes |
| 6 | [Numerical integration](06-numerical-integration.md) | integrators, step control, precision, escape tail |
| 7 | [Observers and flight](07-observers-and-flight.md) | camera frames, aberration, the flying ship, test particles |
| 8 | [Accretion disk models](08-disk-models.md) | every emission model in the app, and how physical each one is |
| 9 | [Radiative transfer, redshift, radio and GRMHD](09-radiative-transfer-and-grmhd.md) | brightness along a ray, synchrotron, simulation snapshots, polarisation |
| 10 | [Disk animation](10-disk-animation.md) | what moves in a video, and why that is not fluid dynamics |
| 11 | [Colour, HDR and cosmetics](11-colour-hdr-cosmetics.md) | from radiance to pixels; what is only appearance |
| 12 | [Verification](12-verification.md) | what an oracle is here; which claim is checked against what |

## How far to trust a statement

> **Accuracy notice.** These pages were written with AI assistance and cross-checked against the source code and, where possible, against primary sources and independent numerical checks. Despite that effort, not every statement is guaranteed to be correct, and the pages may change as errors are found. Use them as a guide, go to the cited source before relying on a result, and please report mistakes.

- **Code:** "the code does X" was read in the source.
- **Equations:** the main identities were also evaluated numerically with separate Python scripts during writing (these scripts are not part of the repository). [Verification](12-verification.md#checks-made-while-writing-these-pages) lists what was and was not checked that way.
- **Results:** numbers about renders, tests and simulations are copied from the lab notes, with the note linked. No build, test or render was run to write these pages, so "the test checks Y" does not mean it was re-run.
- **References** carry one of these marks:

| Mark | Meaning |
|---|---|
| **[read]** | read as a whole, with a reading note under `notes/literature/` (the note states its limits) |
| **[part]** | only the sections or equations used were read (during development, or in a literature check for these pages) |
| **[abstract]** | only an abstract or a search summary |
| **[exists]** | bibliographic data seen in a catalogue, search result or reference list; content not read |
| **[unverified]** | cited from general knowledge; check before relying on it |

The project's running list is [references.md](../REFERENCES.md); it uses `[read]`, `[summary]` and `[memory]`, and several of its `[read]` entries are partial readings.

## The lab notebook, by topic

`notes/physics/` is chronological: a note records what was true when it was written. Version numbers such as v0.7 or v4.0 refer to the app folders. Later notes can supersede earlier ones.

### Mechanics, geodesics, shadow
- [01 Newton and integrators](../physics/01-newton-euler.md)
- [02 Light in Schwarzschild (2D)](../physics/02-light-schwarzschild-2d.md)
- [03 CPU ray tracer](../physics/03-raytracer-cpu.md)
- [06 Kerr, CPU reference](../physics/06-kerr-cpu.md)
- [07b Photon rings](../physics/07b-photon-rings.md), [07b2 Lyapunov exponent in Kerr](../physics/07b2-kerr-lyapunov.md)
- [38 Analytic Kerr geodesics (second oracle)](../physics/38-analytic-kerr-geodesics.md)

### Observers, flight, particles, tilted disk
- [07c Moving observer](../physics/07c-moving-observer.md)
- [08a Pilot (timelike geodesic with thrust)](../physics/08a-pilot.md), [08b Flight interface](../physics/08b-flight.md)
- [42 Debris test particles](../physics/42-debris-test-particles.md)
- [43 SANE against ipole, hot spot, IR, tilted-torus precession](../physics/43-sane-hotspot-ir.md)

### Other metrics
- [21 Kerr-Newman and de Sitter on the GPU](../physics/21-kerr-newman-sds-gpu.md), [21e Kerr-Newman thin disk](../physics/21e-kerr-newman-disk.md)
- [23 Wormholes](../physics/23-wormhole-gpu.md)

### Disk and emission models
- [04 First thin disk](../physics/04-accretion-disk.md), [07a Novikov-Thorne](../physics/07a-novikov-thorne.md)
- [09a Spectrum and limb darkening](../physics/09a-disk-spectrum.md), [09a2 Soft edge](../physics/09a2-soft-edge.md)
- [09b Thick layer](../physics/09b-thick-disk.md), [09c Turbulence and hot spot](../physics/09c-turbulence-hotspot.md), [09c2 Slow light](../physics/09c2-slow-light.md)
- [24 Cosmetic disk texture](../physics/24-interstellar-disk-texture.md), [29 RIAF and Interstellar preset](../physics/29-riaf-and-interstellar-preset.md)
- [31 Spherical inflow](../physics/31-spherical-inflow.md), [35 Jet walls](../physics/35-jet-walls-dual-cone.md)
- [39 Lamppost emissivity](../physics/39-lamppost-corona.md), [40 Lamppost X-ray view](../physics/40-lamppost-xray-view.md)
- [47 Texture animation](../physics/47-disk-texture-animation.md), [48 Cost of 3D filaments](../physics/48-filament-performance.md)

### Radio, GRMHD, polarisation
- [22b Radio torus](../physics/22b-radio-torus.md), [22b3 Flux calibration](../physics/22b3-radio-calibration.md)
- [22f Illinois snapshot format](../physics/22f-grmhd-snapshot.md), [22f-b Snapshot reader](../physics/22f-b-grmhd-reader.md), [22f2 Neural compression (side study)](../physics/22f2-neural-compression.md)
- [22g Own AthenaK runs](../physics/22g-run-own-grmhd.md), [34 Magnetisation cut](../physics/34-grmhd-sigma-cut.md)
- [41 Comparison with ipole](../physics/41-ipole-comparison.md)
- [45 Run diagnostics, wormhole figures, EVPA clip](../physics/45-grmhd-diagnostics-and-james2015.md)
- [46 3D filaments, optical GRMHD, GPU solver and SPH experiments](../physics/46-interstellar-3d-grmhd-gpu-and-grsph.md)

### Numerics and performance
- [05 Real-time compute shader](../physics/05-realtime-gpu.md), [06b Kerr on CUDA](../physics/06b-kerr-cuda.md), [08c Denoiser](../physics/08c-optix-denoise.md)
- [22h Kernel optimisation](../physics/22h-gpu-optimization.md), [27 Float robustness](../physics/27-float-robustness.md)
- [30 Escape tail](../physics/30-analytic-escape-tail.md), [32 Step control](../physics/32-step-control.md), [33 DOP853 and three bugs](../physics/33-dop853.md)
- [36 First GPU profile](../physics/36-ncu-first-profile.md), [37 Playback cost](../physics/37-grmhd-playback-cost.md), [44 GPU audit, polarised transfer](../physics/44-rtx5080-audit-and-phase2.md)
- Two notes share the number 42: [debris](../physics/42-debris-test-particles.md) and [Metal port](../physics/42-metal-port.md)

### Image, video, interface, sky, literature
- [05b Real sky](../physics/05b-real-sky.md)
- [07d Cinematic GPU](../physics/07d-cinematic-gpu.md), [07e Video](../physics/07e-video.md), [08d Cinematic polish](../physics/08d-cinematic-polish.md)
- [10 Offline routes](../physics/10-offline-routes.md), [11 Time-lapse](../physics/11-timelapse.md), [25 HDR video](../physics/25-video-hdr.md)
- [26 What could be seen, and epistemic status](../physics/26-realistic-naked-eye-views.md), [28 Interactive UI](../physics/28-interactive-ui.md)
- [Checks against the literature](../physics/lit-verification.md)
