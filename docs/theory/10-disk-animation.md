# Disk animation and its limits

## In plain language

When a procedural disk texture moves in a video made with this app, **no gas is being simulated**. The renderer takes a noise pattern and rotates it. Inner gas should orbit much faster than outer gas, and that creates a problem: a fixed pattern rotated at different speeds is stretched into ever thinner spirals until it turns into rings or a blur. Real turbulent structures are destroyed and replaced. The schemes below imitate that so the picture stays lively. They are visual devices.

The exceptions: GRMHD snapshots come from a simulation (with limits on playback), and debris particles follow real geodesics.

## What each thing does with time

The angular rate used for patterns is `Ω(r) = 1/(r^{3/2} + a)`. Applying it away from the equator, or in metrics other than Kerr, is an approximation. `--time` is the disk time in `M`; `--disk-rate` is `M` per second of video.

| Element | Motion | Winds up without bound? | Physics content |
|---|---|---|---|
| thin-disk default noise and `--disk-tex` | sheared by `Ω(r)`, cross-faded between two copies | no | none (look) |
| thick-layer turbulence `--turb` | sheared by `Ω(r)` from `t = 0` | **yes** | the rate only |
| thick-layer thickness `--hr-var` | sheared by `Ω(r)` from `t = 0` | **yes** | the rate only |
| thick-layer 3D filaments `--disk-filaments` | sheared by `Ω(r)`, renewed on radial clocks | no | none (look) |
| spiral arms `--disk-arms` (thin disk or layer) | rotate rigidly at `Ω(r_pattern)` | no | none: an imposed pattern |
| rings `--disk-rings` (thin disk or layer) | static, axisymmetric | no | none |
| hot spot `--spot` (thick layer or GRMHD) | a Gaussian orbiting at `Ω(r_spot)`; keeps its shape (its strength can pulse with `--spot-flare` in the layer) | no | orbital period only |
| GRMHD static | frozen | | one simulation instant |
| GRMHD playback | snapshot sequence, optionally interpolated | | simulation data, interpolated for display |
| debris | each particle on its geodesic | | test-particle motion |
| camera auto-orbit, routes | the camera moves | | see [observers](07-observers-and-flight.md) |

## Two-copy cross-fade (thin disk)

Each of two copies of the pattern is sheared only for ages in `[−14 M, +14 M]` (cycle 28 M), half a cycle apart. A copy jumps back only while its weight is zero. The mix is rescaled by `1/sqrt(w0² + w1²)` to keep the contrast of independent noise, and every new life samples a different part of the noise (the sequence repeats after 64 lives). At time 0 the image equals the static one.

Limitation: all radii renew at the same moments, and at large radius a structure is replaced after turning only a little.

## Radial clocks (3D filaments)

- Overlapping bands spaced 0.25 in `ln r` have independent clocks; a point mixes 2 bands with 3 copies each.
- A copy lives while the gas at its band centre turns 3 radians, so lifetime is proportional to `1/Ω`.
- A copy's weight is zero when it is born and when it dies; band offsets use the golden ratio. No single instant renews the whole disk.
- The raw noise values are mixed, with variance preserved, before the non-linear shaping.

The idea that correlation time scales like `1/Ω` follows Lee & Gammie (2021), who model disk brightness fluctuations as a Gaussian random field and choose a correlation time proportional to `1/Ω_K`. This code does **not** implement their model. [Note 47](../physics/47-disk-texture-animation.md) records the comparison: a periodic "beat" in the rate of change (its amplitude at periods of 14 or 28 M, relative to the mean of the series) fell from 33.0 % to 2.7 %, at a higher rendering cost (about 20 to 35 ms per frame in its test). It also says these numbers do not measure what the eye notices, and that visual judgement in motion was still pending when written. The thin disk and the layer turbulence did not receive this scheme. [Note 29](../physics/29-riaf-and-interstellar-preset.md) describes the older unlimited shear of the thin disk.

## GRMHD playback

Between snapshots A and B the sampler reads each shifted in azimuth by `0.2 Ω(r)` times the time offset, then blends the fields linearly and re-normalises velocity and field. The factor 0.2 is the default of `--grmhd-pattern`. It was chosen by comparing against middle snapshots from **one** run at 230 GHz (five triplets for the mean errors). A shift at the full Keplerian rate did worse than none in the one triplet for which the note reports it ([note 22f-b](../physics/22f-b-grmhd-reader.md)). Each rendered image is still fast light.

## Time scales in videos

Check the number of `M` per video second before interpreting motion. At Sgr A* (4.297e6 solar masses) one `M` is 21.16 s; an orbit at `r = 10` (`a = 0`) takes 70.1 min. Different clips use very different speeds. Slow processes such as [precession of the tilted torus](04-frame-dragging-and-precession.md) cannot be seen in a clip covering a tiny part of a period.

## In this project

- [`shear.hpp`](../../code/core/include/bhs/shear.hpp), [`turbulence.hpp`](../../code/core/include/bhs/turbulence.hpp)
- GPU: [`interfaces.cuh`](../../code/apps/v4_0-metric-api/interfaces.cuh) (thin pattern), [`render.cu`](../../code/apps/v4_0-metric-api/render.cu) (filaments, turbulence, GRMHD blend)
- Tests: [`test_shear.cpp`](../../code/core/tests/test_shear.cpp), [`test_turbulence.cpp`](../../code/core/tests/test_turbulence.cpp), [`disk_windup.py`](../../code/tests/disk_windup.py), [`disk_filaments_anim.py`](../../code/tests/disk_filaments_anim.py)
- Offline prototype: [`anim_prototype/`](../../code/tools/anim_prototype/)
- Notes: [09c](../physics/09c-turbulence-hotspot.md), [47](../physics/47-disk-texture-animation.md), [48](../physics/48-filament-performance.md)

## References

- Lee & Gammie 2021, *Disks as Inhomogeneous, Anisotropic Gaussian Random Fields*, ApJ 906, 39, doi:10.3847/1538-4357/abc8f3. **[part]** (model and application sections)
- Neyret 2003, *Advected Textures*, Symposium on Computer Animation, doi:10.2312/SCA03/147-153. **[abstract]**
- Heitz & Neyret 2018, *High-Performance By-Example Noise using a Histogram-Preserving Blending Operator*, Proc. ACM Comput. Graph. Interact. Tech. 1(2), doi:10.1145/3233304. **[abstract]**

## Limits / open questions

- A naturally evolving texture without gas simulation remains a compromise between stretching and replacement.
- The Metal backend does not implement the 3D filaments ([note 47](../physics/47-disk-texture-animation.md)).
