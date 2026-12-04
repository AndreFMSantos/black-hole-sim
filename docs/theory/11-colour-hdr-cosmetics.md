# Colour, HDR and what is cosmetic

## In plain language

The physics produces light intensities with a huge range. A screen shows a small range, so the image must be compressed. Every step here changes how things look. Some steps are necessary and neutral in intent, some are deliberate imitation of cameras. And many images in this project use **false colour**: colour that stands for a number.

## Kinds of colour

| Image type | What colour means |
|---|---|
| thin disk, layer (optical) | colour of a black body at the shifted temperature `g T` (`g = 1` where the shift is switched off; `g^s` with `--beaming`) |
| GRMHD "optical" mode | black-body colour of an invented temperature law: [artistic](08-disk-models.md#grmhd-snapshots) |
| radio (torus, RIAF, GRMHD) | false colour of `log10` brightness temperature |
| spherical inflow, jet walls, debris, lamppost | false colour of `log10` intensity |
| polarisation views | false colour of intensity, linear polarised intensity, `V/I` or polarised fraction, plus optional EVPA ticks. Polarised results currently have [a known error](09-radiative-transfer-and-grmhd.md#polarisation) |
| sky | a stored map (the optional second wormhole sky is infrared false colour) |

The false-colour scale is a black-red-yellow-white ramp ("afmhot"-like). Its range (`--tb-range`, `--sph-range`, `--lamppost-range`, `--cone-range`) changes how bright or extended a structure appears. Values are clipped at both ends. (The `V/I` and polarised-fraction views use their own colour schemes.) The debris views use `--sph-range`. The particle glow added by `--debris-overlay` is a fixed warm tint, not this ramp.

> **Screen colours are not the bare ramp.** The false-colour values enter the same image pipeline as optical light, so Reinhard or ACES tone mapping compresses them before display. With the default Reinhard, for example, the white top of the ramp comes out as a light grey (about 186 of 255 with no other effects). Do not read numbers back from pixel colours.

## Black-body colour

Planck's law is integrated from 380 to 780 nm in 5 nm steps against an analytic fit of the CIE 1931 colour-matching functions (Wyman, Sloan & Shirley 2013), converted to linear sRGB with negative components clipped. The fit constants in the code were compared with the paper's multi-lobe fit (its table of parameters and sample code). A table of 1024 entries, logarithmic from 500 K to 100000 K, is used at run time: below 500 K the result is black, above 100000 K the temperature is clamped. The overall radiance scale is arbitrary.

**Exposure.** By default the disk is scaled so that a black body at `--tpeak` has luminance `0.5 × exposure` before tone mapping (`--expose relative`). So changing `tpeak` or `f_col` does not change overall brightness as it physically would. `--expose physical` takes the reference from the unhardened black body at `tpeak`, so that `f_col` then changes the brightness; changing `tpeak` is still renormalised. The default `--exposure` is 3.

## Sky

The default map is NASA's star map (not included in the repository; fetched by script). It is multiplied by `--sky-exposure` (default 2). Its relation to the disk's brightness is arbitrary, and it receives lensing but **no Doppler or gravitational shift or brightening** ([note 07c](../physics/07c-moving-observer.md), [note 05b](../physics/05b-real-sky.md)). Filtering uses texture gradients from neighbouring pixels in 2 × 2 groups.

## From light to pixels

1. Optional: clamp the luminance of each sample.
2. Average the samples in linear light (`--accum hdr`, default). `ldr` applies Reinhard to each sample before averaging, to match the old CPU renderer, and then skips step 5.
3. Optional: denoiser.
4. Optional camera effects: chromatic aberration, bloom, glare, vignette.
5. Tone mapping: **Reinhard** on luminance `c/(1 + Y)` (default) or **ACES** (Narkowicz's fitted approximation, applied per channel with a 0.6 input scale).
6. Clip to [0, 1] and encode with a gamma of `1/2.2` (a plain power law, not the piecewise sRGB curve).
7. Optional grain.

Reinhard and ACES are both non-linear: **pixel values are not proportional to intensity**. For measurements use the linear HDR output (`--hdr`, `--stokes-out`, `--route-exr`).

## HDR10

`--hdr10 <peak>` replaces steps 5 and 6 (any grain is added to the PQ values, at half strength): one unit of linear light becomes `--hdr-nits` (default 120) cd/m²; luminance above 40 % of the peak (default 1000) is compressed smoothly; primaries are converted to BT.2020; the PQ transfer function is applied. The 3 × 3 matrix matches ITU-R BT.2087 and the PQ constants match ITU-R BT.2100, table 4. The PQ values at 100, 203 and 1000 cd/m² were recomputed here as 0.5081, 0.5807, 0.7518, matching [note 25](../physics/25-video-hdr.md). The nit level and peak are display choices. An HDR file does not make the colours more physical. A frame that is already PQ encoded must not be converted again.

## Cosmetic switches

| Setting | Effect |
|---|---|
| `--cinematic` | ACES, bloom 0.12, **beaming 0.5**, clamp 50, glare 0.10, grain 0.025, vignette 0.30, chromatic aberration 0.003 |
| `--beaming s` | weakens or strengthens the frequency shift as `g^s`: changes the disk's physics-based appearance |
| `--clamp` | limits very bright samples; removes energy |
| `--bloom`, `--glare`, `--grain`, `--vignette`, `--chroma` | imitation of optics and film |
| `--denoise optix` | a learned filter that can alter fine structure |
| default thin-disk noise | **on by default**; see [disk models](08-disk-models.md#thin-disk) |
| presets, textures, arms, rings, filaments | artistic |

The command-line help says the default look is "the physical one". That holds for post-processing (no cinematic effects), with the surface noise above as an exception.

## Could an eye see this?

Not from Earth: the angular sizes are tens of micro-arcseconds at most ([table](01-conventions-and-units.md#conversion-table)), and the radio images are not visible light. [Note 26](../physics/26-realistic-naked-eye-views.md) gives order-of-magnitude estimates for hypothetical nearby views, without relativistic effects and with inputs it marks as unverified: a hot disk would be dazzlingly bright, so a naked-eye view would be governed by glare and adaptation. No mode in the app models human vision.

## In this project

- [`blackbody.hpp`](../../code/core/include/bhs/blackbody.hpp), [`lut.hpp`](../../code/core/include/bhs/lut.hpp), [`skymap.hpp`](../../code/core/include/bhs/skymap.hpp)
- GPU: [`render.cu`](../../code/apps/v4_0-metric-api/render.cu) (`k_final`, `radio_rgb`, `sph_rgb`, `xray_rgb`), [`main.cpp`](../../code/apps/v4_0-metric-api/main.cpp) (`apply_cinematic`)
- Tests: [`test_realtime.cpp`](../../code/core/tests/test_realtime.cpp) (the table reproduces the colour function), [`test_disk.cpp`](../../code/core/tests/test_disk.cpp) (qualitative black-body colours), [`test_disk_emission.cpp`](../../code/core/tests/test_disk_emission.cpp) (spectrum), [`golden/golden.py`](../../code/tests/golden/golden.py) (pixel regression). [`check_hdr10.py`](../../code/tools/check_hdr10.py) is a manual comparison of one HDR frame. None of these compares the colours with an external colorimetry reference.
- Notes: [07d](../physics/07d-cinematic-gpu.md), [08c](../physics/08c-optix-denoise.md), [08d](../physics/08d-cinematic-polish.md), [24](../physics/24-interstellar-disk-texture.md), [25](../physics/25-video-hdr.md)

## References

- Wyman, Sloan & Shirley 2013, *Simple Analytic Approximations to the CIE XYZ Color Matching Functions*, [JCGT 2(2), 1-11](https://jcgt.org/published/0002/02/01/). **[part]**
- Narkowicz 2016, [*ACES Filmic Tone Mapping Curve*](https://knarkowicz.wordpress.com/2016/01/06/aces-filmic-tone-mapping-curve/) (blog post; curve constants and the 0.6 scale). **[part]**
- Reinhard, Stark, Shirley & Ferwerda 2002, *Photographic Tone Reproduction for Digital Images*, ACM Trans. Graph. 21(3), 267-276. The app uses only the simple `L/(1+L)` curve. **[exists]**
- ITU-R BT.2100-2 (PQ constants, table 4) and ITU-R BT.2087-0 (BT.709 to BT.2020 matrix). **[part]**
- SMPTE ST 2084 (PQ) and ITU-R BT.2020. **[exists]**

## Limits / open questions

- No spectral rendering of the sky; no calibrated photometry in the optical views; the HDR output was checked numerically, not on a calibrated display ([note 25](../physics/25-video-hdr.md)).
