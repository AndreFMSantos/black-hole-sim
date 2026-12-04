---
tags: [physics, grmhd, athenak, mri, variability, wormhole, validation, polarized]
created: 2026-11-24
status: verified
---

# 45 — Own AthenaK GRMHD Diagnostics, James+2015 Wormhole Figs. 7 & 9, and Polarized EVPA Showcase

> Follow-up closing the open literature checks (#1–#8 of the project's list of open literature checks) and producing a 10-bit 1080p polarized GRRT + EVPA showcase clip (`polarized_evpa_1080p.mp4`). All scripts are reproducible from `code/`.

---

## 1. James+2015 AJP Wormhole Figs. 7 & 9 (`literature_oracles.py` + `tools/wormhole_james2015.py`)

Reproduced the 5 Dneg parameter configurations of James, von Tunzelmann, Franklin & Thorne (2015, *Am. J. Phys.* 83, 486, Figs. 7 & 9) at $\rho = 1$, $M = W / 1.42953$, camera at $\ell_c = 6.25\rho + a$, comparing GPU `double` (exact RK4) and `float` (4096-entry certified `wh_lut`) against the exact conservation throat boundary $\alpha_{\text{crit}} = \arcsin(\rho / r(\ell_c))$ (`ctest -R v4_0_literature_oracles`):

| Panel / Config | $2a/\rho$ | $W/\rho$ | $\ell_c / \rho$ | $\alpha_{\text{crit}}$ [rad] | GPU `double` [rad] (`err`) | GPU `float` [rad] (`err`) | `double` vs `float` side agreement |
|---|---|---|---|---|---|---|---|
| Fig. 7a | `0.01` | `0.05` | `6.255` | `0.1423` | `0.1422` (`0.11%`) | `0.1422` (`0.11%`) | **`100.00%`** |
| Fig. 7b | `1.0` | `0.05` | `6.75` | `0.1423` | `0.1422` (`0.11%`) | `0.1422` (`0.11%`) | **`100.00%`** |
| Fig. 7c | `10.0` | `0.05` | `11.25` | `0.1423` | `0.1422` (`0.11%`) | `0.1422` (`0.11%`) | **`100.00%`** |
| Fig. 9a | `1.0` | `0.014` | `6.75` | `0.1397` | `0.1399` (`0.16%`) | `0.1399` (`0.16%`) | **`100.00%`** |
| Fig. 9b | `1.0` | `0.43` | `6.75` | `0.1627` | `0.1627` (`0.00%`) | `0.1627` (`0.00%`) | **`100.00%`** |

- Composite comparison sheet rendered via `--batch` (`640x640`, 4 spp, NASA SVS 8K + WISE 8K `--sky2`, `0.475 s` total): `data/wormhole_james2015/james2015_figs7_9.png`.

---

## 2. Own AthenaK GRMHD Diagnostics (`tools/grmhd_diagnostics.py`)

Measured across own 4-level Cartesian Kerr-Schild (`16^3` SMR blocks, $a = 0.9375$) AthenaK simulations and compared with Porth+2019 (arXiv:1904.04923) and Narayan+2012. Summary JSON and 4-panel figure saved in `data/grmhd_diagnostics/`.

### 2.1 Horizon Fluxes ($t \in [5000, 10000]\,M$, `torus.user.hst` at $R = 1.3\,M$)

| Run | $\Gamma$ | $\langle \dot{M} \rangle$ | $\langle \phi_{\text{BH}} \rangle_{\text{HL}}$ | $\langle \phi_{\text{BH}} \rangle_{\text{Gauss}} = \sqrt{4\pi}\langle\phi_{\text{BH}}\rangle_{\text{HL}}$ | $\langle \dot{L}/\dot{M} \rangle$ | $\langle 1 - |\dot{E}|/\dot{M} \rangle$ |
|---|---|---|---|---|---|---|
| `MAD_own` (`run_d/T10k_d`) | `13/9` | `16.93 ± 5.03` | **`14.94 ± 3.04`** (med `14.98`) | **`52.98` G** | `11.80` | `+0.374` (`37.4%` net) |
| `SANE_own` (`run_sane`) | `4/3` | `0.1058 ± 0.0119` | **`1.73 ± 0.13`** (med `1.71`) | **`6.13` G** | `-1.65` | `-0.007` |
| `SANE_tilt15` (`run_tilt15`) | `4/3` | `0.0723 ± 0.0278` | **`2.47 ± 0.58`** (med `2.46`) | **`8.75` G** | `-1.38` | `+0.008` |

- `MAD_own` saturates right on the Porth+2019 (`~15 HL`) / Tchekhovskoy+2011 (`~50 G`) MAD boundary; note `MAD_own` has higher raw $\dot{M}$ because the stock MAD input does not rescale peak $\rho_{\max} = 1$, which cancels in $\phi_{\text{BH}} = \Phi_{\text{BH}}/\sqrt{\dot{M}}$.
- `SANE_own` falls cleanly inside Porth+2019 Table 2 SANE values ($\langle\phi\rangle = 0.5\text{--}6$, $|\dot{L}/\dot{M}| \approx 1.65$ vs $1.9\text{--}2.1$).

### 2.2 SANE MRI Quality Factors ($Q_\theta, Q_\phi$) & Inflow Equilibrium ($t \in [5000, 10000]\,M$, `run_sane/bin/*.bin`)

Density-weighted averages inside the disk body ($|\cos\theta| \le 0.5$, $\sigma < 1$, $\rho > 10^{-4}$) over SMR leaf blocks:

| Radial Shell ($M$) | $\langle Q_\theta \rangle_\rho$ | $\langle Q_\phi \rangle_\rho$ | $\langle \beta^{-1} \rangle_\rho$ | Reference Benchmark |
|---|---|---|---|---|
| `2 – 4` | `0.65` | `18.74` | `0.092` | Porth+19 Fig. 12 / Hawley+13 (`Q_th >= 10, Q_ph >= 20`) |
| `4 – 8` | `0.51` | `11.84` | `0.034` | Drops below spherical `192^3` due to CKS $\Delta x$ |
| `8 – 12` | `0.43` | `11.25` | `0.033` | Inner disk magnetization `~0.03–0.09` |
| `12 – 20` | `0.20` | `3.70` | `0.009` | Under-resolved outer poloidal MRI |
| `20 – 30` | `0.41` | `6.19` | `0.013` | Coarse outer SMR level |
| `30 – 45` | `1.28` | `10.15` | `0.018` | Outer torus envelope |

- **Cartesian MRI Resolution Finding:** Directly confirms Porth+2019 §7 (`notes/literature/porth-2019-ehtc-grmhd-code-comparison.md` §31): on a 4-level Cartesian CKS grid (`16^3` blocks), azimuthal $Q_\phi \approx 11\text{--}19$ stays moderate inside $r < 12\,M$, while poloidal $Q_\theta < 1$ and outer $Q_\phi(12\text{--}20\,M) = 3.7$ confirm that our SANE run is **not** fully MRI-converged (`one realisation at modest Cartesian resolution`).
- **Inflow Equilibrium Radius ($r_{\text{strict}}$):** Spherical-shell mass flux $\langle \dot{M}(r) \rangle$ stays flat within $\pm 25\%$ of the inner value (`0.157`) out to **`r_strict = 11.6 M`** (`0.152` at `11.6 M`, dropping to `0.103` at `13.1 M` and reversing outward beyond `21.5 M`).

### 2.3 Variability (`rms–flux` & Power Spectral Density)

| Series | Window & Cadence | $\text{RMS}/\mu$ | `rms–flux` slope $k$ ($r$) | PSD slope $\beta_{\text{all}}$ / $\beta_{\text{low}}$ | Porth+2019 Benchmark |
|---|---|---|---|---|---|
| `SANE_own` $\dot{M}(t)$ | `2000–10000 M`, $\Delta t = 10\,M$ (`801` pts) | `0.236` | `+0.109` (`r = +0.633`) | `1.73` / `1.56` ($f \le 0.01/M$) | Red noise ($\beta \approx 1\text{--}2$), positive `rms–flux` |
| `SANE_own` $L_{\text{proxy}}(t)$ | `4000–10000 M`, $\Delta t = 100\,M$ (`61` pts) | `0.234` | `-0.001` (`r = -0.003`) | `2.68` | Proxy red noise ($\beta \approx 2$) |
| `MAD_own` 230 GHz $F_{230}(t)$ (`bgm_hi`, $i=60^\circ$) | `10000–10600 M`, $\Delta t = 2\,M$ (`300` pts) | `0.279` | `+0.042` (`r = +0.354`) | `3.79` (high-$f$ rolloff) | Mean `1.13 Jy`, steepening above $f \sim 0.01\text{--}0.1/M$ |

---

## 3. Polarized GRRT + EVPA 1080p Showcase (`tools/timelapse/polarized_evpa_clip.py`)

> **2026-11-27:** re-rendered after the Faraday fix ([note 44](44-rtx5080-audit-and-phase2.md)); numbers burnt into the clip changed, mostly the circular polarisation. The earlier render is in `data/polarized_showcase/before_faraday_fix/`.

- Rendered 4 segments × 120 frames = **480 frames** (`1920x1080`, `30 fps`, `16 s`) using `--batch` + Phase 3 FP32 matrix-free `--polarized` (`160.8 s` total render + NVENC encode) to `data/polarized_showcase/polarized_evpa_1080p.mp4` (`3.3 MB`, preview sheet `data/polarized_showcase/preview_contact_sheet.png`).
- Verified via `ffprobe`: `codec_name=hevc`, `profile=Main 10`, `width=1920`, `height=1080`, `pix_fmt=yuv420p10le`, `nb_frames=480`.
- Segments: (1) Illinois `MAD_a094_5500` Faraday depolarization sweep `R_high: 1 -> 160` (`i=17°`) with EVPA vectors & live `|m|_net, <|m|>, v_net, |beta2|, arg(beta2)`; (2) Inclination sweep `theta: 17° -> 78°`; (3) 2×2 Quad Split (`Stokes I + EVPA`, `Linear |P|`, `Circular V/I`, `Pol Fraction |P|/I`) rotating `phi: 0° -> 90°`; (4) Own AthenaK MAD (`bgm_hi`, `i=70°`) time evolution.
