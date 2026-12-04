---
tags: [physics, grmhd, sph, rtx5080, cuda, interstellar, rendering]
created: 2026-11-24
status: verified
---

# 46 — 3D Filamentary *Interstellar* Disk, Optical GRMHD, Cooled AthenaK $H/r \approx 0.12$, 104.8M-Zone GPU GRMHD & 1M-Particle GR-SPH

> Multi-track R&D and rendering summary on the RTX 5080 (`sm_120`). All scripts and binaries live in `code/` (`data/` outputs remain local and gitignored).

---

## 1. Track A — 3D Volumetric Filamentary *Interstellar*-Style Disk (`--disk-filaments`)

- **Implementation (`apps/v4_0-metric-api/{render.hpp, main.cpp, render.cu}`):**
  - Added `--disk-filaments <amp>` (default `0.0`, byte-identical for all existing modes/tests) inside `VolAccT::add()` (`hr > 0` 3D Gaussian volumetric layer).
  - Evaluates periodic sheared anisotropic fBm filaments in $(\ln r, \cos\phi_k, \sin\phi_k)$ with coupled thermal modulation (`T_fil`) and outer cold absorbing dust (`alpha_dust` for $r > 0.42\,r_{\text{out}}$), producing crisp concentric plasma threads, dark foreground dust silhouettes, and a clean lower lensed arch + photon ring.
- **Deliverables (`tools/timelapse/interstellar_3d_hd.py`):**
  - **4K Hero Still (`3840×2160`, `64 spp`, `df64-mixed --adaptive`):** `data/interstellar_3d/interstellar_3d_hero_4k.png` (`246.3 s`).
  - **30 s 4K HDR10 Showcase (`3840×2160`, `900` frames @ `30 fps`):** `data/interstellar_3d/interstellar_3d_4k_hdr.mp4` (`69 MB`, `--batch` render `883.4 s` = `0.982 s/frame` + `7.7 s` `hevc_nvenc` Main 10 `yuv420p10le` `bt2020` `smpte2084`). Note: fixed `--hdr10` CLI invocation in batch scripts (`--hdr10 1000`, since `--hdr10` consumes a numeric peak-nits argument in `main.cpp`).

---

## 2. Track B — Moderate Thin-Disk AthenaK Simulation ($H/r \approx 0.12$) & Optical GRMHD (`--grmhd-optical`)

- **AthenaK Cooling (`data/athenak/src/pgen/fluids/gr_torus.cpp`):**
  - Implemented `TorusCooling(Mesh *pm, const Real bdt)` via `user_srcs_func`: Noble+2009 / Penna+2010 covariant optically-thin $\beta$-cooling ($\nabla_\mu T^\mu_\nu = -\mathcal{L}\, u_\nu$) targeting $T_{\text{eq}}(r) = \frac{\pi}{2}(H/r)^2/r$ for $\sigma < 1$, $r > r_{\min}$. Compiled for `Kokkos_ARCH_BLACKWELL120=ON` (`data/athenak/build_thin/src/athena`).
  - Fixed `bin_convert.py` (`line.split("=", 1)`) and added `--hslope` to `code/tools/convert_athenak.py`.
- **Production Run (`data/athenak/run_thin_hr01_prod`, `tlim = 1000.0 M`, `792` MeshBlocks):**
  - Completed `26,667` cycles in `10,798.2 s` (`3.00 h`, `8.01 Mzcps`, `51` `.bin` dumps, zero `con2prim` failures/NaNs).
  - Density-weighted disk thickness ($r \in [6, 16]\,M$): cooled from $H/r = 0.1896$ (`<P/rho> = 0.00364`) at $t = 0$ to **$H/r = 0.1175$ (`t = 200 M`) → `0.1247` (`t = 500 M`) → `0.1293` (`t = 1000 M`, `<P/rho> = 0.00117`)**.
  - `t = 500..1000 M` converted (`192×128×128`, `max |u.u+1| ~ 1.4e-14`); 4K hero still rendered at `data/thin_hr01_showcase/thin_hr01_hero_4k.png` (`24 MB`).
- **Optical "Naked-Eye" GRMHD Mode (`--grmhd-optical`):**
  - Added `--grmhd-optical` in `render.hpp` / `main.cpp` / `render.cu` / `interfaces.cuh` to render GRMHD snapshots with visible-light blackbody emission/absorption and NASA starfield background (`thin_hr01_optical_v2.png` @ `--tau 0.08`, `363.7 ms/frame` 1080p `8 spp`).

---

## 3. Track C1 — Full GPU GRMHD Thin-Disk Solver (`v4_0-grmhd-solver`)

- **Implementation (`apps/v4_0-rtx5080-lab/grmhd_solver.cu`):**
  - 9-variable conserved state $(D, \tau, S_x, S_y, S_z, B_x, B_y, B_z, \psi)$ with **Newton-Raphson relativistic MHD `cons2prim`**, **Dedner GLM** $\nabla\cdot\mathbf{B}$ cleaning, **on-the-fly Cartesian Kerr-Schild** metric ($a = 0.94$), horizon excision ($r \le 1.05\,r_+$), Noble+2009 cooling ($H/r = 0.06$), and `.bgm` export.
- **RTX 5080 Measurements:**
  - `512 × 512 × 256` = **`67.11M` active zones** (`4,608 MB` ping-pong VRAM): `150` steps in `11,952.7 ms` = **`842.2 Mzcps`**, **`con2prim fails: 0`**, exported `data/bgm/GPU_solver_67M_hr006.bgm`.
  - `640 × 640 × 256` = **`104.86M` active zones** (`7,200 MB` ping-pong VRAM): `20` steps in `2,655.5 ms` = **`789.7 Mzcps`**, **`con2prim fails: 0`** (**105× faster** and **26× more cells** than AthenaK `double` on the same GPU).

---

## 4. Track C2 — GPU Relativistic SPH Gas-Particle Solver (`v4_0-grsph-lab`)

- **Implementation (`apps/v4_0-rtx5080-lab/grsph_lab.cu`):**
  - GPU uniform `128³` spatial hash (`k_count_cells` + `thrust::exclusive_scan` + `k_scatter`), **Wendland $C^2$** kernel density, ideal-gas pressure ($\Gamma = 5/3$), **Monaghan artificial viscosity** for shocks, Kerr-Paczyński-Wiita + Lense-Thirring frame-dragging gravity, and radiative cooling.
- **RTX 5080 Measurements:**
  - **`524,288` particles** (`200` steps, $t = 10\,M$): `740.8 ms` (**`3.70 ms/step` = `141.55 Mpart-steps/s`**), shock heating `u_mean = 0.00041`, `u_max = 0.00184`, exported `data/sph_showcase/sph_524k.bin`.
  - **`1,048,576` particles** (`100` steps, $t = 5\,M$): `1,203.7 ms` (**`12.04 ms/step` = `87.11 Mpart-steps/s`**, `83 Hz` real-time 1M-particle hydrodynamics).
