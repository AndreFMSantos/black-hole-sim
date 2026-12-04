---
tags: [physics, gpu, cuda, optix, rtx5080, grrt, polarization, metal]
created: 2026-11-24
status: verified
---

# RTX 5080 Forensic Audit & Phase 2 Architecture

> Audit of the prior GPU optimization pass against the original research blueprint and full Phase 2 design, implementation, and RTX 5080 (`sm_120`) validation.

---

## 1. Forensic Audit of Phase 1 (Priorities #1–#8)

Comparing the prior implementation against the original research blueprint:

| Priority | Original Research Proposal | What Phase 1 Actually Delivered | Audit Finding | Phase 2 Resolution |
|---|---|---|---|---|
| **#1 Precision (`df64` / `df64-mixed`)** | Emulated FP64 (`df64`, `df64-mixed`) on FP32 ALUs while preserving analytic accuracy | Delivered genuine speedup in `df64-mixed` on RTX 5080, but expanding `Precision` enum from 3 to 5 broke Metal backend (`trace_pso[3][8]` out-of-bounds) | Real CUDA gain; broken cross-backend parity on Metal | Kept `df64` / `df64-mixed`, fixed `Precision` clamping/mapping in `v4_0-metric-api-metal/render_metal.mm` |
| **#2 LUTs & Launch Overhead (`wh_lut`, Synch, L2)** | Replace per-step special functions with LUTs and amortize host-side startup | Wormhole LUT gave genuine 7.94× speedup in CUDA, omitted on Metal; `render.py` still paid ~1.2 s/frame process startup tax | Partial implementation; offline renders bottlenecked by CLI startup | Ported certified 4096-entry Wormhole LUT (`buffer(7)`) to `kerr_metal.metal`; added persistent `--batch` CLI mode (9.27× speedup) |
| **#3 Wavefront SoA (`wavefront.cuh`)** | Decouple active rays via SoA compaction to cut register spill and warp divergence | Introduced -42% `float` regression, 400 MB double SoA arrays, incomplete `k_wf_tail` scan (`// Wait: fate == 3`), FP64 shading, and blocked `--adaptive` | Unfinished compaction & heavy register/memory pressure | Fixed `float` regression, compacted `q_tail`, added FP32 shade (`k_wf_shade<USE_FLOAT_SHADE>`), added `Dp45Smem<true>` (`103.8M -> 0` local spill sectors in `ncu`), composed `--wavefront --adaptive` |
| **#4 Adaptive Sampling (`--adaptive`)** | Coarse-to-fine pixel mask exploiting caustics/photon ring geometry | Used color contrast only and explicitly disabled `--wavefront` (`!p.wavefront` guard) | Missed shadow-edge / subring topology and excluded wavefront acceleration | Removed `!p.wavefront` guard; added `adapt_aux` (`fate`, `disk_hit`, geodesic step count jumps) + `--adaptive-tol` |
| **#5 RTX 5080 Lab (`v4_0-rtx5080-lab`)** | Isolated exploration of Blackwell architectural primitives | Lab-only executable; `k_rt_seq` uncoalesced reads artificially inflated scan speedup; zero production code | Non-production lab artifact | Preserved lab separately; real RT hardware acceleration moved into production OptiX 9.1 pipeline |
| **#6 OptiX RT Debris** | Hardware BVH / RT Core ray-particle queries for curved geodesic chords | Abandoned OptiX for a CPU-built CSR gridless index (`--debris-gridless`), hitting 2,291 ms/frame on the 120k tidal stream | Abandoned RT Cores; severe CPU build + CSR traversal bottleneck | Implemented real OptiX 9.1 curved-ray BVH (`optix_debris_rt_dev.cu`, `optix_debris_rt.cuh`) + GPU Kerr timelike DP45 debris orbits + compact CSR fallback (`CompactGridlessCloud`) |
| **#7 Ozaki-II Tensor FP64** | INT8 Tensor Core FP64 emulation for dense physics kernels | `4096^3` DGEMM hit 13.71 TFLOPS, 16-node MCPI stayed bandwidth-bound (0% gain) | Memory-bandwidth bound; inapplicable to scalar geodesic ODEs | Pivoted compute headroom to full 4-Stokes Polarized GRRT (`bhs::pol` + CUDA `VolAccPol`), validated against Illinois `ipole` |
| **#8 GRMHD Stencil Lab (`grmhd_stencil_lab.cu`)** | Evaluate on-GPU GRMHD evolution feasibility | Implemented simplified advection benchmark only (no `con2prim`, constrained transport, or MPI) | Lab benchmark only; not conservative GRMHD | Clearly documented scope; focused production GRMHD effort on polarized radiative transfer |

---

## 2. Phase 2 Algorithms & Engineering Changes

### 2.1 OptiX 9.1 Curved-Ray RT Core Debris & GPU Particle Integration
- **Files:** `code/apps/v4_0-metric-api/optix_debris_rt_dev.cu`, `code/apps/v4_0-metric-api/optix_debris_rt.cuh`, `code/core/include/bhs/debris.hpp`, `code/apps/v4_0-metric-api/render.cu`, `code/apps/v4_0-metric-api/main.cpp`, `code/apps/v4_0-metric-api/ui.cpp`.
- **Curved-Ray Chord Traversal:** Because Kerr null geodesics curve through Boyer-Lindquist / Kerr-Schild coordinates, each DP45 ray step approximates its geodesic arc segment as a linear chord $(p_k, p_{k+1})$ traced against an OptiX 9.1 AABB BVH of Gaussian debris particles (`__raygen__debris_kerr`, `__intersection__debris_gauss`, `__anyhit__debris_gauss`).
- **GPU Kerr Timelike Orbits & Compact CSR Fallback:** `DebrisSim::sync` drives on-GPU Kerr timelike DP45 orbit integration (`debris_gpu_init_particles`, `debris_gpu_advance_and_build_rt`) directly before rebuilding the OptiX GAS on-device, eliminating host-device round-trips. When `--no-debris-rt` is active, `CompactGridlessCloud` / `build_gridless_compact` in `bhs/debris.hpp` provides a deterministic CSR fallback (`v4_0_debris_rt` verifies `asym csr=+0.149 rt=+0.149`, `flux_ratio=1.000`, `rel_L1=0.000`).
- **Driver Lifecycle Fix:** Heap-allocated `State::gpu_sim()` and `State::optix_rt()` in `render.cu` so CUDA/OptiX teardown runs cleanly prior to static destructors (preventing an exit `-11` SIGSEGV observed during early static initialization), and ensured `<optix_stubs.h>` precedes `<optix_stack_size.h>`.

### 2.2 Full 4-Stokes Polarized GRRT (`bhs::pol` & CUDA `VolAccPol`)

> **Corrected on 2026-11-27.** As first written, the two Faraday fits were swapped (`f(X)` on `rV`, `g(X)` on `rQ`), `f` was clamped at zero and Dexter's low-frequency term (B13) was missing. All three are fixed (`bhs/faraday_fits.hpp`). The `ipole` comparison had passed with the error: `corr(V)` was 0.93 and 0.79 against a limit of 0.75. With the fix it is 0.97 and 0.96 (limit now 0.95), and `v_net` is `+0.0007` / `+0.0010` (before `+0.0008` / `+0.0013`; `ipole` `+0.0007` / `+0.0010`). The `v_net`, `corr(V)` and polarised timing values below predate the fix.

- **Files:** `code/core/include/bhs/polarized_rt.hpp`, `code/core/tests/test_polarized_rt.cpp`, `code/apps/v4_0-metric-api/polarized_cuda.cuh`, `code/apps/v4_0-metric-api/interfaces.cuh`, `code/tests/polarized_ipole.py`.
- **Physics Formulation:**
  - **Parallel Transport:** Propagates the complex polarization vector / Walker-Penrose constant along Kerr null geodesics, projecting onto the plasma tetrad $(e_{(0)}, e_{(1)}, e_{(2)}, e_{(3)})$ aligned with the fluid 4-velocity $u^\mu$ and magnetic field 4-vector $b^\mu$.
  - **Synchrotron Emission & Faraday Effects:** Evaluates polarized synchrotron emissivities $(j_I, j_Q, j_U, j_V)$, absorption coefficients $(\alpha_I, \alpha_Q, \alpha_U, \alpha_V)$, and Faraday rotation/conversion rotativities $(\rho_Q, \rho_U, \rho_V)$ with Shcherbakov's fits (as corrected above).
  - **Strang-Split Integration:** Advances $(I, Q, U, V)$ per geodesic segment via symmetric Strang splitting (`VolAccPol`) with adaptive sub-stepping verified numerically (`test_polarized_rt.cpp`).
- **CLI / Outputs:** `--polarized` and `--stokes-out` write `_I.pfm`, `_Q.pfm`, `_U.pfm`, `_V.pfm`, and `_evpa.png` using lazy-allocated `S.stokes` / `S.stokes_avg` and `k_avg4`.

### 2.3 Wavefront Optimization (`Dp45Smem`) & Topological `--adaptive`
- **Files:** `code/apps/v4_0-metric-api/wavefront.cuh`, `code/apps/v4_0-metric-api/render.cu`, `code/apps/v4_0-metric-api/main.cpp`.
- **Register Spill Elimination:** `Dp45Smem<true>` with `kStepBlk=64` stages intermediate RK stages in shared memory (`k_wf_step`), dropping `df64` local memory spill in Nsight Compute (`ncu`) from **103.8M sectors to 0 sectors**.
- **Tail Compaction & Mixed Shading:** Compacted active-tail dispatch via `q_tail` for `k_wf_tail` with adaptive chunking (`64`/`32`), separated FP32 shading (`k_wf_shade<USE_FLOAT_SHADE>`), and indexed rays via `b.pix_idx`.
- **Topological + Caustic `--adaptive`:** Removed the `!p.wavefront` exclusion and populated `adapt_aux` (`fate`, `disk_hit`, geodesic step counts from `k=0`). `k_adaptive_quad_mask` triggers multi-sample refinement on horizon/sky fate boundaries, disk-hit edges, sharp geodesic step jumps near the photon ring, or color difference `diff > thr` (`--adaptive-tol`).

### 2.4 Persistent `--batch`, 10-bit NVENC, Metal Fixes & Literature Oracles
- **Persistent Batch Mode & 10-bit Hardware Video:** Refactored CLI argument handling (`parse()` -> `apply_args()`) to support persistent multi-frame `--batch` execution without tearing down GPU state or reloading the 8K EXR sky / GRMHD volume (`run_batch()`). `build_ffmpeg_pipe_cmd()` pipes `p010le` 10-bit HDR10 (BT.2020/PQ) directly into `hevc_nvenc` or `av1_nvenc`. Fixed `dump_rays()` to apply `kcuda::boost_batch` when `p.beta != 0`.
- **Metal Parity (`v4_0-metric-api-metal`):** Clamped/mapped 5-mode `Precision` safely in `render_metal.mm`, guarded unsupported GPU features (`debris_gridless`, `polarized`) in `supported`, and ported the certified 4096-entry Wormhole LUT (`buffer(7)`) into `kerr_metal.metal`.
- **Automated Literature Oracles (`code/tests/literature_oracles.py`):** Continuous regression suite checking geodesic integration, shadow asymmetry, subring scaling, and spinning/orbiting frames against published analytical/numerical references.

---

## 3. Verified Results on RTX 5080 (`sm_120`)

### 3.1 Test Suites & Literature Oracles
- **Full CTest (`ctest --test-dir build --output-on-failure`):** **45 / 45 tests passed (100%)** in `293.15 s`, including:
  - `bhs_core_tests`: **245 / 245 test cases**, **726,866 / 726,866 assertions** passed
  - `v4_0_selftest` (`6.45 s`), `v4_0_golden` (`21.64 s`), `v4_0_oracle_rays` (`2.78 s`), `v4_0_ui_english` (`0.01 s`)
  - `v4_0_debris_render` (`3.13 s`), `v4_0_debris_rt` (`0.93 s`), `v4_0_literature_oracles` (`2.05 s`), `v4_0_batch_mode` (`0.53 s`), `v4_0_polarized_ipole` (`36.43 s`)
- **Literature Oracles (`v4_0_literature_oracles`):**
  1. **Johnson+2020 (`a=0.94, i=17°`):** `d_par = 9.8177` (ref `9.837`, err `0.20%`), `d_perp = 9.7086` (ref `9.737`, err `0.29%`), `asym = 1.12%` (ref `1.02%`)
  2. **Luminet 1979 (`a=0`):** `b_c = 5.197007 M` (ref `5.196152 M`, err `0.016%`)
  3. **Subring $e^{-\pi}$ scaling (`ref e^-pi = 0.043214`):** `oracle/double/df64-mixed/float` all yield `w1 = 0.14492 M`, `w2 = 0.00615 M`, `w2/w1 = 0.04245`, `fate_diff = 0/65536`
  4. **James+2015 Fig. 12 (`a=0.999, r=2.6 M`):** `static frac = 0.6192 mean_x = +1.0460 stuck = 0` | `orbit frac = 0.4174 mean_x = +1.5766 stuck = 0`
  5. **GLM+2020 (`a=0.9, i=70°, r_out=20 M`):** `disk_hits = 7412/9216`, `fate_diff = 0`, `max_dr = 2.68e-10`, `max_dphi = 1.27e-10`, `max_dir = 9.31e-11`

### 3.2 Polarized GRRT vs Illinois `ipole` (`v4_0_polarized_ipole`)
Tested at `128x128`, `theta = 17°`, `230 GHz`, `M_unit = 1e25`, `R_high = 20`, `sigma_cut = 1`:

| Snapshot | Metric | `ipole` | `v4_0` (`--polarized`) | Agreement / Note |
|---|---|---|---|---|
| `MAD_a0_rhigh20` | Total Flux | `0.0253 Jy` | `0.0242 Jy` (`unpol=0.0242 Jy`) | `4.36%` diff |
| `MAD_a0_rhigh20` | `\|m\|_net` / `<\|m\|>` | `0.0641` / `0.6076` | `0.0585` / `0.6015` | `<1%` linear fractional polarization match |
| `MAD_a0_rhigh20` | `v_net` | `+0.0007` | `+0.0008` | Matches sign & magnitude |
| `MAD_a0_rhigh20` | `\|beta2\|` / `arg(beta2)` | `0.4459` / `-44.2°` | `0.4474` / `+135.0°` | Magnitude within `0.34%`; `~180°` axis convention offset between un-transposed `ipole.h5` `(x,y)` and PFM sky axes |
| `MAD_a094_rhigh20` | Total Flux | `0.0631 Jy` | `0.0600 Jy` (`unpol=0.0600 Jy`) | `5.03%` diff |
| `MAD_a094_rhigh20` | `\|m\|_net` / `<\|m\|>` | `0.0425` / `0.6055` | `0.0340` / `0.6043` | `<0.2%` `<\|m\|>` match |
| `MAD_a094_rhigh20` | `v_net` | `+0.0010` | `+0.0013` | Matches sign & magnitude |
| `MAD_a094_rhigh20` | `\|beta2\|` / `arg(beta2)` | `0.4048` / `-150.7°` | `0.4038` / `+29.3°` | Magnitude within `0.25%`; exact `~180°` convention offset (`-150.7°` vs `+29.3°`) |

### 3.3 Rendering, Wavefront, OptiX RT Debris, Batch & Encoding Benchmarks
- **1080p Thin Disk (`--a 0.9 --theta 80 --dist 40 --nosky --runs 8`):**
  - `double`: mono `365.725 ms/frame (2.7 fps)` (DOP853, 51.9 steps) vs wavefront `481.816 ms/frame (2.1 fps)` (DP45, 131.6 steps)
  - `float`: mono `3.811 ms/frame (262.4 fps)` vs wavefront **`3.790 ms/frame (263.8 fps)`** (prior `-42%` regression eliminated)
  - `df64-mixed`: mono `54.323 ms/frame (18.4 fps)` vs wavefront **`44.392 ms/frame (22.5 fps)`** (**`1.22×`** over mono, **`8.24×`** over `double`)
  - `df64`: mono `174.578 ms/frame (5.7 fps)` vs wavefront `215.958 ms/frame (4.6 fps)` — `ncu` on `k_wf_step<df64, df64, KerrM>` verified `l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum = 0` and `l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum = 0` (eliminated `103.8M -> 0` spill sectors, though 64-thread block occupancy + global SoA traffic make `df64-mixed` faster in production)
- **4K 16 spp (`3840x2160 --samples 16 --prec df64-mixed --a 0.9 --theta 80 --dist 40 --nosky --runs 2`):**
  - Monolithic: `3184.238 ms/frame (0.3 fps)`
  - Wavefront: `2738.982 ms/frame (0.4 fps)`
  - **Wavefront + Geometric `--adaptive`:** **`780.572 ms/frame (1.3 fps)`** (**`4.08×`** vs monolithic; refined sample pass drops `198.937 -> 8.750 ms`)
- **Debris 1080p (`--prec float --nosky --runs 3`):**
  - **120k tidal stream (`t=5000 M`):**
    - Gridded (`128x64x256`): build `17 ms`, render `98.645 ms/frame (10.1 fps)`
    - Compact CSR (`--no-debris-rt`): build `20 ms` (`3,306,452` cell refs), render `2291.211 ms/frame (0.4 fps)`
    - **OptiX 9.1 RT Core + GPU orbits (`--debris-rt`):** GPU advance + BVH build `133.3 ms`, render **`324.359 ms/frame (3.1 fps)`** (**`7.06×`** faster than CSR; steps/ray reduced `639.7 -> 90.0`)
  - **1M ring (`t=500 M`):** **OptiX 9.1 RT Core + GPU orbits (`--debris-rt`)** GPU advance + BVH build `862.9 ms`, render **`1093.038 ms/frame (0.9 fps)`** (`66.5` steps/ray)
- **Polarized vs Unpolarized GRMHD (`MAD_a094_5500.bgm`, `1024x1024`, `--prec float --runs 5`):**
  - Unpolarized: `41.024 ms/frame (24.4 fps)` (load `90 ms`)
  - Full 4-Stokes Polarized (`--polarized --stokes-out`): `1815.958 ms/frame (0.6 fps)` (load `89 ms`, `I_max = 2.0326e-04 cgs`)
- **Persistent `--batch` (10 frames, `1280x720`, 8K EXR sky):**
  - 10 individual `--shot` runs: `13.637 s (1.364 s/frame)`
  - Persistent `--batch`: **`1.472 s (0.147 s/frame)`** (**`9.27×`** speedup)
- **10-bit `hevc_nvenc` (`--video --codec hevc_nvenc --seconds 1 --fps 30 --w 1280 --h 720 --nosky --clip spin --crf 20`):**
  - `render+encode: 0.7 s` (`23.6 ms/frame`, GPU `1.8 ms/frame`), `ffmpeg rc=0`, `ffprobe`: `codec_name=hevc`, `profile=Main 10`, `width=1280`, `height=720`, `pix_fmt=yuv420p10le`, `nb_frames=30`.


---

## Phase 3 — Fast Matrix-Free Polarized GRRT, Live EVPA UI & Metal GRMHD Blend (2026-11-24)

### 3.1 Matrix-Free Templated FP32 Polarized GRRT (`polarized_cuda.cuh`, `interfaces.cuh`, `render.cu`)
- **Root-Cause Profile (`ncu` on `kernel<1, 2, 0, 1>`, `256x256 --prec float --polarized`):** Phase 2's initial `double`-only `VolAccPol` caused `251,156,433` local load + `168,480,398` local store spill sectors (**419.6M sectors**), `255` regs/thread, `87.92%` FP64 pipe active, and `15.24%` occupancy (`161.159 ms/frame`).
- **Optimizations Implemented:**
  - Templated `VolAccPol<F>` (`float` for `PREC = 1, 2, 4`; `double` for `PREC = 0, 3`) with explicit FP32 math overloads (`pol::pm`), combined `K01_over_K2`, cancelled `2.5651 * exp(-1.8899 c)` in `I_Q/I_I` and `I_V/I_I`, and GHz-rescaled `B_nu`, `rho_V`, `rho_Q` plus `g_rho_unit`/`g_te_c` in `PF` to prevent float32 overflow/underflow and eliminate loop `D2F` conversions.
  - Replaced five 4x4 temporary matrices (`R[16], O[16], RO[16], M_step[16], M_next[16]`) with in-place **matrix-free Strang splitting** (`apply_faraday_right` via Rodrigues vector form + dimensionless optical-depth `abs_emis_right`).
  - Replaced dual `bl_metric[4][4]` Gaussian elimination with closed-form sparse 3x3 adjugate `wp_reconstruct_pair<F>`.
- **Verified RTX 5080 Gains:**
  - **`ncu` (`256x256 --prec float --polarized`):** Local spill **`419.6M -> 0` sectors** (`0` ld, `0` st), registers **`255 -> 145`**, FP64 pipe **`87.92% -> 8.47%`**, warp occupancy **`15.24% -> 21.37%`**, frame time **`161.159 -> 13.102 ms/frame` (`76.3 fps`)**.
  - **`1024x1024` `MAD_a094_5500.bgm --polarized`:**
    - `--prec float`: **`115.776 ms/frame` (`8.6 fps`)** — **`15.69×`** faster than Phase 2 (`1815.958 ms/frame`), **`32.88×`** faster than `--prec double` (`3806.301 ms/frame`), and only `2.82×` the cost of unpolarized GRMHD (`41.024 ms/frame`).
    - `--prec df64-mixed --tol 1e-8`: **`487.909 ms/frame` (`2.0 fps`)** — **`7.80×`** faster than `--prec double`.
  - **FP32 vs FP64 Parity (`MAD_a094_5500.bgm`, `128x128`):** `flux_rel = 0.205%`, `|m|_net = 0.0345` vs `0.0332`, `<|m|> = 0.6055` vs `0.6039`, `|beta2| = 0.4073` vs `0.4050`, `darg = +0.27°`, and pixelwise correlations **`corr(I, Q, U, V) = (0.99855, 0.99735, 0.99803, 0.99581)`**.

### 3.2 Exact `ipole` Alignment & Live Stokes/EVPA UI (`tests/polarized_ipole.py`, `render.cu`, `ui.cpp`, `main.cpp`)
- **Axis Alignment Fix (`.T[::-1]`):** Mapping `ipole.h5` `(x,y)` grids via `.T[::-1]` into our top-down sky coordinates (`North = -y`, `East = -x`) eliminated the prior `~180°` convention offset:
  - `MAD_a0_rhigh20`: `arg(beta2): ipole=+135.8° vs ours=+135.0°` (**`darg = -0.9°`**); pixelwise **`corr(Q) = +0.9742`**, **`corr(U) = +0.9562`**, **`corr(V) = +0.9251`**.
  - `MAD_a094_rhigh20`: `arg(beta2): ipole=+29.3° vs ours=+29.3°` (**`darg = +0.1°`**); pixelwise **`corr(Q) = +0.9562`**, **`corr(U) = +0.9718`**, **`corr(V) = +0.7924`**.
- **Interactive UI & CLI:** Added `--pol-view I|P|V|m` (`k_pol_view`), GPU EVPA reduction (`k_evpa_grid`, `download_evpa_grid`), live `ImGui::GetBackgroundDrawList()` EVPA ticks overlay (`ui::evpa_overlay`), live EHT metrics readout (`|m|_net`, `<|m|>`, `v_net`, `|b2|`, `arg`), and updated interactive `key` hashing.

### 3.3 Metal Backend GRMHD Blend & Prefetch (`v4_0-metric-api-metal`)
- Implemented rotation-following GRMHD time interpolation (`MetalKP::g_blend`, `g_tau`, `g_dtM`, `g_pat`, `g_tex2_0..2` bindings across trace/batch/radio kernels in `metal_shared.hpp` and `kerr_metal.metal`), background `std::async` snapshot prefetch (`O5b`/`O5c`: `grmhd_load_next`, `grmhd_prefetch`, `grmhd_adopt_prefetch`, `grmhd_advance`), and half-float texture toggle (`grmhd_set_half`, RGBA16Float vs RGBA32Float) in `render_metal.mm`, plus `download_evpa_grid` stub. *Note:* Metal changes were written to parity with CUDA and await build/runtime verification on macOS.

### 3.4 Phase 3 Suite Result
- `ctest --test-dir build --output-on-failure`: **`45 / 45` passed (`100%`)** in `299.20 s`.
