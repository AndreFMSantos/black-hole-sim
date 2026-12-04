// v0.6b/v0.7d/v0.7e — Kerr on CUDA (RTX 5080). Same options as v0_6-kerr-cpu for direct comparison.
// See --help. Modes: --shot (PNG), --video (mp4 via ffmpeg), --selftest, and (with none of these) the interactive window.
#ifdef __APPLE__
#include "../v4_0-metric-api-metal/gl_loader_mac.hpp"  // OpenGL 4.1 core on macOS (the frame comes from Metal; GL only presents it)
#else
#include "../v0_5-realtime-gpu/gl_loader.hpp"
#endif

#include <algorithm>
#include <array>
#include <bhs/camera.hpp>
#include <bhs/debris.hpp>
#include <bhs/freefly.hpp>
#include <bhs/resolution.hpp>
#include <bhs/wormhole_orbit.hpp>
#include <bhs/disk_emission.hpp>
#include <bhs/grmhd.hpp>
#include <bhs/sds.hpp>
#include "ui.hpp"  // plain data (ui::State, ui::FlightMap) is used by the render loop; the panel functions (ui.cpp) exist only with BHS_IMGUI
#include <bhs/novikov_thorne_kn.hpp>
#include <bhs/wormhole.hpp>
#include <bhs/kerr.hpp>
#include <bhs/kerr_analytic.hpp>
#include <bhs/lamppost.hpp>
#include <bhs/lorentz.hpp>
#include <bhs/lut.hpp>
#include <bhs/novikov_thorne.hpp>
#include <bhs/png.hpp>
#include <bhs/route.hpp>
#include <bhs/exr_loader.hpp>
#include <bhs/synchrotron.hpp>
#include <bhs/torus.hpp>
#include <bhs/turbulence.hpp>
#include <bhs/vec3.hpp>
#include <atomic>
#include <chrono>
#include <thread>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <memory>
#include <string>
#include <vector>
#include <random>

// Limits of the GPU-vs-CPU selftests: the CUDA values compare FP64 with FP64. Apple GPUs have no FP64 (float inputs, df64 arithmetic), so the Metal build uses the
// float-appropriate limit of the pre-v4.0 Metal app for each check. The CUDA build is unchanged.
#ifdef BHS_BACKEND_METAL
#define GPU_LIM(cuda_lim, metal_lim) (metal_lim)
#define BHS_BACKEND_NAME "Metal"
#else
#define GPU_LIM(cuda_lim, metal_lim) (cuda_lim)
#define BHS_BACKEND_NAME "CUDA"
#endif
#include <map>

#include "denoise.hpp"
#include "flight.hpp"
#include "data_dir.hpp"
#include "camera_limits.hpp"
#include "combos.hpp"
#include "presets.hpp"
#include "render.hpp"

using namespace bhs;
using Clock = std::chrono::steady_clock;

struct Cli {
  kcuda::Params p;
  std::string sky2;
  std::string shot, sky = BHS_SKY_DEFAULT, observer = "static";
  bool nosky = false, selftest = false, vsync = false, prec_set = false, samples_set = false, cinematic = false, help = false;
  int runs = 20, autoexit = 0;
  std::string dump_rays;  // R0.3: --dump-rays out.bin [--dump-grid N]: per-ray geodesic results on an N-wide grid of the camera (see tools/raycmp.py)
  int dump_grid = 256;
  bool dump_oracle = false;  // O4c: --dump-oracle: the per-ray dump is computed by the analytic CPU oracle (core/include/bhs/kerr_analytic.hpp), an independent truth, instead of the GPU kernel
  bool max_steps_given = false, profile_given = false;  // --max-steps; the interactive window defaults to a small budget (see main)
  // v0.7e: video
  std::string video, clip = "spin";
  int fps = 60, crf = 18;
  double seconds = 0;  // 0 = clip default
  double disk_rate = 0;  // v0.9c: M of disk time per second of video (0 = stopped)
  // v1.0: offline routes
  std::string route_file, route_out, workdir, codec = "h265", route_shot, grmhd_file, route_exr, grmhd_next;
  bool codec_set = false;
  std::string batch_file;
  bool batch_active = false;
  std::string stokes_out;
  double grmhd_tau = 0.0, grmhd_dt = 2.0, grmhd_pat = 0.2;
  int chunk = 60, first = 0, last = -1, route_frame = 0, crf16 = 16;
  double shutter = 0.5;
  bool resume = false;
  // v0.8b: voo
  std::string mode = "orbit", start = "orbit";
  double timescale = 5.0, move_scale = 1.0;
  bool fly_on = false; std::string fly_path; double fly_t = 0.0, fly_speed = 5.0; bool fly_scale = true, fly_face = false;  // --fly "dur:fwd,right,up,yaw,pitch,roll;..." --fly-t T --fly-speed S: scripted free-fly path (same rule as the UI free fly), the camera at time T
  bool wh_orbit = false; double wh_orbit_v[4] = {8, -0.3, 0.2, 0.0}; double wh_tau = 0.0;  // --wh-orbit l0,beta_l,beta_perp[,incl_deg] --wh-tau T: free-fall wormhole orbit, the camera at proper time T looking along its velocity
  std::string dump_frame;  // --dump-frame out.png: with --autoexit N, writes the window's last frame (image + panel + HUD as shown) and exits (Linux only; for tests)
  int res_mode = 0, res_custom_h = 540;  // --res: interactive render resolution (bhs::resolution::Mode)
  bool hud = true, hud_offline = false;
  std::string hdr_out;  // --hdr out.pfm: HDR average (after the denoiser, before bloom/tone mapping)
  bool radio_cal = false, fit_ne0 = false;  // v2.2b3: radio-mode calibration report (flux in Jy, ring in uas); --fit-ne0 fits ne0 to the target flux
  double d_pc = 0, flux_target = 0, ring_ref = 0, ring_win = 8.0;  // ring_ref: observed diameter (uas); ring_win: maximum radius (M) of the ring search         // source distance (pc) and target total flux (Jy)
  std::string radio_out;                    // --radio-out f.pfm: image in Jy/uas^2
  std::string ui_sheet;  // --ui-scenarios out.png: validates the panel's scenarios without a window (v3.1)
  int audit_n = 0; uint32_t audit_seed = 12345;  // --audit-float N [--audit-seed S]: float robustness audit (v2.7)
  std::string bench_playback; int play_first = 0, play_frames = 180; double play_rate = 10.0, play_fps = 60.0; bool play_nopf = false;  // O5: --bench-playback DIR [--play-first N --play-frames N --play-rate dumps/s --play-fps F --play-nopf]
  std::string selftest_blend;  // --selftest-blend DIR: GRMHD playback with time interpolation (needs mad_NNNNN.bgm in DIR)
  bool selftest_denoise = false, denoise_kernels = false;  // hud: interactive window (default on); hud_offline: --hud in --shot/--video
};

struct RadioStats { double flux_jy = 0, peak_jy_uas2 = 0, peak_tb = 0, ring_diam_uas = 0, ring_diam_M = 0, uas_per_M = 0, cx = 0, cy = 0; };
static RadioStats radio_measure(const kcuda::Params& p, int ss, double D_cm, std::vector<float>* pfm = nullptr);

static void print_help() {
  std::printf(R"(v3_1-kerr-cuda-ui — Kerr black hole on CUDA (v0.6b → v3.1, latest app) + cinematic render (v0.7d) + video (v0.7e)

Modes:
  --shot out.png      offline render (prints ms/frame per stage, steps per ray)   [--samples N] [--runs R]
  --integrator dop853|dp45   (O3) integrator of the double thin-disk/sky path (default dop853, run at tol/10; volume models and float always use DP45)
  --shot x --dump-rays out.bin [--dump-grid 256 --dump-oracle]   (R0.3) per-ray geodesic results on a grid over the camera instead of an image; compare with tools/raycmp.py
  --video out.mp4     H.264 video piped to ffmpeg   --clip spin|orbit|infall|flight [--fps 60] [--seconds S] [--crf 18]
  --selftest          GPU vs CPU (kerr::trace, NT, boost, accumulation); no window
  (nothing)           interactive window: mouse = orbit, wheel = distance; everything else is in the panel. Shortcuts: F1 hides the panel,
                      F flies the ship (flight keys below), Esc quits
                      (--autoexit N quits after N frames and prints the fps)

Scene (same as v0_6-kerr-cpu):  --w --h --a 0.9 --theta 80 --phi 0 --dist 40 --fov 40 --rin <isco> --rout 16 --tpeak 4200
                      --exposure 3 --sky-exposure 2 --nodisk --nodoppler --tol 1e-8 --sky map.exr --nosky
Disk:       --profile nt|newtonian        Novikov-Thorne (2048-point LUT) by default; newtonian = v0.4-v0.6
Flight (v0.8b): --mode orbit|flight   --start orbit|zamo|infall   --timescale 5 (M of proper time per real second)   --move-scale 0.5   --res native|1080|720|0.5|0.25|<height> (interactive render resolution; the panel and HUD stay at window resolution)   --nohud
            Flight: mouse (drag) look, Q/E roll, W/S forward/back, A/D sideways, Space/Shift up/down, Ctrl brake, +/- acceleration,
            , . time scale, Z pause, H HUD, Backspace reset, F orbit/flight mode (the mouse wheel only works in orbit mode)
            Free fly (panel button 'Free fly (no gravity)', every metric): W/S forward/back, A/D left/right, Space/Shift up/down, mouse look, Q/E roll, +/- speed, R face the hole, Backspace reset, F back to the orbit view;
            pure x, y, z movement without gravity; the camera stops at the horizon; in the wormhole it flies through the throat (l changes sign).
Observer:   --observer static|orbit|infall   |  --beta br,bth,bph  (velocity in c in the ZAMO frame)
            The disk gets aberration + Doppler (g * E'/E_zamo); the sky only aberration (no colour), as on the CPU.
Precision:  --prec double|float|mixed|df64|df64-mixed [--tol]  (float: tol >= 2e-5; df64: ~48-bit EFT on FP32; interactive: float by default)
Radio (v2.2b3): --emission dexter|leung  --theta-e-min T (default 0.3); --radio-cal --d-pc D [--flux-target Jy --fit-ne0] [--radio-out f.pfm]  total flux (Jy), peak I (Jy/uas^2), T_b and ring diameter (uas); with --fit-ne0 fits ne0 to the flux
Image:      --samples N          jittered sub-pixel samples (R2 per quad, seed --seed); HDR mean, tone mapping afterwards
            --accum hdr|ldr      hdr (default) | ldr = Reinhard PER SAMPLE before averaging (same as the CPU SSAA)
            --clamp L            per-sample luminance clamp (fireflies on the blue side of the Doppler shift; 0 = off)
            --tonemap reinhard|aces      reinhard by default (comparisons with the CPU); aces = Narkowicz
            --bloom s            HDR bloom (6-level Gaussian pyramid, added before tone mapping); 0 = off
            --turb a [--turb-scale 2] --spot r,phi_deg,size,amp --spot-flare t,w,boost --time T   (v0.9c, only with --hr) 3D lognormal turbulence rotating with the Kerr Omega(r) (differential rotation),
                                 hot spot orbiting at r (T -> T (1 + amp G)^(1/4)), flare = Gaussian pulse in time on top of amp; T = disk time in M (snapshot, no propagation delay);
                                 --disk-rate R advances time R M per video second; --clip disk
            --disk-model grmhd --grmhd dump.bgm [--munit 1e26 --mbh 6.5e9 --electrons const|rhigh|rhigh-single|prop --ti-te 3 --rhigh 20 --th-e-ratio 1 --nu-ghz 230 --tb-range 8,11 --grmhd-sigma-cut 0|1|25]
                                 (v2.2f) GRMHD MODE: a real snapshot (tools/convert_grmhd.py) as 3D textures; n_e = rho rho_unit/(m_p + m_e), B = |b| B_unit; the spin comes from the dump;
                                 electrons const: Theta_e = Theta (m_p/m_e)/(1 + Ti/Te); rhigh (EHT/ipole convention): Theta_e = (m_p/m_e)(2/9)/((2/3) + R/3) u/rho, R = (R_high beta^2 + 1)/(1 + beta^2); rhigh-single: Theta (m_p/m_e)/(1 + R) (before 2026-11-18); prop: Theta_e = th-e-ratio Theta
            --disk-model debris [--debris ring|stream|cluster --debris-n 20000 --debris-time T --debris-r rin,rout --debris-incl 2 --debris-speed 0 --debris-stream rperi,rapo_min,rapo_max --debris-retro --debris-gain G --debris-grid 128,64,256 --debris-seed S --sph-range lo,hi]
                                 (Level A) a CLOUD OF TEST PARTICLES on exact Kerr geodesics (no pressure, no collisions: AESTHETIC gas), advanced to the coordinate time T and rendered optically thin, I = int g^3 j ds,
                                 j = gain x number density, the velocity of a cell = mean of its particles. ring: near-circular orbits between rin and rout (latitude scatter --debris-incl deg); stream: bound orbits sharing the
                                 periapsis rperi with apoapsides in [rapo_min, rapo_max] (a tidal stream; it precesses and spreads); cluster: isotropic bound orbits between rin and rout (all inclinations).
                                 --debris-grid raises the resolution of the binning grid (offline: 192,64,512). False colour of log10 I in --sph-range. Kerr only.
            --disk-model cones [--cone-theta 30 --cone-width 0.0078125 --cone-alpha 5 --cone-rout 60 --cone-range -6,-1]
                                 (E2) jet walls, dual-cone model of Papoutsis et al. 2023: thin Gaussian ridges at theta_c and pi - theta_c, j ~ r^-alpha,
                                 free fall, optically thin, I = int g^3 j ds (frequency independent). Kerr only. False colour of log10 I
            --disk-model spherical [--sph-flow infall|static --sph-profile power|narayan --sph-alpha 4 --sph-rin <horizon> --sph-rout 200 --sph-range -7,-3]
                                 (E1) spherical inflow, Narayan, Johnson & Gammie 2019: optically thin BOLOMETRIC emission I = int g^4 j ds, gas falling freely from
                                 infinity (u_t = -1) or at rest; j = r^-alpha/(16 pi^2) or the paper's exact profile (narayan: a = 0, r > 2). Kerr only. False colour of log10 I
            --disk-model lamppost [--lamppost-h 6 --lamppost-range -4,1 --lamppost-samples 2000 --lamppost-plunge --lamppost-gamma 2 --lamppost-refl 0]
                                 (E4) X-RAY VIEW: a static point source (corona) on the axis at BL radius h lights the thin disk; the disk re-emits the reflected light
                                 isotropically; --lamppost-gamma G: the corona's photon spectrum is N(E) ~ E^-G, the image is the same in any band (a power law shifts
                                 self-similarly): I_obs ~ g^(2+G) eps(r), eps weighted by g_source->gas^(G-1); G = 2 (default) is the BOLOMETRIC view I_obs = g^4 eps_E(r).
                                 --lamppost-refl R: reflection fraction N_disk/N_infinity (Dauser et al. 2014); the disk brightness scales by R / R_geometric (0 = geometric); R_geometric is printed.
                                 Bolometric: I_obs = g^4 eps_E(r), eps_E from the analytic Kerr oracle (note 39, 40); false colour of log10 I relative to the
                                 brightest radius, --lamppost-range lo,hi. --lamppost-plunge: the disk reaches the horizon and the gas inside the ISCO falls on the geodesics with the ISCO\'s E and L. Kerr only; the corona itself is not drawn; --rout is the disk's outer edge
            --disk-model slab|torus [--torus rin,rmax[,gamma] --ne0 1e5 --plasma-beta 10 --ti-te 10 --theta-e-max 0 --nu-ghz 230 --mbh 6.5e9 --tb-range 8,11]
                                 (v2.2b) RADIO MODE: Fishbone-Moncrief torus (rin < rmax; bound torus) with thermal synchrotron (Dexter 2016, valid for Theta_e > ~3) and a
                                 toroidal field of constant beta; image in brightness temperature (afmhot false colour, log10 T_b in --tb-range), no sky; ne0 in cm^-3 at the
                                 pressure maximum; --theta-e-max T sets Theta_e = T (h-1)/(h_max-1) (the analytic torus is cold: electron heating is a model parameter); the camera must stay outside the gas (--dist >= 80); frequency --nu-ghz; the gas is not an optical black body
            --route r.json --route-out out.mp4 [--shutter 0.5 --chunk 60 --resume --first F --last L --workdir D --codec h265|prores --crf16 16]
            --route r.json --route-exr DIR [--first F --last L]   linear float32 HDR frames (frame_NNNNN.exr), resumes by skipping existing ones (v1.0b)
                                 (v1.0) [--route-exr DIR: linear float32 EXR frames] OFFLINE ROUTE: ship + view + disk from a JSON file, N samples per frame (--samples, default 64) with time stratified inside the
                                 shutter (physical motion blur; --shutter 0 turns it off), 16-bit output -> 10-bit H.265 (or ProRes), in blocks of --chunk frames with
                                 resume (--resume skips finished blocks) and final concatenation without recompression; same file => same frames (fixed seed)
            --route r.json --route-frame N --route-shot f.png   a single route frame to an 8-bit PNG (preview)
            --slowlight          (v0.9c2) slow light: the disk is seen at the emission time t_obs - (flight time - T_ref) instead of t_obs; only with --hr and time (turbulence/spot/flare)
            --hr h [--tau 10 --flare 0 --vol-sub 4]  (v0.9b) THICK disk: Gaussian layer in z with H/r = h at r = 10 (H/r = h (r/10)^flare),
                                 total vertical optical depth tau; radiative transfer along the ray (without the aesthetic noise); 0 = thin disk (default)
            --edge-soft s        (v0.9a2) soft outer edge: emission decays (smoothstep) between rout(1-s) and rout(1+s); the gas becomes semi-transparent (the ray continues behind it); 0 = hard cut (default)
            --edge-noise a       (v0.9a2) irregular edge: edge radius rout(1 + a(2n-1)), n = azimuth noise (0..0.5); 0 = circle
            --fcol f             (v0.9a, physical) spectral hardening factor: I = f^-4 B(f T), same bolometric flux; 1 = black body (default), 1.5-2 = stellar disk
            --limb none|chandrasekhar|eddington  (v0.9a, physical) electron-scattering limb darkening I ~ 1 + 2.06 mu (Chandrasekhar 1960, Table XXIV; eddington is an alias); flux conserved
            --expose relative|physical  relative (default): brightness renormalised to the peak of each LUT; physical: fixed exposure (ref. f = 1), --fcol/--limb change the brightness
            --beaming s          AESTHETIC, NOT PHYSICAL: g -> g^s only in the disk intensity (s < 1 reduces the Doppler asymmetry)
            --disk-tex amp[,fr,fphi,oct]   (v2.4) filamentary texture of the THIN disk: amp = contrast (lognormal, ~0.6-1.2), fr/fphi = radial (in ln r) and azimuthal frequencies (fr >> fphi stretches in azimuth), oct octaves; with --time the pattern is sheared by Omega(r)
            --wormhole ellis[,rho] | interstellar | rho,a,M   (v2.1d) wormhole: static camera at l = --wh-l (default 8 rho) and angular position --theta/--phi; rays that end at l < 0 see the 2nd sky (--sky2 EXR; without it the 1st is repeated; the interactive UI loads assets/sky/wise/wise_8k.exr, --no-sky2 turns it off); no disk, sky only. --wh-lmax (100 rho): where tracing stops and the flat tail begins
            --audit-float N [--audit-seed S]   (v2.7) FLOAT robustness audit: N random scenarios (Kerr, KN, naked KN, SdS, wormhole, radio torus; camera from near the horizon to 2000 M, poles, FOV 1-170, relativistic observer, layer/turbulence/slow light/bloom/glare/HDR10) at 96x54; fails on NaN/inf/negative in the HDR
            --charge Q   (v2.1a) Kerr-Newman: charge Q (in M); Delta = r^2 - 2r + a^2 + Q^2; Q^2 + a^2 > 1 = naked singularity (rays reaching r = 0.05 come out black). Thin disk and static observer; a^2 + Q^2 < 1: Kerr-Newman Novikov-Thorne/Page-Thorne disk (own ISCO, T(r) and redshift, v2.1e); naked Kerr-Newman: Newtonian profile and --rin
            --disk-arms m,pitch,amp[,r]   (v2.6) logarithmic spiral arms (m arms, pitch in degrees, amplitude 0-1) rotating as a rigid pattern with Omega(reference r); --disk-rings amp[,freq,gap]   radial rings with gaps (1D noise in ln r); --hr-var amp[,scale]   variable thickness (>= H(r)), only in layer mode (--hr). Aesthetic
            --lambda L   (v2.1c) Schwarzschild-de Sitter: cosmological constant L (M = 1, 0 < L < 1/9; a = 0, Q = 0); rays escape at r_c (cosmological horizon); the camera must stay between the horizons; --rin required with a disk; same restrictions as --charge
            --hdr10 peak [--hdr-nits 120]   (v2.5) HDR10 output: PQ + BT.2020 at 16 bit (frames, --route-out prores/h265 with metadata), no display tone mapping; 1 unit of light = hdr-nits cd/m2, soft shoulder up to peak cd/m2
            --glare s [--glare-thr 2 --glare-cap 1.5]   star-shaped glare (6 points) above the threshold (sources above --glare-cap are excluded from the glare, 0 = no limit), added in HDR   (aesthetic)
            --grain s            luminance-dependent film grain, AFTER tone mapping (fixed seed; 0 = off)
            --vignette s         soft vignette (0..1)                                           (aesthetic)
            --chroma s           radial chromatic aberration (fraction of the radius at the corner)           (aesthetic)
            --denoise none|optix  OptiX denoiser (HDR model, tensor cores according to NVIDIA) between the HDR mean and the bloom; only if compiled
                                 with BHS_OPTIX (code/tools/fetch_optix.sh); default none; key N in the window   [--denoise-albedo: albedo guide]
            --sample-offset K    index of the 1st sample (K > 0: all jittered); --hdr out.pfm writes the HDR mean
            --cinematic          AESTHETIC PRESET (not physical): aces + bloom 0.12 + beaming 0.5 + clamp 50 + glare 0.10 + grain 0.025
                                 + vignette 0.30 + chroma 0.003 (flags after the preset override it). The default look has none of these, but the thin disk still
                                 carries a COSMETIC brightness pattern: --smooth-disk removes it.
)");
}

// AESTHETIC preset (not physical): aces + bloom + beaming + clamp (v0.7d) and polish (v0.8d): glare, grain, vignette, chroma
static void apply_cinematic(kcuda::Params& p, bool on) {
  p.tonemap = on ? kcuda::Tonemap::Aces : kcuda::Tonemap::Reinhard;
  p.bloom = on ? 0.12 : 0; p.beaming = on ? 0.5 : 1.0; p.clamp_lum = on ? 50 : 0;
  p.glare = on ? p.cine_glare : 0; p.grain = on ? 0.025 : 0; p.vignette = on ? 0.30 : 0; p.chroma = on ? 0.003 : 0;
}

static void set_camera_basis(kcuda::Params& p, const bhs::whorbit::CameraBasis& b) {
  p.fwd[0] = b.fwd.x; p.fwd[1] = b.fwd.y; p.fwd[2] = b.fwd.z; p.right[0] = b.right.x; p.right[1] = b.right.y; p.right[2] = b.right.z;
  p.up[0] = b.up.x; p.up[1] = b.up.y; p.up[2] = b.up.z;
}

static bool parse_beta(const char* s, double b[3]) { return std::sscanf(s, "%lf,%lf,%lf", &b[0], &b[1], &b[2]) == 3; }

// Level A: the cloud behind --disk-model debris. Rebuilt when its specification changes (or the time goes backwards), advanced to p.debris_time, binned into the grid and uploaded;
// sync() returns true when the grid on the GPU changed (the caller restarts the accumulation).
struct DebrisSim {
  std::vector<bhs::pilot::Pilot> cloud;
  std::vector<double> key;
  double t = 0.0;
  bool built = false, uploaded = false;
  std::vector<float> A, B;
  std::string info, loaded_sph;
  bool sync(const kcuda::Params& p, std::string& err) {
    if (!p.sph_debris_path.empty()) {
      if (built && loaded_sph == p.sph_debris_path && std::abs(key.back() - p.debris_radius) < 1e-9) return false;
      FILE* f = std::fopen(p.sph_debris_path.c_str(), "rb");
      if (!f) { err = "cannot open --sph-debris: " + p.sph_debris_path; return false; }
      int n_raw = 0;
      if (std::fread(&n_raw, sizeof(int), 1, f) != 1 || n_raw <= 0) { std::fclose(f); err = "invalid --sph-debris header"; return false; }
      struct F4 { float x, y, z, w; };
      std::vector<F4> raw(n_raw);
      if (std::fread(raw.data(), sizeof(F4), size_t(n_raw), f) != size_t(n_raw)) { std::fclose(f); err = "truncated --sph-debris"; return false; }
      std::fclose(f);
      const double a = p.a;
      const double r_min = std::max(1.0 + std::sqrt(std::max(0.0, 1.0 - a * a)) + 0.05, 1.95);
      const double r_max = 45.0, mu_max = 0.97;
      const int nr = 64, nth = 32, nph = 128, n_cells = nr * nth * nph;
      const double l0 = std::log(r_min), dl = std::log(r_max / r_min);
      std::vector<F4> kept;
      kept.reserve(80000);
      const int stride = std::max(1, n_raw / 80000);
      for (int i = 0; i < n_raw; i += stride) {
        const F4& q = raw[i];
        const double r = std::sqrt(double(q.x) * q.x + double(q.y) * q.y + double(q.z) * q.z);
        if (r > r_min && r < r_max && q.w > 1e-5f) kept.push_back(q);
      }
      const size_t N = kept.size();
      std::vector<float> pos_inv2(4 * N), ucov(4 * N);
      std::vector<int> counts(n_cells, 0), part_cid(N, -1);
      for (size_t i = 0; i < N; ++i) {
        const double x = kept[i].x, y = kept[i].y, z = kept[i].z, u_th = kept[i].w;
        const double r = std::sqrt(x * x + y * y + z * z), mu = z / r;
        if (std::abs(mu) >= mu_max) continue;
        double ph = std::atan2(y, x); if (ph < 0.0) ph += 2.0 * M_PI;
        const double ur = (std::log(r) - l0) / dl, um = (mu + mu_max) / (2.0 * mu_max);
        if (ur < 0.0 || ur >= 1.0 || um < 0.0 || um >= 1.0) continue;
        const int ib = std::min(nr - 1, std::max(0, int(ur * nr)));
        const int jb = std::min(nth - 1, std::max(0, int(um * nth)));
        const int kb = std::min(nph - 1, std::max(0, int((ph / (2.0 * M_PI)) * nph)));
        const int cid = (kb * nth + jb) * nr + ib;
        part_cid[i] = cid;
        ++counts[cid];
        const double rad = (p.debris_radius > 0.0 ? p.debris_radius : 0.14) * (r / 10.0) * (1.0 + 0.35 * std::min(2.0, std::sqrt(u_th * 200.0)));
        pos_inv2[4 * i + 0] = float(x); pos_inv2[4 * i + 1] = float(y); pos_inv2[4 * i + 2] = float(z);
        pos_inv2[4 * i + 3] = float(1.0 / (2.0 * rad * rad));
        const double rs = std::sqrt(r), r32 = r * rs, r34 = rs * std::sqrt(rs);
        const double den = std::max(0.05, r32 - 3.0 * rs + 2.0 * a);
        const double sden = r34 * std::sqrt(den);
        const double E_orb = (r32 - 2.0 * rs + a) / sden;
        const double L_orb = (r * r - 2.0 * a * rs + a * a) / sden;
        ucov[4 * i + 0] = float(-E_orb); ucov[4 * i + 1] = 0.f; ucov[4 * i + 2] = 0.f; ucov[4 * i + 3] = float(L_orb);
      }
      std::vector<int> cell_start(n_cells, 0), cell_end(n_cells, 0), cursor(n_cells, 0);
      int total = 0;
      for (int c = 0; c < n_cells; ++c) { cell_start[c] = total; cursor[c] = total; total += counts[c]; cell_end[c] = total; }
      std::vector<int> cell_indices(total);
      for (size_t i = 0; i < N; ++i) { if (part_cid[i] >= 0) cell_indices[cursor[part_cid[i]]++] = int(i); }
      if (!kcuda::debris_upload_gridless_compact(pos_inv2, ucov, cell_indices, cell_start, cell_end, nr, nth, nph, r_min, r_max, mu_max, err)) return false;
      loaded_sph = p.sph_debris_path;
      key = {p.debris_radius};
      built = true; uploaded = true;
      char buf[256];
      std::snprintf(buf, sizeof buf, "sph-debris (C2 shock overlay): %zu/%d active particles loaded from %s", N, n_raw, p.sph_debris_path.c_str());
      info = buf;
      return true;
    }
    const std::vector<double> k = {double(p.debris_kind), double(p.debris_n), double(p.debris_seed), p.debris_rin, p.debris_rout, p.debris_incl, p.debris_speed, p.debris_rp, p.debris_ra0, p.debris_ra1,
                                   double(p.debris_retro), p.a, double(p.debris_nr), double(p.debris_nth), double(p.debris_nph), double(p.debris_gridless), double(p.debris_rt), p.debris_radius};
    const double T = std::max(0.0, p.debris_time);
    const bool use_gpu_rt = p.debris_gridless && p.debris_rt && kcuda::debris_rt_available();
    bool rebuilt = false;
    if (!built || k != key || (!use_gpu_rt && T < t - 1e-9)) {
      const double a = p.a;
      if (p.debris_kind == 0) {
        bhs::debris::RingSpec rs; rs.a = a; rs.r_in = p.debris_rin; rs.r_out = p.debris_rout; rs.incl_sigma_deg = p.debris_incl; rs.speed_sigma = p.debris_speed; rs.prograde = !p.debris_retro;
        cloud = bhs::debris::ring(rs, p.debris_n, uint32_t(p.debris_seed));
      } else if (p.debris_kind == 1) {
        bhs::debris::StreamSpec ss; ss.a = a; ss.r_peri = p.debris_rp; ss.r_apo_min = p.debris_ra0; ss.r_apo_max = p.debris_ra1; ss.prograde = !p.debris_retro;
        cloud = bhs::debris::stream(ss, p.debris_n, uint32_t(p.debris_seed));
      } else {
        bhs::debris::ClusterSpec cs; cs.a = a; cs.r_min = p.debris_rin; cs.r_max = p.debris_rout;
        cloud = bhs::debris::cluster(cs, p.debris_n, uint32_t(p.debris_seed));
      }
      if (use_gpu_rt) {
        std::vector<double> packed(cloud.size() * 12);
        for (size_t i = 0; i < cloud.size(); ++i) {
          const auto st = cloud[i].state();
          const auto& mc = cloud[i].consts();
          const auto z = bhs::pilot::zamo(mc.a, st.r, st.theta);
          const double gam = 1.0 / std::sqrt(std::max(1e-30, 1.0 - dot(st.beta, st.beta)));
          const double pr = gam * st.beta.x * std::sqrt(z.Sigma / z.Delta);
          const double pth = gam * st.beta.y * std::sqrt(z.Sigma);
          const double vr = z.Delta * pr;
          const double vmu = -std::sin(st.theta) * pth;
          const double mu = std::cos(st.theta);
          const double h0 = 0.02 / std::max(1.0, st.r);
          double* q = &packed[12 * i];
          q[0] = mc.a; q[1] = mc.E; q[2] = mc.L; q[3] = mc.Q;
          q[4] = st.r; q[5] = vr; q[6] = mu; q[7] = vmu;
          q[8] = st.phi; q[9] = st.t; q[10] = h0; q[11] = cloud[i].captured() ? 1.0 : 0.0;
        }
        if (!kcuda::debris_gpu_init_particles(packed, err)) return false;
      }
      key = k; t = 0.0; built = true; rebuilt = true;
    }
    const bool moved = use_gpu_rt ? (std::abs(T - t) > 1e-9) : (T > t + 1e-9);
    if (moved && !use_gpu_rt) { bhs::debris::advance_to_time(cloud, T); t = T; }
    if (!rebuilt && !moved && uploaded) return false;
    const auto t0 = std::chrono::steady_clock::now();
    bhs::debris::GridSpec gs;
    gs.r_min = std::max(1.0 + std::sqrt(std::max(0.0, 1.0 - p.a * p.a)) + 0.05, 1.5);
    gs.r_max = std::max({60.0, 1.2 * p.debris_rout, p.debris_kind == 1 ? 1.1 * p.debris_ra1 : 0.0});
    if (p.debris_kind == 2) gs.mu_max = 1.0;  // a cluster fills the sphere, poles included (until 2026-11-20 mu_max was 0.97 and left an empty cone of 14 degrees at each pole)
    char buf[256];
    if (use_gpu_rt) {
      if (!kcuda::debris_gpu_advance_and_build_rt(T, gs.r_min, gs.r_max, gs.mu_max, p.debris_radius, err)) return false;
      t = T;
      uploaded = true;
      std::snprintf(buf, sizeof buf, "debris (OptiX RT + GPU orbits): %s, %zu particles at t = %g M (%.1f ms)",
                    p.debris_kind == 0 ? "ring" : p.debris_kind == 1 ? "stream" : "cluster",
                    cloud.size(), t, 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    } else if (p.debris_gridless) {
      gs.nr = 64; gs.nth = 32; gs.nph = 128;
      auto gc = bhs::debris::build_gridless_compact(cloud, gs, p.debris_radius);
      if (!kcuda::debris_upload_gridless_compact(gc.pos_inv2, gc.ucov, gc.cell_indices, gc.cell_start, gc.cell_end, gs.nr, gs.nth, gs.nph, gs.r_min, gs.r_max, gs.mu_max, err)) return false;
      uploaded = true;
      std::snprintf(buf, sizeof buf, "debris (gridless compact CSR): %s, %zu/%zu active particles at t = %g M (%zu cell refs in %dx%dx%d buckets, %.0f ms)",
                    p.debris_kind == 0 ? "ring" : p.debris_kind == 1 ? "stream" : "cluster",
                    gc.active_particles, cloud.size(), t, gc.cell_indices.size(), gs.nr, gs.nth, gs.nph,
                    1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    } else {
      gs.nr = p.debris_nr; gs.nth = p.debris_nth; gs.nph = p.debris_nph;
      auto g = bhs::debris::deposit(cloud, gs);
      if (p.debris_kind == 2) { bhs::debris::fold_edges(g); bhs::debris::smooth_polar(g); }  // the edge nodes get half the weight: double them; polar rows: average over phi
      const size_t N = g.rho.size();
      A.assign(4 * N, 0.f); B.assign(4 * N, 0.f);
      double mass = 0;
      for (size_t i = 0; i < N; ++i) { A[4 * i] = g.rho[i]; A[4 * i + 1] = g.ut[i]; A[4 * i + 2] = g.ur[i]; A[4 * i + 3] = g.uth[i]; B[4 * i] = g.uph[i]; mass += g.rho[i]; }
      if (!kcuda::debris_upload(A, B, gs.nr, gs.nth, gs.nph, gs.r_min, gs.r_max, gs.mu_max, err)) return false;
      uploaded = true;
      std::snprintf(buf, sizeof buf, "debris: %s, %zu particles (%.0f binned) at t = %g M, grid %dx%dx%d in [%.2f, %.1f] M, binned and uploaded in %.0f ms", p.debris_kind == 0 ? "ring" : p.debris_kind == 1 ? "stream" : "cluster",
                    cloud.size(), mass, t, gs.nr, gs.nth, gs.nph, gs.r_min, gs.r_max, 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    info = buf;
    return true;
  }
};

static void clamp_float_tol(kcuda::Params& p) {
  if (p.prec == kcuda::Precision::Float && p.tol < 1e-6) {
    std::printf("warning: tol %g is unreachable in float; using 2e-5\n", p.tol);
    p.tol = 2e-5;
  }
}

static void apply_args(int argc, const char* const* argv, Cli& c) {
  for (int i = 1; i + 1 < argc; ++i)  // presets first, so that the explicit flags override them
    if (std::strcmp(argv[i], "--preset") == 0) {
      if (std::strcmp(argv[i + 1], "interstellar") == 0) { kcuda::apply_preset_interstellar(c.p); c.cinematic = true; apply_cinematic(c.p, true); }
      else if (std::strcmp(argv[i + 1], "cinematic2") == 0) { kcuda::apply_preset_cinematic2(c.p); c.cinematic = true; apply_cinematic(c.p, true); }
      else if (std::strcmp(argv[i + 1], "interstellar3d") == 0) { kcuda::apply_preset_interstellar3d(c.p); c.cinematic = true; apply_cinematic(c.p, true); }
      else { std::fprintf(stderr, "--preset: interstellar | cinematic2 | interstellar3d\n"); std::exit(1); }
    }
  auto& p = c.p;
  for (int i = 1; i < argc; ++i) {
    auto is = [&](const char* k) { return std::strcmp(argv[i], k) == 0 && i + 1 < argc; };
    auto flag = [&](const char* k) { return std::strcmp(argv[i], k) == 0; };
    if (is("--shot")) c.shot = argv[++i];
    else if (is("--batch")) c.batch_file = argv[++i];
    else if (is("--video")) c.video = argv[++i];
    else if (is("--clip")) c.clip = argv[++i];
    else if (is("--fps")) c.fps = std::atoi(argv[++i]);
    else if (is("--crf")) c.crf = std::atoi(argv[++i]);
    else if (is("--seconds")) c.seconds = std::atof(argv[++i]);
    else if (is("--mode")) c.mode = argv[++i];
    else if (is("--start")) c.start = argv[++i];
    else if (is("--timescale")) c.timescale = std::atof(argv[++i]);
    else if (is("--dump-frame")) c.dump_frame = argv[++i];
    else if (is("--wh-orbit")) { c.wh_orbit = true; c.wh_orbit_v[3] = 0.0; if (std::sscanf(argv[++i], "%lf,%lf,%lf,%lf", &c.wh_orbit_v[0], &c.wh_orbit_v[1], &c.wh_orbit_v[2], &c.wh_orbit_v[3]) < 3) { std::fprintf(stderr, "--wh-orbit l0,beta_l,beta_perp[,incl_deg]\n"); std::exit(1); } }
    else if (is("--fly")) { c.fly_on = true; c.fly_path = argv[++i]; }
    else if (is("--fly-t")) c.fly_t = std::max(0.0, std::atof(argv[++i]));
    else if (is("--fly-speed")) c.fly_speed = std::max(0.0, std::atof(argv[++i]));
    else if (is("--fly-noscale")) c.fly_scale = false;
    else if (is("--fly-face")) c.fly_face = true;  // the view stays locked on the hole (the UI's R key every step): right/up then circle it, fwd approaches
    else if (is("--wh-tau")) c.wh_tau = std::atof(argv[++i]);
    else if (is("--res")) {  // native | 1080 | 720 | 0.5 | 0.25 | <height in px>
      const std::string v = argv[++i];
      if (v == "native") c.res_mode = 0; else if (v == "1080") c.res_mode = 1; else if (v == "720") c.res_mode = 2; else if (v == "0.5") c.res_mode = 3; else if (v == "0.25") c.res_mode = 4;
      else { const int hpx = std::atoi(v.c_str()); if (hpx < 16) { std::fprintf(stderr, "--res native|1080|720|0.5|0.25|<height >= 16>\n"); std::exit(1); } c.res_mode = 5; c.res_custom_h = hpx; }
    }
    else if (is("--move-scale")) c.move_scale = std::min(1.0, std::max(0.1, std::atof(argv[++i])));
    else if (is("--denoise")) {
      const std::string d = argv[++i];
      if (d == "optix") p.denoise = true;
      else if (d != "none") { std::fprintf(stderr, "--denoise none|optix\n"); std::exit(1); }
    }
    else if (flag("--denoise-albedo")) p.denoise_albedo = true;
    else if (is("--sample-offset")) p.sample_offset = std::max(0, std::atoi(argv[++i]));
    else if (is("--hdr")) c.hdr_out = argv[++i];
    else if (flag("--selftest-denoise")) c.selftest_denoise = true;
    else if (is("--selftest-blend")) c.selftest_blend = argv[++i];
    else if (is("--bench-playback")) c.bench_playback = argv[++i];
    else if (is("--play-first")) c.play_first = std::max(0, std::atoi(argv[++i]));
    else if (is("--play-frames")) c.play_frames = std::max(1, std::atoi(argv[++i]));
    else if (is("--play-rate")) c.play_rate = std::max(0.1, std::atof(argv[++i]));
    else if (is("--play-fps")) c.play_fps = std::max(1.0, std::atof(argv[++i]));
    else if (flag("--play-nopf")) c.play_nopf = true;
    else if (flag("--denoise-kernels")) c.denoise_kernels = true;
    else if (flag("--nohud")) c.hud = false;
    else if (flag("--hud")) c.hud_offline = true;
    else if (is("--w")) p.w = std::atoi(argv[++i]);
    else if (is("--h")) p.h = std::atoi(argv[++i]);
    else if (is("--a")) p.a = std::min(0.9999, std::max(0.0, std::atof(argv[++i])));  // limit 0.9999 (Thorne's is 0.998): as a -> 1 the ISCO sticks to the horizon, degenerate disk (NaN in extreme corners; v2.7 audit)
    else if (is("--theta")) p.theta_deg = std::atof(argv[++i]);
    else if (is("--phi")) p.phi_deg = std::atof(argv[++i]);
    else if (is("--dist")) p.dist = std::atof(argv[++i]);
    else if (is("--fov")) p.fov_deg = std::atof(argv[++i]);
    else if (is("--rin")) p.rin = std::atof(argv[++i]);
    else if (is("--rout")) p.rout = std::atof(argv[++i]);
    else if (is("--tpeak")) p.tpeak = std::atof(argv[++i]);
    else if (is("--exposure")) p.exposure = std::atof(argv[++i]);
    else if (is("--sky-exposure")) p.sky_exposure = std::atof(argv[++i]);
    else if (is("--tol")) p.tol = std::atof(argv[++i]);
    else if (is("--max-steps")) { p.max_steps = std::max(100, std::atoi(argv[++i])); c.max_steps_given = true; }
    else if (is("--phi-atol")) p.phi_atol = std::atof(argv[++i]);
    else if (is("--lmin")) p.l_min = std::atof(argv[++i]);
    else if (is("--rfar")) p.r_far = std::atof(argv[++i]);
    else if (is("--rtail")) p.r_tail = std::atof(argv[++i]);
    else if (is("--integrator")) { const char* m = argv[++i]; if (std::strcmp(m, "dp45") && std::strcmp(m, "dop853")) { std::fprintf(stderr, "--integrator dp45|dop853\n"); std::exit(1); } p.integ = std::strcmp(m, "dop853") == 0; }
    else if (is("--sky")) c.sky = argv[++i];
    else if (is("--runs")) c.runs = std::max(1, std::atoi(argv[++i]));
    else if (is("--dump-rays")) c.dump_rays = argv[++i];
    else if (flag("--dump-oracle")) c.dump_oracle = true;
    else if (is("--dump-grid")) c.dump_grid = std::max(2, std::atoi(argv[++i]));
    else if (is("--autoexit")) c.autoexit = std::atoi(argv[++i]);
    else if (is("--block")) p.block = std::atoi(argv[++i]);
    else if (is("--profile")) { p.nt = std::strcmp(argv[++i], "newtonian") != 0; c.profile_given = true; }
    else if (is("--observer")) c.observer = argv[++i];
    else if (is("--beta")) { if (!parse_beta(argv[++i], p.beta)) { std::fprintf(stderr, "--beta br,bth,bph\n"); std::exit(1); } c.observer = "custom"; }
    else if (is("--samples")) { p.samples = std::max(1, std::atoi(argv[++i])); c.samples_set = true; }
    else if (is("--seed")) p.seed = uint32_t(std::strtoul(argv[++i], nullptr, 10));
    else if (is("--accum")) p.accum_ldr = std::strcmp(argv[++i], "ldr") == 0;
    else if (is("--clamp")) p.clamp_lum = std::atof(argv[++i]);
    else if (is("--tonemap")) p.tonemap = std::strcmp(argv[++i], "aces") == 0 ? kcuda::Tonemap::Aces : kcuda::Tonemap::Reinhard;
    else if (is("--bloom")) p.bloom = std::atof(argv[++i]);
    else if (is("--beaming")) p.beaming = std::atof(argv[++i]);
    else if (is("--riaf")) { if (std::sscanf(argv[++i], "%lf,%lf,%lf,%lf", &p.riaf_pn, &p.riaf_pt, &p.riaf_hr, &p.riaf_xi) != 4) { std::fprintf(stderr, "--riaf pn,pt,hr,xi\n"); std::exit(1); } }  // v4.0: n_e ~ r^-pn, Theta_e ~ r^-pt, H/r = hr, Omega = xi Omega_K
    else if (is("--riaf-rout")) p.riaf_rout = std::max(10.0, std::atof(argv[++i]));
    else if (is("--disk-model")) { const char* m = argv[++i]; p.model = std::strcmp(m, "torus") == 0 ? 1 : std::strcmp(m, "grmhd") == 0 ? 2 : std::strcmp(m, "riaf") == 0 ? 3 : std::strcmp(m, "spherical") == 0 ? 4 : std::strcmp(m, "cones") == 0 ? 5 : std::strcmp(m, "debris") == 0 ? 6 : 0; if (std::strcmp(m, "lamppost") == 0 && !(p.lp_h > 0.0)) p.lp_h = 6.0; }
    else if (is("--lamppost-h")) p.lp_h = std::atof(argv[++i]);
    else if (flag("--lamppost-plunge")) p.lp_plunge = true;
    else if (is("--lamppost-gamma")) { p.lp_gamma = std::atof(argv[++i]); if (!(p.lp_gamma > 0.5 && p.lp_gamma < 5.0)) { std::fprintf(stderr, "--lamppost-gamma G: photon index, 0.5 < G < 5 (typical 1.6-2.2; 2 = bolometric)\n"); std::exit(1); } }
    else if (is("--lamppost-refl")) { p.lp_refl = std::atof(argv[++i]); if (!(p.lp_refl >= 0.0)) { std::fprintf(stderr, "--lamppost-refl R: reflection fraction N_disk/N_infinity >= 0 (0 = the geometric value)\n"); std::exit(1); } }
    else if (is("--lamppost-samples")) p.lp_samples = std::max(200, std::atoi(argv[++i]));
    else if (is("--lamppost-range")) { if (std::sscanf(argv[++i], "%lf,%lf", &p.lp_lo, &p.lp_hi) != 2 || !(p.lp_hi > p.lp_lo)) { std::fprintf(stderr, "--lamppost-range lo,hi (log10 of I relative to the brightest radius, hi > lo)\n"); std::exit(1); } }
    else if (is("--cone-theta")) p.cone_theta_deg = std::atof(argv[++i]);
    else if (is("--cone-width")) p.cone_w = std::atof(argv[++i]);
    else if (is("--cone-alpha")) p.cone_alpha = std::atof(argv[++i]);
    else if (is("--cone-rout")) p.cone_rout = std::atof(argv[++i]);
    else if (is("--debris")) { const std::string k = argv[++i]; if (k == "ring") p.debris_kind = 0; else if (k == "stream") p.debris_kind = 1; else if (k == "cluster") p.debris_kind = 2; else { std::fprintf(stderr, "--debris ring|stream|cluster\n"); std::exit(1); } }
    else if (is("--debris-n")) p.debris_n = std::max(1, std::atoi(argv[++i]));
    else if (is("--debris-time")) p.debris_time = std::max(0.0, std::atof(argv[++i]));  // coordinate time t (M) at which the cloud is shown, from its initial state at t = 0
    else if (is("--debris-r")) { if (std::sscanf(argv[++i], "%lf,%lf", &p.debris_rin, &p.debris_rout) != 2 || !(p.debris_rin > 1.5 && p.debris_rout >= p.debris_rin)) { std::fprintf(stderr, "--debris-r r_in,r_out (1.5 < r_in <= r_out)\n"); std::exit(1); } }
    else if (is("--debris-incl")) p.debris_incl = std::max(0.0, std::atof(argv[++i]));  // ring: latitude scatter (deg)
    else if (is("--debris-speed")) p.debris_speed = std::max(0.0, std::atof(argv[++i]));  // ring: relative speed scatter
    else if (is("--debris-stream")) { if (std::sscanf(argv[++i], "%lf,%lf,%lf", &p.debris_rp, &p.debris_ra0, &p.debris_ra1) != 3 || !(p.debris_rp > 2.0 && p.debris_ra0 > p.debris_rp && p.debris_ra1 >= p.debris_ra0)) { std::fprintf(stderr, "--debris-stream rperi,rapo_min,rapo_max\n"); std::exit(1); } }
    else if (is("--debris-grid")) { if (std::sscanf(argv[++i], "%d,%d,%d", &p.debris_nr, &p.debris_nth, &p.debris_nph) != 3 || p.debris_nr < 8 || p.debris_nth < 8 || p.debris_nph < 8 || p.debris_nr * p.debris_nth * p.debris_nph > 40000000) { std::fprintf(stderr, "--debris-grid nr,nth,nph (each >= 8, at most 4e7 cells)\n"); std::exit(1); } }
    else if (is("--debris-retro")) p.debris_retro = true;
    else if (is("--debris-seed")) p.debris_seed = std::atoi(argv[++i]);
    else if (is("--debris-gain")) p.debris_gain = std::atof(argv[++i]);
    else if (flag("--debris-gridless")) p.debris_gridless = true;
    else if (flag("--debris-overlay")) p.debris_overlay = true;
    else if (is("--sph-debris")) { p.sph_debris_path = argv[++i]; p.debris_overlay = true; p.debris_gridless = true; p.debris_rt = false; }
    else if (flag("--debris-rt")) p.debris_rt = true;
    else if (flag("--no-debris-rt")) p.debris_rt = false;
    else if (is("--debris-radius")) p.debris_radius = std::max(0.0, std::atof(argv[++i]));
    else if (is("--cone-range")) { if (std::sscanf(argv[++i], "%lf,%lf", &p.cone_lo, &p.cone_hi) != 2 || p.cone_hi <= p.cone_lo) { std::fprintf(stderr, "--cone-range lo,hi (log10 I, lo < hi)\n"); std::exit(1); } }
    else if (is("--sph-flow")) { const char* m = argv[++i]; if (std::strcmp(m, "infall") && std::strcmp(m, "static")) { std::fprintf(stderr, "--sph-flow infall|static\n"); std::exit(1); } p.sph_flow = std::strcmp(m, "static") == 0; }
    else if (is("--sph-profile")) { const char* m = argv[++i]; if (std::strcmp(m, "narayan") && std::strcmp(m, "power")) { std::fprintf(stderr, "--sph-profile narayan|power\n"); std::exit(1); } p.sph_narayan = std::strcmp(m, "narayan") == 0; }
    else if (is("--sph-alpha")) p.sph_alpha = std::atof(argv[++i]);
    else if (is("--sph-rin")) p.sph_rin = std::atof(argv[++i]);
    else if (is("--sph-rout")) p.sph_rout = std::atof(argv[++i]);
    else if (is("--sph-range")) { if (std::sscanf(argv[++i], "%lf,%lf", &p.sph_lo, &p.sph_hi) != 2 || p.sph_hi <= p.sph_lo) { std::fprintf(stderr, "--sph-range lo,hi (log10 I, lo < hi)\n"); std::exit(1); } }
    else if (is("--grmhd")) c.grmhd_file = argv[++i];
    else if (is("--grmhd-next")) c.grmhd_next = argv[++i];  // v4.0: next snapshot (t + dt) for the time interpolation
    else if (is("--grmhd-tau")) c.grmhd_tau = std::min(1.0, std::max(0.0, std::atof(argv[++i])));
    else if (is("--grmhd-pattern")) c.grmhd_pat = std::max(0.0, std::atof(argv[++i]));  // pattern speed / Keplerian for the time interpolation (0.2 measured)
    else if (is("--grmhd-dt")) c.grmhd_dt = std::max(1e-3, std::atof(argv[++i]));
    else if (is("--route-exr")) c.route_exr = argv[++i];
    else if (is("--emission")) { const std::string m = argv[++i]; if (m == "dexter") p.emission = 0; else if (m == "leung") p.emission = 1; else { std::fprintf(stderr, "--emission dexter|leung\n"); std::exit(1); } }
    else if (is("--theta-e-min")) p.theta_e_min = std::atof(argv[++i]);
    else if (is("--source")) {  // v2.2b3: mass, distance, 230 GHz flux and ring observed by the EHT (sources in notes/references.md)
      const std::string m = argv[++i];
      if (m == "m87") { p.mbh = 6.5e9; c.d_pc = 16.8e6; c.flux_target = 0.5; c.ring_ref = 42.0; p.nu_ghz = 230.0; }       // Paper VI (M, D), Paper V (0.5 Jy), Paper I (42 uas)
      else if (m == "sgra") { p.mbh = 4.14e6; c.d_pc = 8127.0; c.flux_target = 2.4; c.ring_ref = 51.8; p.nu_ghz = 230.0; }  // Paper V (M, D, 2.4 Jy), Paper I (51.8 uas)
      else { std::fprintf(stderr, "--source m87|sgra\n"); std::exit(1); }
    }
    else if (is("--ring-win")) c.ring_win = std::atof(argv[++i]);
    else if (flag("--radio-cal")) c.radio_cal = true;
    else if (flag("--fit-ne0")) c.fit_ne0 = true;
    else if (is("--d-pc")) c.d_pc = std::atof(argv[++i]);
    else if (is("--flux-target")) c.flux_target = std::atof(argv[++i]);
    else if (is("--radio-out")) c.radio_out = argv[++i];
    else if (is("--munit")) p.munit = std::max(1.0, std::atof(argv[++i]));
    else if (is("--electrons")) { const char* m = argv[++i]; p.electrons = std::strcmp(m, "rhigh") == 0 ? 1 : std::strcmp(m, "prop") == 0 ? 2 : std::strcmp(m, "rhigh-single") == 0 ? 3 : 0; }
    else if (is("--rhigh")) p.rhigh = std::max(1.0, std::atof(argv[++i]));
    else if (is("--th-e-ratio")) p.th_e_ratio = std::max(0.0, std::atof(argv[++i]));
    else if (is("--torus")) { if (std::sscanf(argv[++i], "%lf,%lf,%lf", &p.torus_rin, &p.torus_rmax, &p.torus_gamma) < 2) { std::fprintf(stderr, "--torus rin,rmax[,gamma]\n"); std::exit(1); } }
    else if (is("--ne0")) p.ne0 = std::max(0.0, std::atof(argv[++i]));
    else if (is("--plasma-beta")) p.plasma_beta = std::max(1e-3, std::atof(argv[++i]));
    else if (is("--ti-te")) p.ti_te = std::max(0.1, std::atof(argv[++i]));
    else if (is("--grmhd-step")) p.grmhd_step = std::max(0.005, std::atof(argv[++i]));
    else if (is("--grmhd-rcap")) p.grmhd_rcap = std::max(2.0, std::atof(argv[++i]));
    else if (is("--grmhd-sigma-cut")) p.grmhd_sigma_cut = std::max(0.0, std::atof(argv[++i]));
    else if (flag("--grmhd-optical")) p.grmhd_optical = true;
    else if (is("--grmhd-half")) kcuda::grmhd_set_half(true);
    else if (is("--torus-step")) p.torus_step = std::max(0.05, std::atof(argv[++i]));
    else if (is("--theta-e-max")) p.theta_e_max = std::max(0.0, std::atof(argv[++i]));
    else if (is("--nu-ghz")) p.nu_ghz = std::max(1e-3, std::atof(argv[++i]));
    else if (is("--mbh")) p.mbh = std::max(1.0, std::atof(argv[++i]));
    else if (is("--tb-range")) { if (std::sscanf(argv[++i], "%lf,%lf", &p.tb_lo, &p.tb_hi) != 2) { std::fprintf(stderr, "--tb-range lo,hi (log10 K)\n"); std::exit(1); } }
    else if (is("--route")) c.route_file = argv[++i];
    else if (is("--route-out")) c.route_out = argv[++i];
    else if (is("--route-frame")) c.route_frame = std::atoi(argv[++i]);
    else if (is("--route-shot")) c.route_shot = argv[++i];
    else if (is("--shutter")) c.shutter = std::min(1.0, std::max(0.0, std::atof(argv[++i])));
    else if (is("--chunk")) c.chunk = std::max(1, std::atoi(argv[++i]));
    else if (is("--first")) c.first = std::max(0, std::atoi(argv[++i]));
    else if (is("--last")) c.last = std::atoi(argv[++i]);
    else if (is("--workdir")) c.workdir = argv[++i];
    else if (flag("--debug-null")) p.debug_null = true;
    else if (flag("--polarized")) p.polarized = true;
    else if (is("--pol-view")) {
      const char* m = argv[++i];
      if (std::strcmp(m, "I") == 0 || std::strcmp(m, "0") == 0) p.pol_view = 0;
      else if (std::strcmp(m, "P") == 0 || std::strcmp(m, "1") == 0) { p.pol_view = 1; p.polarized = true; }
      else if (std::strcmp(m, "V") == 0 || std::strcmp(m, "2") == 0) { p.pol_view = 2; p.polarized = true; }
      else if (std::strcmp(m, "m") == 0 || std::strcmp(m, "3") == 0) { p.pol_view = 3; p.polarized = true; }
      else { std::fprintf(stderr, "--pol-view I | P | V | m\n"); std::exit(1); }
    }
    else if (is("--stokes-out")) { p.polarized = true; c.stokes_out = argv[++i]; }
    else if (is("--codec")) { c.codec = argv[++i]; c.codec_set = true; }
    else if (is("--crf16")) c.crf16 = std::atoi(argv[++i]);
    else if (flag("--resume")) c.resume = true;
    else if (is("--turb")) p.turb = std::max(0.0, std::atof(argv[++i]));
    else if (is("--disk-tex")) { double v[4] = {0, 60, 6, 5}; const int nn = std::sscanf(argv[++i], "%lf,%lf,%lf,%lf", &v[0], &v[1], &v[2], &v[3]); if (nn < 1) { std::fprintf(stderr, "--disk-tex amp[,fr[,fphi[,oct]]]\n"); std::exit(1); } p.tex_amp = v[0]; p.tex_fr = v[1]; p.tex_fphi = v[2]; p.tex_oct = std::max(1, int(v[3])); }
    else if (is("--turb-scale")) p.turb_scale = std::max(0.2, std::atof(argv[++i]));
    else if (is("--spot")) { if (std::sscanf(argv[++i], "%lf,%lf,%lf,%lf", &p.spot_r, &p.spot_phi_deg, &p.spot_size, &p.spot_amp) != 4) { std::fprintf(stderr, "--spot r,phi_deg,size,amp\n"); std::exit(1); } }
    else if (is("--spot-flare")) { if (std::sscanf(argv[++i], "%lf,%lf,%lf", &p.flare_t, &p.flare_w, &p.flare_boost) != 3) { std::fprintf(stderr, "--spot-flare t,w,boost\n"); std::exit(1); } }
    else if (is("--time")) p.disk_time = std::atof(argv[++i]);
    else if (flag("--slowlight")) p.slowlight = true;
    else if (is("--disk-rate")) c.disk_rate = std::atof(argv[++i]);
    else if (is("--hr")) p.hr = std::max(0.0, std::atof(argv[++i]));
    else if (is("--flare")) p.flare = std::atof(argv[++i]);
    else if (is("--tau")) p.tau = std::max(1e-6, std::atof(argv[++i]));
    else if (is("--vol-sub")) p.vol_sub = std::max(1, std::atoi(argv[++i]));
    else if (is("--edge-soft")) p.edge_soft = std::max(0.0, std::min(0.9, std::atof(argv[++i])));
    else if (is("--edge-noise")) p.edge_noise = std::max(0.0, std::min(0.5, std::atof(argv[++i])));
    else if (is("--fcol")) p.fcol = std::max(0.5, std::atof(argv[++i]));
    else if (is("--limb")) { const char* m = argv[++i]; p.limb = std::strcmp(m, "eddington") == 0 || std::strcmp(m, "chandrasekhar") == 0; }
    else if (is("--expose")) p.expose_physical = std::strcmp(argv[++i], "physical") == 0;
    else if (is("--glare")) p.glare = std::atof(argv[++i]);
    else if (is("--glare-thr")) p.glare_thr = std::atof(argv[++i]);
    else if (is("--wormhole")) {  // ellis,rho  |  rho,a,M  (Interstellar: rho = 1, 2a = 0.01 rho, W = 0.05 rho  =>  a = 0.005, M = W/1.42953 = 0.03498)
      p.wormhole = true; const std::string s = argv[++i];
      if (s.rfind("ellis", 0) == 0) { p.wh_ellis = true; if (s.size() > 6) p.wh_rho = std::atof(s.c_str() + 6); }
      else if (s == "interstellar") { p.wh_ellis = false; p.wh_rho = 1.0; p.wh_a = 0.005; p.wh_M = 0.05 / 1.42953; }
      else { double v[3] = {1, 0.005, 0.03498}; std::sscanf(s.c_str(), "%lf,%lf,%lf", &v[0], &v[1], &v[2]); p.wh_ellis = false; p.wh_rho = v[0]; p.wh_a = v[1]; p.wh_M = v[2]; }
    }
    else if (is("--wh-l")) { p.wh_lc = std::atof(argv[++i]); }
    else if (is("--wh-lmax")) { p.wh_lmax = std::atof(argv[++i]); }
    else if (is("--sky2")) c.sky2 = argv[++i];
    else if (is("--no-sky2")) c.p.sky2_off = true;
    else if (is("--disk-arms")) { double v[4] = {2, 20, 0.5, 14}; const int nn = std::sscanf(argv[++i], "%lf,%lf,%lf,%lf", &v[0], &v[1], &v[2], &v[3]); if (nn < 3) { std::fprintf(stderr, "--disk-arms m,pitch_graus,amp[,r_padrao]\n"); std::exit(1); } p.arm_m = std::max(1, int(v[0])); p.arm_pitch_deg = v[1]; p.arm_amp = std::min(0.98, std::max(0.0, v[2])); p.arm_rpat = v[3]; }
    else if (is("--disk-rings")) { double v[3] = {0.8, 8, 0}; const int nn = std::sscanf(argv[++i], "%lf,%lf,%lf", &v[0], &v[1], &v[2]); if (nn < 1) { std::fprintf(stderr, "--disk-rings amp[,freq[,gap]]\n"); std::exit(1); } p.ring_amp = v[0]; p.ring_freq = v[1]; p.ring_gap = v[2]; }
    else if (is("--hr-var")) { double v[2] = {0.7, 3}; const int nn = std::sscanf(argv[++i], "%lf,%lf", &v[0], &v[1]); if (nn < 1) { std::fprintf(stderr, "--hr-var amp[,scale]\n"); std::exit(1); } p.hv_amp = v[0]; p.hv_scale = v[1]; }
    else if (is("--disk-filaments")) p.disk_filaments = std::max(0.0, std::atof(argv[++i]));
    else if (is("--lambda")) p.lambda = std::max(0.0, std::atof(argv[++i]));
    else if (is("--charge")) p.charge = std::max(0.0, std::atof(argv[++i]));
    else if (is("--hdr10")) { p.hdr = true; const double v = std::atof(argv[++i]); if (v > 0) p.hdr_peak = v; }
    else if (is("--hdr-nits")) p.hdr_nits = std::atof(argv[++i]);
    else if (is("--glare-cap")) p.glare_cap = std::atof(argv[++i]);
    else if (is("--grain")) p.grain = std::atof(argv[++i]);
    else if (is("--vignette")) p.vignette = std::atof(argv[++i]);
    else if (is("--chroma")) p.chroma = std::atof(argv[++i]);
    else if (flag("--cinematic")) { c.cinematic = true; apply_cinematic(p, true); }
    else if (is("--prec")) {
      const std::string s = argv[++i];
      c.prec_set = true;
      p.prec = s == "float" ? kcuda::Precision::Float : s == "mixed" ? kcuda::Precision::Mixed : s == "df64" ? kcuda::Precision::Df64 : s == "df64-mixed" ? kcuda::Precision::Df64Mixed : kcuda::Precision::Double;
    }
    else if (flag("--nosky")) c.nosky = true;
    else if (flag("--rawsky")) p.sky_raw = true;
    else if (flag("--nodisk")) p.nodisk = true;
    else if (flag("--no-theta-lut")) p.theta_lut = false;
    else if (flag("--wavefront")) p.wavefront = true;
    else if (flag("--adaptive")) p.adaptive = true;
    else if (is("--adaptive-tol")) p.adaptive_tol = std::max(1e-5, std::atof(argv[++i]));
    else if (flag("--nodoppler")) p.nodoppler = true;
    else if (flag("--noshift")) p.noshift = true;   // no Doppler and no gravitational redshift (g = 1), as in the film (artistic)
    else if (flag("--smooth-disk")) p.smooth_disk = true;
    else if (is("--disk-temp")) { const char* m = argv[++i]; if (std::strcmp(m, "uniform") == 0) { p.uniform_disk = true; if (i + 1 < argc && argv[i + 1][0] != '-') p.tpeak = std::atof(argv[++i]); } else p.uniform_disk = false; }  // --disk-temp uniform [T K] | profile
    else if (is("--preset")) { ++i; }  // applied before the other flags (see the top of parse)
    else if (is("--audit-float")) { c.audit_n = std::max(1, std::atoi(argv[++i])); }
    else if (is("--ui-scenarios")) { c.ui_sheet = argv[++i]; }
    else if (is("--audit-seed")) { c.audit_seed = uint32_t(std::strtoul(argv[++i], nullptr, 10)); }
    else if (flag("--selftest")) c.selftest = true;
    else if (flag("--vsync")) c.vsync = true;
    else if (flag("--help") || flag("-h")) c.help = true;
  }
  if (c.wh_orbit) {  // curved wormhole entry: a timelike geodesic of the wormhole metric (E, L conserved), the camera looking along its velocity (aberration from beta)
    if (!p.wormhole) { std::fprintf(stderr, "--wh-orbit needs --wormhole\n"); std::exit(1); }
    bhs::wh::Params wp; wp.rho = p.wh_rho; wp.a = p.wh_a; wp.M = p.wh_M; wp.ellis = p.wh_ellis;
    auto st = bhs::whorbit::from_local(wp, c.wh_orbit_v[0], c.wh_orbit_v[1], c.wh_orbit_v[2]);
    bhs::whorbit::advance(wp, st, c.wh_tau);
    const auto pl = bhs::whorbit::plane_from(p.theta_deg * M_PI / 180.0, p.phi_deg * M_PI / 180.0, c.wh_orbit_v[3] * M_PI / 180.0);
    const auto po = bhs::whorbit::pose(wp, pl, st);
    p.wh_lc = po.l; p.theta_deg = po.theta * 180.0 / M_PI; p.phi_deg = po.phi * 180.0 / M_PI;
    for (int k = 0; k < 3; ++k) p.beta[k] = po.beta[k];
    c.observer = "custom";
    const double bn = std::sqrt(po.beta[0] * po.beta[0] + po.beta[1] * po.beta[1] + po.beta[2] * po.beta[2]);
    if (bn > 1e-9) {  // forward = the direction of motion; right = e_phi projected; up = right x fwd (the handedness of the default basis)
      set_camera_basis(p, bhs::whorbit::camera_basis(po, c.wh_orbit_v[2]));
    }
    std::printf("wormhole orbit: tau = %.3f, l = %.4f, theta = %.2f, phi = %.2f deg, beta = (%.4f, %.4f, %.4f), gamma = %.4f, E = %.4f, L = %.4f\n", c.wh_tau, po.l, p.theta_deg, p.phi_deg, po.beta[0], po.beta[1], po.beta[2], po.gamma, st.E, st.L);
  }
  if (c.fly_on) {  // scripted free fly: the UI's rule (inertial basis, no gravity) driven by "dur:fwd,right,up,yaw,pitch,roll" segments (controls -1..1, angles in rad/s), simulated at 120 Hz up to --fly-t
    struct FlySeg { double dur, ctl[6]; };
    std::vector<FlySeg> segs;
    { std::string str = c.fly_path; size_t pos = 0;
      while (pos <= str.size()) {
        const size_t e = str.find(';', pos); const std::string one = str.substr(pos, e == std::string::npos ? std::string::npos : e - pos);
        FlySeg g{0, {0, 0, 0, 0, 0, 0}};
        if (std::sscanf(one.c_str(), "%lf:%lf,%lf,%lf,%lf,%lf,%lf", &g.dur, &g.ctl[0], &g.ctl[1], &g.ctl[2], &g.ctl[3], &g.ctl[4], &g.ctl[5]) < 1) { std::fprintf(stderr, "--fly: bad segment '%s' (dur:fwd,right,up,yaw,pitch,roll)\n", one.c_str()); std::exit(1); }
        segs.push_back(g);
        if (e == std::string::npos) break;
        pos = e + 1;
      } }
    bhs::wh::Params wp; wp.rho = p.wh_rho; wp.a = p.wh_a; wp.M = p.wh_M; wp.ellis = p.wh_ellis;
    bhs::freefly::FreeFly ff(p.wormhole, p.wormhole ? p.wh_lc : p.dist, p.theta_deg * M_PI / 180.0, p.phi_deg * M_PI / 180.0);
    ff.whp = wp; ff.speed = c.fly_speed; ff.scale_with_distance = c.fly_scale;
    const double h = 1.0 / 120.0; double t = 0.0, tend = 0.0; size_t si = 0;
    for (auto& g : segs) tend += g.dur;
    while (t < c.fly_t - 1e-12) {
      const double dt = std::min(h, c.fly_t - t);
      double acc = 0.0; si = 0; while (si + 1 < segs.size() && t >= acc + segs[si].dur) { acc += segs[si].dur; ++si; }
      const bool live = t < tend; const auto& g = segs[si];
      bhs::freefly::Controls ct; if (live) { ct.fwd = g.ctl[0]; ct.right = g.ctl[1]; ct.up = g.ctl[2]; }
      if (live) ff.look(g.ctl[3] * dt, g.ctl[4] * dt, g.ctl[5] * dt);
      ff.step(dt, ct);
      if (c.fly_face) ff.face_hole();
      if (!p.wormhole) { const double qv = ff.q(), ok = kcuda::clamp_camera(p, qv, "static"); if (ok != qv) ff.set_q(ok); }
      t += dt;
    }
    const double qv = ff.q(); const auto lb = ff.local_basis();
    p.dist = p.wormhole ? std::max(0.1, std::fabs(qv)) : qv;
    if (p.wormhole) p.wh_lc = qv;
    p.theta_deg = std::min(179.5, std::max(0.5, ff.theta() * 180.0 / M_PI)); p.phi_deg = ff.phi() * 180.0 / M_PI;
    p.beta[0] = p.beta[1] = p.beta[2] = 0.0; c.observer = "custom";
    const Vec3* vv[3] = {&lb.fwd, &lb.right, &lb.up}; double* dst[3] = {p.fwd, p.right, p.up};
    for (int k = 0; k < 3; ++k) { dst[k][0] = vv[k]->x; dst[k][1] = vv[k]->y; dst[k][2] = vv[k]->z; }
    std::printf("free fly: t = %.3f, q = %.4f, theta = %.2f, phi = %.2f deg\n", c.fly_t, qv, p.theta_deg, p.phi_deg);
  }
  if (p.wormhole) { p.nodisk = true; p.nt = false; if (p.charge > 0.0 || p.lambda > 0.0 || p.model != 0 || p.hr > 0.0) { std::fprintf(stderr, "--wormhole: sky only (no disk, charge, lambda, volume)\n"); std::exit(1); } p.dist = p.wh_lc; }
  if (p.lambda > 0.0 && (p.a != 0.0 || p.charge > 0.0 || p.lambda >= 1.0 / 9.0 || p.dist >= 0.99 * 1e9)) { std::fprintf(stderr, "--lambda: so Schwarzschild-de Sitter (a = 0, Q = 0, 0 < Lambda < 1/9)\n"); std::exit(1); }
  if (p.lp_h > 0.0) {  // E4 lamppost: Kerr thin disk; the source must be outside the horizon
    const double rh = 1.0 + std::sqrt(std::max(0.0, 1.0 - p.a * p.a));
    if (p.charge > 0.0 || p.lambda > 0.0 || p.wormhole || p.model != 0 || p.hr > 0.0 || !(p.lp_h > rh)) {
      std::fprintf(stderr, "--disk-model lamppost: Kerr thin disk only (no charge, lambda, wormhole, --hr), and --lamppost-h must exceed the horizon radius (%.4f for a = %g)\n", rh, p.a); std::exit(1);
    }
  }
  if (p.model == 5 && !(p.cone_theta_deg > 0.5 && p.cone_theta_deg < 89.5 && p.cone_w > 1e-4 && p.cone_w < 0.5 && p.cone_alpha > 0.0 && p.cone_alpha <= 10.0 && p.cone_rout > 3.0)) {
    std::fprintf(stderr, "--disk-model cones: 0.5 < --cone-theta < 89.5 (deg), 1e-4 < --cone-width < 0.5 (rad), 0 < --cone-alpha <= 10, --cone-rout > 3\n"); std::exit(1);
  }
  if (p.model == 6 && (p.charge > 0.0 || p.lambda > 0.0 || p.wormhole || p.hr > 0.0)) { std::fprintf(stderr, "--disk-model debris: Kerr only (no charge, lambda, wormhole, --hr)\n"); std::exit(1); }
  if (p.model == 4) {  // E1 spherical inflow: parameter ranges where the model is defined
    if (p.sph_narayan && p.a != 0.0) { std::fprintf(stderr, "--sph-profile narayan is the Schwarzschild profile of the paper (needs --a 0)\n"); std::exit(1); }
    if (p.sph_narayan && p.sph_rin != 0.0 && p.sph_rin < 2.0) { std::fprintf(stderr, "--sph-profile narayan needs r_in >= 2 (the profile diverges at r = 2)\n"); std::exit(1); }
    if (!(p.sph_alpha > 0.0 && p.sph_alpha <= 10.0) || p.sph_rout <= std::max(2.0, p.sph_rin) || p.sph_rin < 0.0) { std::fprintf(stderr, "--sph-alpha in (0, 10], 0 <= --sph-rin < --sph-rout\n"); std::exit(1); }
  }
  {  // v4.0: only physically defined (metric, disk) combinations (combos.hpp); the default profile (NT) silently becomes Newtonian where NT is undefined, an explicit --profile nt is an error
    using namespace kcuda;
    const MetricKind mk = metric_kind(p);
    DiskKind dk = (p.wormhole && c.profile_given) ? DiskKind::Newtonian : p.nodisk || p.wormhole ? DiskKind::None : p.lp_h > 0.0 ? DiskKind::Lamppost : p.model == 6 ? DiskKind::Debris : p.model == 5 ? DiskKind::JetCones : p.model == 4 ? DiskKind::Spherical : p.model == 3 ? DiskKind::Riaf : p.model == 2 ? DiskKind::Grmhd : p.model == 1 ? DiskKind::Torus : p.hr > 0.0 ? DiskKind::Thick : p.nt ? DiskKind::NovikovThorne : DiskKind::Newtonian;
    if (dk == DiskKind::NovikovThorne && !c.profile_given && (mk == MetricKind::NakedKN || mk == MetricKind::SdS)) dk = DiskKind::Newtonian;
    const char* why = "";
    if (!disk_supported(mk, dk, &why)) { std::fprintf(stderr, "unsupported combination of metric and disk: %s\n", why); std::exit(1); }
  }
  if (!p.wormhole && c.route_file.empty()) {  // static camera: must be outside the horizon (and inside r_c in SdS); otherwise the tracer starts on NaN data (found by the 2026-11-16 sweep: hang)
    double lo, hi; kcuda::camera_range(p, lo, hi, c.observer);
    const double disc = 1.0 - p.a * p.a - p.charge * p.charge; double rh = 0, rc = 0;
    const bool sds_ok = p.lambda > 0.0 && sds::horizons(1.0, p.lambda, rh, rc);
    if ((sds_ok && (p.dist <= rh || p.dist >= rc)) || (!sds_ok && p.lambda == 0.0 && disc >= 0.0 && p.dist <= 1.0 + std::sqrt(disc)) || (c.observer != "static" && p.dist < lo)) {
      std::fprintf(stderr, "--dist %.4g: the camera must be between the horizons (%.4g < r < %.4g for this metric)\n", p.dist, lo, hi); std::exit(1);
    }
  }
  if (!p.wormhole && p.lambda == 0.0 && p.a * p.a + p.charge * p.charge >= 1.0 && p.dist < 3.0) std::fprintf(stderr, "warning: naked singularity with the camera at r < 3: trapped rays make the render very slow (the UI does not allow it)\n");
  if (p.charge > 0.0 || p.lambda > 0.0) {  // v2.1a/c/e: Kerr-Newman and SdS: only what is validated
    // KN (a^2 + Q^2 < 1): KN Novikov-Thorne/Page-Thorne thin disk with its own ISCO and redshift (ntk::); SdS or naked KN: Newtonian profile, no frequency shift and --rin
    const bool kn_ok = p.lambda == 0.0 && p.a * p.a + p.charge * p.charge < 1.0;
    if (p.model != 0 || p.hr > 0.0 || c.observer != "static" || (!kn_ok && p.rin < 0.0 && !p.nodisk)) {
      std::fprintf(stderr, "--charge/--lambda: thin disk and static observer only; SdS and naked Kerr-Newman (a^2 + Q^2 >= 1) need --rin (see --help)\n"); std::exit(1);
    }
    if (!kn_ok) p.nt = false;
    p.limb = false;  // limb darkening uses the Kerr gas frame
  }
}

static Cli parse(int argc, char** argv) {
  Cli c;
  apply_args(argc, argv, c);
  return c;
}

// observer velocity in the ZAMO frame from --observer (same convention as v0_6-kerr-cpu)
static void apply_observer(kcuda::Params& p, const std::string& obs) {
  if (obs == "orbit") { p.beta[0] = 0; p.beta[1] = 0; p.beta[2] = lorentz::circular_beta(p.a, p.dist, p.theta_deg * M_PI / 180.0); }
  else if (obs == "infall") { p.beta[0] = -lorentz::infall_beta_kerr(p.a, p.dist, p.theta_deg * M_PI / 180.0); p.beta[1] = 0; p.beta[2] = 0; }  // v4.0: exact Kerr value (v3_1: sqrt(2/r))
  else if (obs == "static") { p.beta[0] = p.beta[1] = p.beta[2] = 0; }
}

static const char* prec_name(kcuda::Precision pr) {
  return pr == kcuda::Precision::Double ? "double" : pr == kcuda::Precision::Float ? "float" : pr == kcuda::Precision::Df64 ? "df64" : pr == kcuda::Precision::Df64Mixed ? "df64-mixed" : "mixed";
}

static flight::Start start_of(const std::string& s) { return s == "zamo" ? flight::Start::Zamo : s == "infall" ? flight::Start::Infall : flight::Start::Orbit; }
static void fill_flight_params(kcuda::Params& p, const flight::Flight& f) {
  const auto s = f.state();
  p.dist = s.r; p.theta_deg = s.theta * 180.0 / M_PI; p.phi_deg = s.phi * 180.0 / M_PI;
  p.beta[0] = s.beta.x; p.beta[1] = s.beta.y; p.beta[2] = s.beta.z;
  const auto& b = f.basis();
  const Vec3* v[3] = {&b.fwd, &b.right, &b.up};
  double* dst[3] = {p.fwd, p.right, p.up};
  for (int k = 0; k < 3; ++k) { dst[k][0] = v[k]->x; dst[k][1] = v[k]->y; dst[k][2] = v[k]->z; }
}

// ---------------------------------------------------------------- selftest
// Rotation-axis regression (v0.6b bugs found in use): (1) central column: the ray with x = 0 (L = 0) had the
// final phi wrong by pi (vertical line); (2) camera near the pole (theta = 0.5, 179.5): in float 1 - mu^2
// lost all its digits, the step control did not converge (1e5 steps, "orbiting" rays = black streaks, 40x
// slower). Criteria: no orbiting ray, maximum steps < 2000, and the exit direction of the x = 0 ray within
// 0.02 rad of that of the neighbours x = +-1.3e-3 (~1 pixel at 1080p).
static int selftest_axis(const Cli& c) {
  int bad = 0;
  for (auto pr : {kcuda::Precision::Double, kcuda::Precision::Float})
    for (double th : {80.0, 30.0, 5.0, 0.5, 179.5})
      for (double a : {0.0, 0.9}) {
        kcuda::Params p = c.p;
        p.a = a; p.theta_deg = th; p.prec = pr; p.tol = pr == kcuda::Precision::Double ? 1e-8 : 2e-5;
        p.rin = kerr::isco(a, true);
        p.nodisk = true;  // only exit directions on the sky
        const double tan_half = std::tan(0.5 * p.fov_deg * M_PI / 180.0);
        std::vector<double> rays;
        auto add = [&](double x, double y) {
          const double nrm = std::sqrt(1 + x * x + y * y);
          rays.insert(rays.end(), {1.0 / nrm, y / nrm, -x / nrm});
        };
        const int nx = 65, ny = 37;  // odd width: the central pixel has x = 0 exactly
        for (int j = 0; j < ny; ++j)
          for (int i = 0; i < nx; ++i) add((2.0 * (i + 0.5) / nx - 1) * tan_half * 16.0 / 9.0, (1 - 2.0 * (j + 0.5) / ny) * tan_half);
        const size_t grid_n = rays.size() / 3;
        std::vector<double> ys;
        for (int j = 0; j < 25; ++j) {
          const double y = (-1.0 + 2.0 * j / 24.0) * tan_half;
          if (std::abs(y) < 0.15) continue;  // inside the shadow
          ys.push_back(y);
          add(0.0, y); add(1.3e-3, y); add(-1.3e-3, y);
        }
        std::vector<kcuda::RayOut> g;
        kcuda::trace_batch(p, rays, g);
        int orbiting = 0, smax = 0;
        for (size_t i = 0; i < grid_n; ++i) { orbiting += g[i].fate == 2; smax = std::max(smax, g[i].steps); }
        double worst = 0;
        for (size_t k = 0; k < ys.size(); ++k) {
          const auto& r0 = g[grid_n + 3 * k];
          for (int s = 1; s <= 2; ++s) {
            const auto& r1 = g[grid_n + 3 * k + s];
            if (r0.fate != 0 || r1.fate != 0) continue;
            auto dir = [](const kcuda::RayOut& r) {
              const double st = std::sqrt(std::max(0.0, 1 - r.mu_end * r.mu_end));
              return Vec3{st * std::cos(r.phi_end), st * std::sin(r.phi_end), r.mu_end};
            };
            const double dd = norm(dir(r0) - dir(r1));
            if (dd > 0.02 && std::getenv("BHS_DEBUG")) std::printf("   y=%.4f s=%d: x=0 mu=%.5f phi=%.5f steps=%d | nb mu=%.5f phi=%.5f steps=%d\n", ys[k], s, r0.mu_end, r0.phi_end, r0.steps, r1.mu_end, r1.phi_end, r1.steps);
            worst = std::max(worst, dd);
          }
        }
        const bool ok = orbiting == 0 && smax < 2000 && worst < 0.02;
        std::printf("axis %-6s a=%.1f th=%5.1f: orbiting %d, max steps %4d, dir(x=0) vs neighbours max %.2e %s\n",
                    pr == kcuda::Precision::Double ? "double" : "float", a, th, orbiting, smax, worst, ok ? "" : "FAILED");
        bad += !ok;
      }
  return bad;
}
// v0.7d: Novikov-Thorne LUT on the GPU vs nt::Profile (CPU), observer boost vs lorentz::observer_to_zamo,
// deterministic accumulation (fixed seed) and coherence of the resolve (bloom, tone mapping).
static int selftest_v07d(const Cli& c) {
  int bad = 0;
  auto check = [&](bool ok, const char* what, double v, double lim) {
    std::printf("  %-62s %.3e (limit %.1e) %s\n", what, v, lim, ok ? "" : "FAILED");
    bad += !ok;
  };
  // 1. NT: GPU (float table, double interpolation) vs nt::Profile::temperature (double)
  for (double a : {0.0, 0.9, 0.998}) {
    kcuda::Params p = c.p; p.a = a; p.nt = true;
    const nt::Profile prof(a, std::max(2.0 * p.rout, 100.0));
    std::vector<double> r;
    for (int i = 0; i < 400; ++i) r.push_back(kerr::isco(a) * std::pow(300.0 / kerr::isco(a), i / 399.0));  // r_isco ... 300 (includes the tail r > 100)
    r.push_back(0.5 * kerr::isco(a));  // inside the ISCO: T = 0
    std::vector<double> gpu;
    kcuda::nt_lookup(p, r, gpu);
    double worst = 0;
    for (size_t i = 0; i < r.size(); ++i) worst = std::max(worst, std::abs(gpu[i] - prof.temperature(r[i])));
    char buf[96]; std::snprintf(buf, sizeof buf, "NT LUT a=%.3f: max |T_gpu - T_cpu|", a);
    check(worst < 2e-6, buf, worst, 2e-6);
  }
  // 2. boost: GPU vs lorentz::observer_to_zamo
  {
    std::vector<double> np;
    std::vector<Vec3> bs = {{0, 0, 0}, {0, 0, 0.3}, {-0.447, 0, 0}, {0.2, -0.3, 0.5}, {0, 0, 0.9}};
    double worst = 0;
    for (const auto& b : bs) {
      np.clear();
      std::vector<Vec3> dirs;
      for (int i = 0; i < 200; ++i) {
        const Vec3 d = normalize(Vec3{std::cos(0.37 * i + 0.1), std::sin(1.3 * i) + 0.2, std::sin(0.71 * i + 0.4)});
        dirs.push_back(d); np.insert(np.end(), {d.x, d.y, d.z});
      }
      double bb[3] = {b.x, b.y, b.z};
      std::vector<double> out;
      kcuda::boost_batch(np, bb, out);
      for (size_t i = 0; i < dirs.size(); ++i) {
        const auto ph = lorentz::observer_to_zamo(dirs[i], b);
        worst = std::max({worst, std::abs(out[4 * i] - ph.n.x), std::abs(out[4 * i + 1] - ph.n.y), std::abs(out[4 * i + 2] - ph.n.z), std::abs(out[4 * i + 3] - ph.dop)});
      }
    }
    check(worst < GPU_LIM(1e-12, 5e-6), "boost GPU vs lorentz::observer_to_zamo (5 beta, 200 directions)", worst, GPU_LIM(1e-12, 5e-6));
  }
  // 3. deterministic accumulation + resolve coherence (small image, float)
  {
    kcuda::Params p = c.p;
    p.w = 192; p.h = 108; p.prec = kcuda::Precision::Float; p.tol = 2e-5; p.a = 0.9; p.theta_deg = 80; p.samples = 6; p.seed = 7;
    p.use_sky = c.p.use_sky;
    std::vector<uint8_t> a1, a2, a3, a4;
    kcuda::render(p); kcuda::download_rgb(a1);
    kcuda::render(p); kcuda::download_rgb(a2);
    size_t diff = 0;
    for (size_t i = 0; i < a1.size(); ++i) diff += a1[i] != a2[i];
    check(diff == 0, "accumulation with a fixed seed: differing bytes between 2 renders", double(diff), 0.5);
    kcuda::Params q = p; q.seed = 8;
    kcuda::render(q); kcuda::download_rgb(a3);
    size_t d2 = 0;
    for (size_t i = 0; i < a1.size(); ++i) d2 += a1[i] != a3[i];
    check(d2 > 0, "another seed changes the jitter (bytes differ)", double(d2), 1.0 - 0.5);
    // N samples with sample 0 centred: samples=1 is the centre sample (does not depend on the seed)
    kcuda::Params s1 = p; s1.samples = 1;
    kcuda::render(s1); kcuda::download_rgb(a3);
    s1.seed = 99; kcuda::render(s1); kcuda::download_rgb(a4);
    size_t d3 = 0;
    for (size_t i = 0; i < a3.size(); ++i) d3 += a3[i] != a4[i];
    check(d3 == 0, "samples=1 (pixel centre) independent of the seed", double(d3), 0.5);
    // bloom adds light: the frame mean rises; aces tone mapping != reinhard
    kcuda::Params b0 = p; b0.samples = 1;
    kcuda::Params b1 = b0; b1.bloom = 0.3;
    kcuda::render(b0); kcuda::download_rgb(a1);
    kcuda::render(b1); kcuda::download_rgb(a2);
    double m0 = 0, m1 = 0;
    for (size_t i = 0; i < a1.size(); ++i) { m0 += a1[i]; m1 += a2[i]; }
    check(m1 > m0, "bloom increases the mean luminance of the frame", (m1 - m0) / a1.size(), 0.0);
    // v0.8d: polish. Everything at 0 = identical (physical regression); each effect does what it says.
    auto bytes = [&](const kcuda::Params& q, std::vector<uint8_t>& out) { kcuda::render(q); kcuda::download_rgb(out); };
    auto ndiff = [](const std::vector<uint8_t>& x, const std::vector<uint8_t>& y) { size_t d = 0; for (size_t i = 0; i < x.size(); ++i) d += x[i] != y[i]; return d; };
    auto meanv = [](const std::vector<uint8_t>& x) { double m = 0; for (auto v : x) m += v; return m / x.size(); };
    kcuda::Params q0 = b0; q0.tonemap = kcuda::Tonemap::Aces; q0.bloom = 0.12;
    std::vector<uint8_t> r0, r1, r2;
    bytes(q0, r0);
    kcuda::Params q1 = q0; q1.glare = 0; q1.grain = 0; q1.vignette = 0; q1.chroma = 0; bytes(q1, r1);
    check(ndiff(r0, r1) == 0, "polish at 0: differing bytes (must be identical)", double(ndiff(r0, r1)), 0.5);
    kcuda::Params g = q0; g.glare = 0.5; bytes(g, r1);
    check(meanv(r1) > meanv(r0), "glare adds light (mean luminance rises)", meanv(r1) - meanv(r0), 0.0);
    kcuda::Params gr = q0; gr.grain = 0.05; bytes(gr, r1); bytes(gr, r2);
    check(ndiff(r1, r2) == 0 && ndiff(r1, r0) > 0, "grain: reproducible (fixed seed) and changes the image", double(ndiff(r1, r2)), 0.5);
    kcuda::Params gf = gr; gf.frame_index = 5; bytes(gf, r2);
    check(ndiff(r1, r2) > 0, "grain: the frame_index changes the noise", double(ndiff(r1, r2)), 0.5);
    kcuda::Params vg = q0; vg.vignette = 0.6; bytes(vg, r1);
    auto corner = [&](const std::vector<uint8_t>& x) { double m = 0; int n = 0; for (int j = 0; j < 12; ++j) for (int i = 0; i < 12; ++i) { for (int k = 0; k < 3; ++k) m += x[(size_t(j) * p.w + i) * 3 + k]; ++n; } return m / (3.0 * n); };
    check(corner(r1) <= corner(r0), "vignette: the corner does not get brighter", corner(r0) - corner(r1), -1e-9);
    kcuda::Params ch = q0; ch.chroma = 0.02; bytes(ch, r1);
    check(ndiff(r0, r1) > 0, "chroma: changes the image", double(ndiff(r0, r1)), 0.5);
    kcuda::Params b2 = b0; b2.tonemap = kcuda::Tonemap::Aces;
    kcuda::render(b2); kcuda::download_rgb(a3);
    size_t d4 = 0;
    for (size_t i = 0; i < a1.size(); ++i) d4 += a1[i] != a3[i];
    check(d4 > 0, "aces tone mapping differs from reinhard", double(d4), 0.5);
  }
  return bad;
}

// v0.8b: camera basis in the kernel (default = v0.6b bit-for-bit; rotated basis vs the host formula) and scripted flight
// The UI (and its contact sheet) load the 2nd sky of the wormhole by default (assets/sky/wise/wise_8k.exr); the CLI keeps
// the old behaviour (the 1st sky on both sides unless --sky2 is given) so that existing renders do not change.
static bool ensure_default_sky2(Cli& c, std::string& note) {
  if (!c.sky2.empty()) return true;  // given with --sky2 (already loaded in main)
#ifdef BHS_SKY2_DEFAULT
  const std::string path = BHS_SKY2_DEFAULT;
  std::string err;
  if (c.p.use_sky && kcuda::load_sky2(path, err)) { c.sky2 = path; return true; }
  note = c.p.use_sky ? "2nd sky not loaded (" + err + "): wormhole shows the same sky on both sides" : "";
#endif
  return !c.p.use_sky;
}

static void draw_flight_hud(const flight::Flight& fl, const kcuda::Params& p, int h) {
  const auto s = fl.state();
  const auto cs = flight::center_shift(p.a, s, fl.basis(), kerr::isco(p.a), p.rout);
  kcuda::hud_draw(flight::hud_text("FLIGHT", p.a, s, fl.pilot().consts(), cs, flight::accel_level(fl.level), fl.timescale, fl.captured(), false, true), std::max(1, h / 540));
}

// v0.9a: photon Q and mu in the gas frame (GPU vs core), and the effect of limb darkening / f_col on the images.
static int selftest_v09a(const Cli& c) {
  int bad = 0;
  auto check = [&](bool ok, const char* what, double v, double lim) {
    std::printf("  %-62s %.3e (limit %.1e) %s\n", what, v, lim, ok ? "" : "FAILED");
    bad += !ok;
  };
  // 1. mu(r, L, Q) GPU vs emission::emitter_mu
  {
    std::vector<double> rLQ;
    uint32_t h = 12345u;
    auto rnd = [&]() { h = h * 1664525u + 1013904223u; return double(h >> 8) / 16777216.0; };
    for (int i = 0; i < 2000; ++i) rLQ.insert(rLQ.end(), {3.0 + 47.0 * rnd(), -6.0 + 12.0 * rnd(), 120.0 * rnd()});
    for (double a : {0.0, 0.9, 0.998}) {
      std::vector<double> g;
      kcuda::emitter_mu_batch(a, rLQ, g);
      double worst = 0;
      for (size_t i = 0; i < g.size(); ++i) {
        const double cpu = emission::emitter_mu(a, rLQ[3 * i], rLQ[3 * i + 1], rLQ[3 * i + 2]);
        worst = std::max(worst, std::abs(g[i] - cpu));
      }
      check(worst < GPU_LIM(1e-12, 5e-6), a == 0.0 ? "mu GPU vs emission::emitter_mu (a=0, 2000 cases)" : a == 0.9 ? "mu GPU vs emission::emitter_mu (a=0.9)" : "mu GPU vs emission::emitter_mu (a=0.998)", worst, GPU_LIM(1e-12, 5e-6));
    }
  }
  // 2. photon Q: GPU (trace) vs kerr::trace
  {
    kcuda::Params p = c.p; p.a = 0.9; p.theta_deg = 75; p.prec = kcuda::Precision::Double;
    const int n = 400;
    std::vector<double> rays;
    for (int i = 0; i < n; ++i) {
      const double x = (-1.0 + 2.0 * (i + 0.5) / n) * 0.5, y = 0.1 + 0.3 * std::sin(i * 0.37);
      const double nrm = std::sqrt(1 + x * x + y * y);
      rays.insert(rays.end(), {1.0 / nrm, y / nrm, -x / nrm});
    }
    std::vector<kcuda::RayOut> g;
    kcuda::trace_batch(p, rays, g);
    double worst = 0; int hits = 0;
    for (int i = 0; i < n; ++i) {
      const auto t = kerr::trace(p.a, p.dist, p.theta_deg * M_PI / 180.0, rays[3 * i], rays[3 * i + 1], rays[3 * i + 2], kerr::Disk{kerr::isco(p.a, true), p.rout});
      hits += g[i].disk_hit;
      worst = std::max(worst, std::abs(g[i].Q - t.Q) / (1.0 + std::abs(t.Q)));
    }
    check(worst < GPU_LIM(1e-12, 5e-6) && hits > 0, "GPU Q vs kerr::trace (400 rays)", worst, GPU_LIM(1e-12, 5e-6));
  }
  // 3. image: limb darkening (flux conserved: face-on > 1, edge-on < 1), f_col = 1 equal to the default, f_col != 1 changes it
  {
    kcuda::Params p = c.p;
    p.w = 256; p.h = 144; p.prec = kcuda::Precision::Float; p.tol = 2e-5; p.a = 0.9; p.use_sky = false; p.samples = 1; p.tonemap = kcuda::Tonemap::Reinhard;
    p.fov_deg = 30; p.dist = 40;
    auto mean = [&](const kcuda::Params& q) {
      kcuda::render(q);
      std::vector<float> hdr; kcuda::download_hdr(hdr);
      double s = 0;
      for (size_t i = 0; i < hdr.size(); i += 4) s += 0.2126 * hdr[i] + 0.7152 * hdr[i + 1] + 0.0722 * hdr[i + 2];
      return s / (hdr.size() / 4);
    };
    for (double th : {5.0, 85.0}) {
      p.theta_deg = th;
      kcuda::Params q = p; q.limb = true;
      const double r = mean(q) / mean(p);
      if (th < 45) check(r > 1.10 && r < 1.30, "limb darkening face-on (theta = 5): mean luminance x1.10..1.30", r, 1.3);
      else check(r > 0.60 && r < 0.98, "limb darkening edge-on (theta = 85): mean luminance < 1", r, 0.98);
    }
    p.theta_deg = 60;
    kcuda::Params q = p; q.fcol = 1.0;
    check(std::abs(mean(q) - mean(p)) == 0.0, "f_col = 1 equal to the default (identical mean luminance)", 0.0, 0.0);
    q.fcol = 1.7; q.expose_physical = true;
    const double hard = mean(q) / mean(p);
    q.expose_physical = false;
    const double hard_rel = mean(q) / mean(p);
    check(hard != 1.0 && hard_rel != 1.0, "f_col = 1.7 changes the image (physical and relative)", hard, 1.0);
    std::printf("    f_col 1.7: mean luminance x%.3f with physical exposure, x%.3f renormalised to the peak\n", hard, hard_rel);
    q.fcol = 1.0;  // restore the LUT for the rest of the selftest
    mean(q);
  }
  return bad;
}

// v0.9a2: soft edge. GPU vs CPU skip, default intact, soft edge without jumps and letting you see what is behind it.
// v2.1a: Kerr-Newman on the GPU vs kerr::trace (CPU, q2 in kerr::Options): fate of each ray (escaped / absorbed), exit direction and first disk crossing
static int selftest_v21(const Cli& c) {
  int bad = 0;
  auto check = [&](bool ok, const char* what, double v, double lim) {
    std::printf("  %-62s %.3e (limit %.1e) %s\n", what, v, lim, ok ? "" : "FAILED");
    bad += !ok;
  };
  struct Case { const char* nm; double a, q; };
  for (const Case cs : {Case{"Kerr-Newman a = 0.5, Q = 0.5 (horizon)", 0.5, 0.5}, Case{"Reissner-Nordstrom Q = 0.8", 0.0, 0.8}, Case{"naked singularity a = 0.5, Q = 0.95", 0.5, 0.95}, Case{"Kerr control a = 0.5, Q = 0", 0.5, 0.0}}) {
    kcuda::Params p = c.p; p.a = cs.a; p.charge = cs.q; p.theta_deg = 80; p.dist = 40; p.prec = kcuda::Precision::Double; p.tol = 1e-9; p.r_far = 5e3; p.max_steps = 2000000; p.r_tail = 0; p.integ = 0;  // same integrator (DP45); compares both tracers stopping at the same r_far (the analytic tail has its own test, tests/escape_tail.py)
    p.rin = 3.0; p.rout = 20.0;
    std::vector<double> rays;
    for (int i = 0; i < 40; ++i)
      for (int j = 0; j < 40; ++j) {
        const double x = -0.22 + 0.44 * (i + 0.5) / 40, y = -0.22 + 0.44 * (j + 0.5) / 40, nrm = std::sqrt(1 + x * x + y * y);
        rays.insert(rays.end(), {1.0 / nrm, y / nrm, -x / nrm});
      }
    std::vector<kcuda::RayOut> g;
    kcuda::trace_batch(p, rays, g);
    kerr::Options ko; ko.rtol = p.tol; ko.atol = p.tol * 0.1; ko.q2 = cs.q * cs.q; ko.r_far = p.r_far; ko.max_steps = p.max_steps;
    int mism = 0, esc = 0, cap = 0, hit = 0; double worst_dir = 0, worst_r = 0, worst_phi = 0; std::map<int, int> mm;
    for (size_t i = 0; i < g.size(); ++i) {
      const auto t = kerr::trace(p.a, p.dist, p.theta_deg * M_PI / 180.0, rays[3 * i], rays[3 * i + 1], rays[3 * i + 2], kerr::Disk{p.rin, p.rout}, ko);
      const bool cesc = t.fate == kerr::Fate::Escaped && !t.disk_hit, gesc = g[i].fate == 0 && !g[i].disk_hit;
      if (cesc != gesc || int(t.disk_hit) != g[i].disk_hit) { ++mism; ++mm[int(t.fate) * 10 + g[i].fate + (t.disk_hit ? 100 : 0) + (g[i].disk_hit ? 1000 : 0)]; continue; }
      if (cesc) {
        ++esc; worst_dir = std::max(worst_dir, std::abs(std::cos(t.theta_end) - g[i].mu_end));
        double dphi = std::fmod(std::abs(t.phi_end - g[i].phi_end), 2.0 * M_PI); dphi = std::min(dphi, 2.0 * M_PI - dphi);  // v2.7: the azimuth too (the phi equation uses the KN Delta)
        worst_phi = std::max(worst_phi, dphi);
      }
      else if (t.disk_hit) { ++hit; worst_r = std::max(worst_r, std::abs(t.disk_r - g[i].disk_r)); } else ++cap;
    }
    std::printf("  %s: %d escaped, %d absorbed, %d on the disk, %d different fates\n", cs.nm, esc, cap, hit, mism);
    for (const auto& kv : mm) std::printf("    different fate [cpu fate*10 + gpu fate + 100 cpu disk + 1000 gpu disk] = %d : %d\n", kv.first, kv.second);
    // v2.7: strict criterion also on the naked singularity: the earlier 139/1600 different fates were the dphif defect (q2 was missing in Delta), not ill-conditioned rays
    check(mism <= 2 && esc > 100, "GPU fates = CPU (<= 2 of 1600)", double(mism), 2.0);
    // 4e-5 also in the Kerr control (Q = 0): it comes from the last step before r_far = 5e3 (d mu/dr ~ b/r^2 times a step), not from the charge
    check(worst_dir < 1e-4, "exit direction: max |dmu| GPU vs CPU (last step at r_far)", worst_dir, 1e-4);
    check(worst_r < GPU_LIM(1e-4, 5e-4), "first disk crossing: max |dr| GPU vs CPU", worst_r, GPU_LIM(1e-4, 5e-4));
    check(worst_phi < 5e-4, "exit azimuth: max |dphi| GPU vs CPU (mod 2 pi)", worst_phi, 5e-4);
  }
  return bad;
}

// v2.1c: Schwarzschild-de Sitter on the GPU: angular radius of the shadow vs sds::static_shadow_sin (analytic, verified in the CPU core against the radial ODE and the Binet identity)
static int selftest_v21c(const Cli& c) {
  int bad = 0;
  struct Case { double lam, rO; };
  for (const Case cs : {Case{0.002, 10.0}, Case{0.01, 8.0}, Case{0.03, 5.0}}) {
    double rh = 0, rc = 0;
    if (!sds::horizons(1.0, cs.lam, rh, rc) || !(cs.rO > rh && cs.rO < rc)) { std::printf("  invalid case (Lambda %.3f, r_O %.1f)\n", cs.lam, cs.rO); ++bad; continue; }
    kcuda::Params p = c.p; p.a = 0.0; p.charge = 0.0; p.lambda = cs.lam; p.theta_deg = 80; p.dist = cs.rO; p.prec = kcuda::Precision::Double; p.tol = 1e-10; p.rout = 0.0; p.max_steps = 2000000;
    auto captured_at = [&](const std::vector<double>& xs) {
      std::vector<double> rays;
      for (double x : xs) { const double n = std::sqrt(1 + x * x); rays.insert(rays.end(), {1.0 / n, 0.0, -x / n}); }
      std::vector<kcuda::RayOut> g; kcuda::trace_batch(p, rays, g);
      std::vector<int> cap; for (const auto& o : g) cap.push_back(o.fate == 1 && !o.disk_hit);
      return cap;
    };
    std::vector<double> xs; for (int k = 0; k < 2000; ++k) xs.push_back(0.001 * (k + 1));
    auto cap = captured_at(xs);
    int k0 = 0; while (k0 < 1999 && cap[k0]) ++k0;
    std::vector<double> xs2; for (int k = 0; k < 1001; ++k) xs2.push_back(xs[k0 - 1] + 1e-6 * k);
    auto cap2 = captured_at(xs2);
    int k1 = 0; while (k1 < 1000 && cap2[k1]) ++k1;
    const double x_edge = xs2[k1] - 0.5e-6;
    const double s_an = sds::static_shadow_sin(1.0, cs.lam, cs.rO), t_an = s_an / std::sqrt(1 - s_an * s_an);
    const double err = std::abs(x_edge - t_an) / t_an;
    std::printf("  SdS Lambda = %.3f, r_O = %.1f (horizons %.3f, %.3f): tan(alpha_c) GPU %.6f, analytic %.6f\n", cs.lam, cs.rO, rh, rc, x_edge, t_an);
    const bool ok = err < 2e-5; std::printf("  %-62s %.3e (limit %.1e) %s\n", "angular radius of the shadow: relative error", err, 2e-5, ok ? "" : "FAILED"); bad += !ok;
  }
  return bad;
}

// v2.1d: wormhole on the GPU (float) vs bhs::wh::trace (CPU, double) with the same l_max: swept angle psi and final side; and the flat tail (l_max = 100 vs 1e5)
static int selftest_v21d(const Cli& c) {
  int bad = 0;
  { kcuda::Params q = c.p; q.wormhole = true; std::string why; if (!kcuda::supported(q, why)) { std::printf("  SKIPPED (%s)\n", why.c_str()); return 0; } }
  struct Case { const char* nm; bool ellis; double rho, a, M; };
  for (const Case cs : {Case{"Ellis rho = 1", true, 1.0, 0.0, 0.0}, Case{"Interstellar (rho = 1, a = 0.005, M = 0.03498)", false, 1.0, 0.005, 0.03498}}) {
    kcuda::Params p = c.p; p.wormhole = true; p.wh_ellis = cs.ellis; p.wh_rho = cs.rho; p.wh_a = cs.a; p.wh_M = cs.M; p.wh_lc = 8.0; p.wh_lmax = 100.0;
    wh::Params wp; wp.rho = cs.rho; wp.a = cs.a; wp.M = cs.M; wp.ellis = cs.ellis;
    const double r0 = wh::r_of_l(wp, p.wh_lc), sa_c = cs.rho / r0;
    std::vector<double> al; for (int k = 0; k < 600; ++k) al.push_back(M_PI * (k + 0.5) / 600.0);
    std::vector<double> psi; std::vector<int> side;
    kcuda::wh_batch(p, al, psi, side);
    double worst = 0, worst_tail = 0; int mism = 0, n = 0;
    for (size_t k = 0; k < al.size(); ++k) {
      if (std::abs(std::sin(al[k]) - sa_c) < 2e-3) continue;   // neighbourhood of the critical ray: the side is very sensitive
      const auto t = wh::trace(wp, p.wh_lc, al[k], p.wh_lmax), t2 = wh::trace(wp, p.wh_lc, al[k], 1e5);
      ++n;
      if (t.side != side[k] || !t.ok) { ++mism; continue; }
      worst = std::max(worst, std::abs(t.psi - psi[k]));
      if (t2.ok && t2.side == t.side) worst_tail = std::max(worst_tail, std::abs(t2.psi - t.psi));
    }
    std::printf("  %s: %d rays, different side in %d\n", cs.nm, n, mism);
    auto check = [&](bool ok, const char* what, double v, double lim) { std::printf("  %-62s %.3e (limit %.1e) %s\n", what, v, lim, ok ? "" : "FAILED"); bad += !ok; };
    check(mism == 0, "sides GPU = CPU", double(mism), 0.0);
    check(worst < 2e-4, "psi: max |GPU (float) - CPU (double)| (same l_max)", worst, 2e-4);
    check(worst_tail < 2e-3, "flat tail: |psi(l_max = 100) - psi(l_max = 1e5)| (CPU)", worst_tail, 2e-3);
  }
  return bad;
}

// v2.1e: Kerr-Newman disk on the GPU: T(r) (float table) and redshift (double) vs ntk:: (CPU)
static int selftest_v21e(const Cli& c) {
  int bad = 0;
  for (const auto cs : {std::pair<double, double>{0.5, 0.5}, {0.0, 0.8}, {0.8, 0.3}, {0.0, 0.0}}) {
    kcuda::Params p = c.p; p.a = cs.first; p.charge = cs.second; p.theta_deg = 75; p.dist = 60; p.rout = 20.0; p.nt = true;
    const double q2 = cs.second * cs.second;
    const double rin = q2 > 0 ? ntk::isco(p.a, q2) : kerr::isco(p.a);
    std::vector<double> in; std::vector<double> rs;
    for (int k = 0; k < 200; ++k) { const double r = rin * std::pow(30.0 / rin, (k + 0.5) / 200.0); rs.push_back(r); in.insert(in.end(), {r, -3.0 + 0.03 * k}); }
    std::vector<double> out; kcuda::ntkn_batch(p, in, out);
    double wT = 0, wg = 0;
    // T table: the same ntk::Profile/nt::Profile (float on the GPU); compared with the ln r interpolation done here
    const double rout_prof = std::max(2.0 * p.rout, 100.0);
    std::vector<double> tab; double rin_t;
    if (q2 > 0) { ntk::Profile pr(p.a, q2, rout_prof); tab = pr.table(); rin_t = pr.r_in(); } else { nt::Profile pr(p.a, rout_prof); tab = pr.table(); rin_t = pr.r_in(); }
    auto Tcpu = [&](double r) { const double x = (std::log(r) - std::log(rin_t)) / (std::log(rout_prof) - std::log(rin_t)) * (tab.size() - 1); const int i = std::min<int>(int(tab.size()) - 2, int(x)); const double f = x - i; return (1 - f) * tab[i] + f * tab[i + 1]; };
    for (size_t k = 0; k < rs.size(); ++k) {
      wT = std::max(wT, std::abs(out[2 * k] - Tcpu(rs[k])));
      const double gc = q2 > 0 ? ntk::redshift(p.a, q2, rs[k], in[2 * k + 1], p.dist, p.theta_deg * M_PI / 180.0) : kerr::redshift(p.a, rs[k], in[2 * k + 1], p.dist, p.theta_deg * M_PI / 180.0);
      wg = std::max(wg, std::abs(out[2 * k + 1] - gc) / gc);
    }
    std::printf("  KN disk GPU vs CPU (a = %.2f, Q = %.2f, ISCO %.4f): max |dT| %.2e, max rel |dg| %.2e\n", p.a, cs.second, rin, wT, wg);
    const bool ok = wT < 1e-5 && wg < GPU_LIM(1e-10, 1e-5); if (!ok) std::printf("  FAILED\n"); bad += !ok;
  }
  return bad;
}

// v2.7: FLOAT robustness audit (the interactive app runs in float): N random scenarios (fixed seed) and fixed corners, at 96x54 with 2 samples; fails if the HDR
// has NaN/inf/negatives, warns if a ray does not terminate (steps = max_steps) or if a frame takes > 3 s. Respects the restrictions of each variant.
static int audit_float(const Cli& c, int n, uint32_t seed) {
  std::mt19937 rng(seed);
  auto U = [&](double a, double b) { return a + (b - a) * std::uniform_real_distribution<double>(0.0, 1.0)(rng); };
  auto pick = [&](std::initializer_list<double> v) { return *(v.begin() + std::uniform_int_distribution<int>(0, int(v.size()) - 1)(rng)); };
  int bad = 0, warn_steps = 0, warn_slow = 0, runs = 0;
  std::map<std::string, int> per_class, fail_class;
  for (int s = 0; s < n; ++s) {
    kcuda::Params p = c.p; p.w = 96; p.h = 54; p.samples = 2; p.prec = kcuda::Precision::Float; p.tol = 2e-5; p.use_sky = c.p.use_sky;
    const double u = U(0, 1);
    const char* cls;
    // geometry and camera
    p.a = pick({0.0, 0.1, 0.5, 0.9, 0.99, 0.998, 0.9999, U(0, 0.9999)});
    double rh = kerr::horizon(p.a);
    if (u < 0.55) cls = "kerr";
    else if (u < 0.70) { cls = "kn"; p.charge = U(0.05, 0.999) * std::sqrt(1.0 - p.a * p.a); rh = kerr::horizon(p.a, p.charge * p.charge); }
    else if (u < 0.75) { cls = "kn-nu"; p.charge = std::sqrt(std::max(0.0, 1.0 - p.a * p.a)) + U(0.05, 0.6); p.nt = false; p.rin = U(1.5, 6.0); rh = 0.05; }
    else if (u < 0.85) { cls = "sds"; p.a = 0; p.lambda = U(1e-4, 0.11); p.nt = false; p.rin = 6.0; p.nodisk = U(0, 1) < 0.5; sds::horizons(1.0, p.lambda, rh, p.wh_lc); }
    else if (u < 0.93) { cls = "wormhole"; p.wormhole = true; p.nodisk = true; p.wh_ellis = U(0, 1) < 0.5; if (!p.wh_ellis) { p.wh_rho = 1; p.wh_a = 0.005; p.wh_M = 0.03498; } p.wh_lc = std::exp(U(std::log(1.05), std::log(80.0))); rh = 0; }
    else { cls = "torus-radio"; p.model = 1; p.torus_rin = 7; p.torus_rmax = 12; p.ne0 = 1e5; p.plasma_beta = 10; p.theta_e_max = 20; p.mbh = 6.5e9; p.nu_ghz = 230; p.use_sky = false; }
    // distance: from r+ (with margin) to 2000 M; SdS between the horizons; torus >= 80
    double dmin = std::max(rh * 1.02 + 0.01, 1.05), dmax = 2000.0;
    if (!std::strcmp(cls, "sds")) { dmax = 0.97 * p.wh_lc; dmin = std::max(dmin, 1.05 * rh); }
    if (!std::strcmp(cls, "torus-radio")) dmin = 100.0;
    p.dist = std::exp(U(std::log(dmin), std::log(std::max(dmax, dmin * 1.01))));
    if (!std::strcmp(cls, "wormhole")) p.dist = p.wh_lc;
    if (!std::strcmp(cls, "sds")) p.wh_lc = 8.0;  // (the wh field is not used in SdS)
    p.theta_deg = pick({0.0, 0.001, 0.5, 5.0, 45.0, 89.99, 90.0, 90.01, 120.0, 179.5, 180.0, U(0, 180)});
    p.phi_deg = U(0, 360);
    p.fov_deg = pick({1.0, 5.0, 30.0, 60.0, 90.0, 120.0, 150.0, 170.0, U(2, 140)});
    p.rout = U(8, 60);
    p.exposure = std::exp(U(std::log(0.1), std::log(20.0)));
    // disk and effects (only Kerr/KN with a horizon: layer, turbulence, spot, slow light, observer motion)
    if (!std::strcmp(cls, "kerr") || !std::strcmp(cls, "kn")) {
      /* layer/volume only in Kerr (parse refuses --charge with --hr) */ if (!std::strcmp(cls, "kerr") && U(0, 1) < 0.3) { p.hr = U(0.01, 0.15); p.tau = U(0.5, 8); p.flare = U(0, 0.4); if (U(0, 1) < 0.5) { p.turb = U(0.2, 2); p.turb_scale = U(0.6, 3); } if (U(0, 1) < 0.3) { p.spot_r = U(7, 12); p.spot_phi_deg = U(0, 360); p.spot_size = U(0.5, 2); p.spot_amp = U(1, 6); } p.slowlight = U(0, 1) < 0.3; p.disk_time = U(0, 500); p.edge_soft = U(0, 1) < 0.3 ? U(0.05, 0.3) : 0.0; }
      if (!std::strcmp(cls, "kerr") && U(0, 1) < 0.25) { const double b = U(0, 0.99); const double th = U(0, M_PI), ph = U(0, 2 * M_PI); p.beta[0] = b * std::sin(th) * std::cos(ph); p.beta[1] = b * std::sin(th) * std::sin(ph); p.beta[2] = b * std::cos(th); }
      p.nodoppler = U(0, 1) < 0.1; p.limb = !std::strcmp(cls, "kerr") && U(0, 1) < 0.2;
    }
    if (U(0, 1) < 0.35) { p.bloom = U(0.05, 0.6); p.tonemap = kcuda::Tonemap::Aces; }
    if (U(0, 1) < 0.25) { p.glare = U(0.05, 0.3); p.grain = 0.02; p.vignette = 0.3; p.chroma = 0.003; }
    if (U(0, 1) < 0.2) { p.hdr = true; }
    ++runs; ++per_class[cls];
    kcuda::Stats st;
    const auto t0 = Clock::now();
    kcuda::render(p, &st);
    std::vector<float> h; kcuda::download_hdr(h);
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    size_t nonfinite = 0, negative = 0;
    for (size_t i = 0; i < h.size(); ++i) { if (i % 4 == 3) continue; if (!std::isfinite(h[i])) ++nonfinite; else if (h[i] < -1e-6f) ++negative; }
    const bool noterm = st.steps_max >= p.max_steps;
    char desc[512];
    std::snprintf(desc, sizeof desc, "[%s] a=%.5f Q=%.4f L=%.4f d=%.4f th=%.4f phi=%.1f fov=%.1f rout=%.1f hr=%.3f beta=(%.2f,%.2f,%.2f) wh=%d", cls, p.a, p.charge, p.lambda, p.dist, p.theta_deg, p.phi_deg, p.fov_deg, p.rout, p.hr, p.beta[0], p.beta[1], p.beta[2], int(p.wormhole));
    if (st.sanitized > 0 && std::getenv("AUDIT_DEBUG")) {  // diagnostic: where does the NaN come from? (tracing or shading)
      std::vector<double> rays; const double tf = std::tan(0.5 * p.fov_deg * M_PI / 180.0);
      for (int i = 0; i < 60; ++i) for (int j = 0; j < 60; ++j) { const double x = (2.0 * (i + 0.5) / 60 - 1) * tf, y = (2.0 * (j + 0.5) / 60 - 1) * tf, nrm = std::sqrt(1 + x * x + y * y); rays.insert(rays.end(), {1.0 / nrm, y / nrm, -x / nrm}); }
      std::vector<kcuda::RayOut> go; kcuda::trace_batch(p, rays, go);
      int nm = 0, np = 0, nd = 0, nl = 0, f0 = 0, f1 = 0, f2 = 0, hit = 0;
      for (auto& o : go) { nm += !std::isfinite(o.mu_end); np += !std::isfinite(o.phi_end); nd += !std::isfinite(o.disk_r); nl += !std::isfinite(o.L); f0 += o.fate == 0; f1 += o.fate == 1; f2 += o.fate == 2; hit += o.disk_hit; }
      std::printf("    diag trace: non-finite mu_end %d phi_end %d disk_r %d L %d | fate0 %d fate1 %d fate2 %d disk %d of %zu\n", nm, np, nd, nl, f0, f1, f2, hit, go.size());
    }
    if (st.sanitized > 0) { ++bad; ++fail_class[cls]; std::printf("  FAILED: %d non-finite pixels sanitised: %s\n", st.sanitized, desc); }
    if (nonfinite || negative) { ++bad; ++fail_class[cls]; std::printf("  FAILED: %zu non-finite, %zu negative: %s\n", nonfinite, negative, desc); }
    if (noterm) { ++warn_steps; std::printf("  WARNING (ray did not terminate, max steps %d): %s\n", st.steps_max, desc); }
    if (ms > 3000.0) { ++warn_slow; std::printf("  WARNING (slow, %.0f ms): %s\n", ms, desc); }
  }
  std::printf("float audit: %d scenarios (seed %u):", runs, seed);
  for (auto& kv : per_class) std::printf(" %s=%d", kv.first.c_str(), kv.second);
  std::printf("\n  failures (NaN/inf/negative): %d | warnings: %d did not terminate, %d slow\n", bad, warn_steps, warn_slow);
  return bad;
}

#ifdef BHS_IMGUI
// v3.1: validates WITHOUT a window all the panel's scenarios (ui::make_setup): applies, renders at 480x270 in float, checks finite HDR and non-sanitised pixels, and
// writes a contact sheet (one cell per scenario, in ui.cpp order). It serves as a UI test and as a catalogue.
static int ui_scenarios(Cli& c, const std::string& out) {
  std::string sky2_note; const bool sky2_ok = ensure_default_sky2(c, sky2_note);
  if (!sky2_note.empty()) std::printf("  %s\n", sky2_note.c_str());
  const int n = ui::scenario_count(), tw = 480, th = 270, cols = 4, rows = (n + cols - 1) / cols;
  std::vector<uint8_t> sheet(size_t(cols * tw) * size_t(rows * th) * 3, 0);
  int bad = 0, skipped = 0;
  for (int i = 0; i < n; ++i) {
    kcuda::Params base = c.p; base.w = tw; base.h = th;
    ui::Setup s = ui::make_setup(i, base);
    kcuda::Params p = s.p; p.w = tw; p.h = th; p.samples = 4; p.prec = kcuda::Precision::Float; p.tol = 2e-5;
    if (s.cinematic) apply_cinematic(p, true);
    p.dist = s.cam.dist; p.theta_deg = s.cam.theta_deg; p.phi_deg = s.cam.phi_deg;
    apply_observer(p, s.observer);
    for (int k = 0; k < 3; ++k) { p.fwd[k] = k == 0 ? -1 : 0; p.right[k] = k == 2 ? 1 : 0; p.up[k] = k == 1 ? -1 : 0; }
    std::string gerr, why;
    if (!s.grmhd.empty()) { if (kcuda::grmhd_load(s.grmhd, gerr)) p.a = kcuda::grmhd_spin(); else { std::printf("  [%2d] %-48s SKIPPED (%s)\n", i, ui::scenario_title(i), gerr.c_str()); continue; } }
    if (p.model == 6) { DebrisSim ds; std::string derr; if (!ds.sync(p, derr)) { std::printf("  [%2d] %-48s SKIPPED (%s)\n", i, ui::scenario_title(i), derr.c_str()); continue; } }
    if (!kcuda::supported(p, why)) { std::printf("  [%2d] %-48s SKIPPED (not in this renderer: %s)\n", i, ui::scenario_title(i), why.c_str()); ++skipped; continue; }
    kcuda::Stats st; kcuda::render(p, &st);
    std::vector<float> h; kcuda::download_hdr(h);
    size_t nonfinite = 0; for (size_t q = 0; q < h.size(); ++q) if (q % 4 != 3 && !std::isfinite(h[q])) ++nonfinite;
    const ui::Badge b = ui::classify(p, s.cinematic, why);
    bool ok = nonfinite == 0 && st.sanitized == 0;
    if (p.wormhole && p.use_sky && sky2_ok && !s.wh_orbit) {  // the 2nd sky must change the image (the far side of the throat); the orbit scenarios start far away, where the throat is a small disc
      std::vector<float> h2; kcuda::Params q = p; q.sky2_off = true; kcuda::render(q); kcuda::download_hdr(h2);
      kcuda::render(p);
      double d = 0, tot = 0; for (size_t q2 = 0; q2 < h.size(); ++q2) { d += std::abs(h[q2] - h2[q2]); tot += std::abs(h[q2]); }
      const bool differs = d / tot > 1e-2;
      std::printf("       wormhole 2nd sky changes the image: |diff|/sum = %.3e %s\n", d / tot, differs ? "" : "FAILED");
      ok = ok && differs;
    }
    std::printf("  [%2d] %-48s %-22s %s (max steps %d)\n", i, ui::scenario_title(i), ui::badge_name(b), ok ? "OK" : "FAILED", st.steps_max);
    bad += !ok;
    std::vector<uint8_t> rgb; kcuda::download_rgb(rgb);
    const int cx = (i % cols) * tw, cy = (i / cols) * th;
    for (int y = 0; y < th; ++y) std::memcpy(&sheet[(size_t(cy + y) * cols * tw + cx) * 3], &rgb[size_t(y) * tw * 3], size_t(tw) * 3);
  }
  if (!out.empty() && !png::write_file(out, png::encode_rgb(cols * tw, rows * th, sheet))) { std::fprintf(stderr, "error writing %s\n", out.c_str()); return 1; }
  std::printf("UI scenarios: %d, skipped (not in this renderer): %d, failures: %d%s%s\n", n, skipped, bad, out.empty() ? "" : ", contact sheet: ", out.c_str());
  return bad ? 1 : 0;
}
#endif

static int selftest_v09a2(const Cli& c) {
  int bad = 0;
  auto check = [&](bool ok, const char* what, double v, double lim) {
    std::printf("  %-62s %.3e (limit %.1e) %s\n", what, v, lim, ok ? "" : "FAILED");
    bad += !ok;
  };
  {  // 1. second crossing: kcuda::trace_batch(skip) vs kerr::trace(Disk::skip)
    kcuda::Params p = c.p; p.a = 0.9; p.theta_deg = 80; p.prec = kcuda::Precision::Double; p.rout = 60.0; p.integ = 0;  // DP45 on both sides
    std::vector<double> rays;
    for (int i = 0; i < 40; ++i)
      for (int j = 0; j < 40; ++j) {
        const double x = -0.22 + 0.44 * (i + 0.5) / 40, y = -0.22 + 0.44 * (j + 0.5) / 40, nrm = std::sqrt(1 + x * x + y * y);
        rays.insert(rays.end(), {1.0 / nrm, y / nrm, -x / nrm});
      }
    std::vector<kcuda::RayOut> g;
    kcuda::trace_batch(p, rays, g, 1);
    // same tolerances on both sides (as in the 1st-crossing selftest); higher-order images amplify the error, hence p99
    kerr::Options ko; ko.rtol = p.tol; ko.atol = p.tol * 0.1;
    std::vector<double> dr; int both = 0, mism = 0;
    for (size_t i = 0; i < g.size(); ++i) {
      const auto t = kerr::trace(p.a, p.dist, p.theta_deg * M_PI / 180.0, rays[3 * i], rays[3 * i + 1], rays[3 * i + 2], kerr::Disk{kerr::isco(p.a, true), p.rout, 1}, ko);
      if (int(t.disk_hit) != g[i].disk_hit) { ++mism; continue; }
      if (t.disk_hit) { ++both; dr.push_back(std::abs(t.disk_r - g[i].disk_r)); }
    }
    std::sort(dr.begin(), dr.end());
    const double worst = dr.empty() ? 0.0 : dr[size_t(0.99 * (dr.size() - 1))];
    std::printf("    dr: p50 %.2e p99 %.2e max %.2e\n", dr.empty() ? 0.0 : dr[dr.size() / 2], worst, dr.empty() ? 0.0 : dr.back());
    // measured: p99(|dr|) = 1.9e-4, 5.7e-6, 1.2e-7 for tol = 1e-6, 1e-8, 1e-10 (scales with the tolerance: higher-order images, not a systematic error)
    check(both > 20 && mism <= int(g.size()) / 200 && worst < GPU_LIM(2000.0, 4000.0) * p.tol, "2nd crossing (skip = 1): GPU vs kerr::trace, p99 of |dr| < 2000 tol", worst, GPU_LIM(2000.0, 4000.0) * p.tol);
    std::printf("    %d rays with a 2nd crossing, %d with a different fate\n", both, mism);
  }
  {  // 2. image: soft edge (soft 0.3) keeps the mean brightness, only changes the fringe; noise does not blow up
    kcuda::Params p = c.p;
    p.w = 256; p.h = 144; p.prec = kcuda::Precision::Float; p.tol = 2e-5; p.a = 0.9; p.use_sky = false; p.samples = 1; p.theta_deg = 70; p.rout = 16;
    auto mean = [&](const kcuda::Params& q, std::vector<float>* keep = nullptr) {
      kcuda::render(q);
      std::vector<float> hdr; kcuda::download_hdr(hdr);
      double s = 0;
      for (size_t i = 0; i < hdr.size(); i += 4) s += 0.2126 * hdr[i] + 0.7152 * hdr[i + 1] + 0.0722 * hdr[i + 2];
      if (keep) *keep = hdr;
      return s / (hdr.size() / 4);
    };
    std::vector<float> h0, h1;
    const double m0 = mean(p, &h0);
    kcuda::Params q = p; q.edge_soft = 0.0; q.edge_noise = 0.0;
    check(mean(q) == m0, "edge-soft = 0, edge-noise = 0 equal to the default", 0.0, 0.0);
    q.edge_soft = 0.3;
    const double m1 = mean(q, &h1);
    check(m1 < m0 && m1 > 0.8 * m0, "soft edge (0.3): mean brightness lower but > 80 % of the hard one", m1 / m0, 0.8);
    size_t same = 0, n = h0.size() / 4;  // pixels far from the edge stay equal
    for (size_t i = 0; i < h0.size(); i += 4) same += h0[i + 1] == h1[i + 1];
    check(same > n / 2, "more than half of the pixels (far from the edge) unchanged", double(same) / n, 0.5);
    q.edge_noise = 0.2;
    std::vector<float> h2; mean(q, &h2);
    bool finite = true; for (float v : h2) finite &= std::isfinite(v);
    check(finite, "soft edge + noise 0.2: finite HDR", 0.0, 0.0);
  }
  return bad;
}

// v0.9b: thick disk. Analytic face-on oracle (I = B (1 - e^(-tau/mu_gas))), limits and convergences.
static int selftest_v09b(const Cli& c) {
  int bad = 0;
  auto check = [&](bool ok, const char* what, double v, double lim) {
    std::printf("  %-62s %.3e (limit %.1e) %s\n", what, v, lim, ok ? "" : "FAILED");
    bad += !ok;
  };
  auto hdr_of = [&](const kcuda::Params& q) { kcuda::render(q); std::vector<float> h; kcuda::download_hdr(h); return h; };
  auto mean_of = [&](const std::vector<float>& h) {
    double s = 0;
    for (size_t i = 0; i < h.size(); i += 4) s += 0.2126 * h[i] + 0.7152 * h[i + 1] + 0.0722 * h[i + 2];
    return s / (h.size() / 4);
  };
  // 1. face-on (theta = 1 degree, D = 1000, a = 0): each disk pixel = exposure * LUT(g T) * (1 - exp(-tau / mu_gas)),
  //    with r, L, Q from the thin-disk crossing (kerr::trace) and mu_gas = emission::emitter_mu (v0.9a)
  {
    kcuda::Params p = c.p;
    p.w = 64; p.h = 64; p.prec = kcuda::Precision::Double; p.tol = 1e-8; p.a = 0.0; p.dist = 1000.0; p.theta_deg = 1.0; p.fov_deg = 8.0;
    p.rout = 100.0; p.use_sky = false; p.samples = 1; p.nt = true; p.hr = 0.004; p.vol_sub = 8; p.tonemap = kcuda::Tonemap::Reinhard;
    const double rin = kerr::isco(p.a, true);
    const nt::Profile prof(p.a, std::max(2.0 * p.rout, 100.0));
    const std::vector<float> lutd = lut::build();
    const Vec3 ref = lut::lookup(lutd, p.tpeak);
    const double k0 = p.exposure * 0.5 / (0.2126 * ref.x + 0.7152 * ref.y + 0.0722 * ref.z);
    const double tan_half = std::tan(0.5 * p.fov_deg * M_PI / 180.0);
    for (double tau : {0.5, 2.0}) {
      p.tau = tau;
      const auto h = hdr_of(p);
      double worst = 0; int n = 0;
      for (int j = 8; j < 64; j += 7)
        for (int i = 8; i < 64; i += 7) {
          const double x = (2.0 * ((i + 0.5) / p.w) - 1.0) * tan_half, y = (1.0 - 2.0 * ((j + 0.5) / p.h)) * tan_half;
          const double nrm = std::sqrt(1 + x * x + y * y);
          const auto t = kerr::trace(p.a, p.dist, p.theta_deg * M_PI / 180.0, 1.0 / nrm, y / nrm, -x / nrm, kerr::Disk{rin, p.rout}, kerr::Options{1e-10, 1e-9});
          if (!t.disk_hit || t.disk_r < 1.2 * rin) continue;
          const double g = kerr::redshift(p.a, t.disk_r, t.L, p.dist, p.theta_deg * M_PI / 180.0);
          const double mu = emission::emitter_mu(p.a, t.disk_r, t.L, t.Q);
          const Vec3 col = lut::lookup(lutd, g * p.tpeak * prof.temperature(t.disk_r));
          const double expect = k0 * col.y * (1.0 - std::exp(-tau / mu));
          const double got = h[4 * (size_t(j) * p.w + i) + 1];
          if (expect < 1e-4) continue;
          worst = std::max(worst, std::abs(got - expect) / expect);
          ++n;
        }
      char what[128];
      std::snprintf(what, sizeof what, "face-on, tau = %.1f: I = B(1 - e^(-tau/mu_gas)), max relative error (%d pixels)", tau, n);
      check(n > 20 && worst < 0.03, what, worst, 0.03);
    }
  }
  // 2. inclined image: limits and convergences
  {
    kcuda::Params p = c.p;
    p.w = 192; p.h = 108; p.prec = kcuda::Precision::Float; p.tol = 2e-5; p.a = 0.9; p.theta_deg = 75; p.use_sky = false; p.samples = 1; p.fov_deg = 30;
    p.hr = 0.05; p.tau = 10.0; p.vol_sub = 4;
    const auto base = hdr_of(p);
    // tau -> 0: optically thin regime, luminance linear in tau
    kcuda::Params a1 = p, a2 = p; a1.tau = 0.01; a2.tau = 0.02;
    const double thin_ratio = mean_of(hdr_of(a1)) / mean_of(hdr_of(a2));
    check(std::abs(thin_ratio - 0.5) < 0.03, "tau -> 0: L(0.01) / L(0.02) = 1/2 (thin regime)", thin_ratio, 0.5);
    // sub-sample refinement (Hermite per step)
    kcuda::Params s16 = p; s16.vol_sub = 16;
    const double msub = mean_of(hdr_of(s16)) / mean_of(base);
    check(std::abs(msub - 1.0) < 0.01, "vol_sub 4 vs 16: mean luminance within 1 %", msub, 1.0);
    // float vs double
    kcuda::Params dd = p; dd.prec = kcuda::Precision::Double; dd.tol = 1e-8;
    const double mdbl = mean_of(hdr_of(dd)) / mean_of(base);
    check(std::abs(mdbl - 1.0) < 0.01, "float vs double: mean luminance within 1 %", mdbl, 1.0);
    // H/r -> 0 with large tau converges (the thin disk is the limit)
    kcuda::Params h1 = p, h2 = p; h1.hr = 0.004; h1.tau = 300; h2.hr = 0.002; h2.tau = 300;
    const double mh = mean_of(hdr_of(h1)) / mean_of(hdr_of(h2));
    check(std::abs(mh - 1.0) < 0.02, "H/r 0.004 vs 0.002 (tau = 300): converges to the thin disk", mh, 1.0);
    // thicker: slightly more visible area => larger luminance (does not decrease); and finite
    kcuda::Params th = p; th.hr = 0.15;
    const auto ht = hdr_of(th);
    bool finite = true; for (float v : ht) finite &= std::isfinite(v);
    check(finite && mean_of(ht) > 0.0, "H/r = 0.15: finite and positive HDR", mean_of(ht), 0.0);
  }
  return bad;
}

// v0.9c: turbulence, hot spot and flare. Device vs core, spot period, rotation direction consistent with the Doppler.
static int selftest_v09c(const Cli& c) {
  int bad = 0;
  auto check = [&](bool ok, const char* what, double v, double lim) {
    std::printf("  %-62s %.3e (limit %.1e) %s\n", what, v, lim, ok ? "" : "FAILED");
    bad += !ok;
  };
  auto hdr_of = [&](const kcuda::Params& q) { kcuda::render(q); std::vector<float> h; kcuda::download_hdr(h); return h; };
  auto lum = [&](const std::vector<float>& h, size_t i) { return 0.2126 * h[4 * i] + 0.7152 * h[4 * i + 1] + 0.0722 * h[4 * i + 2]; };
  kcuda::Params base = c.p;
  base.w = 192; base.h = 108; base.prec = kcuda::Precision::Float; base.tol = 2e-5; base.a = 0.9; base.theta_deg = 75; base.use_sky = false; base.samples = 1;
  base.fov_deg = 30; base.hr = 0.06; base.tau = 6.0; base.rout = 16;
  // 1. device (float) vs core (double): density factor and spot T factor
  {
    kcuda::Params p = base; p.turb = 0.8; p.turb_scale = 2.0; p.disk_time = 137.0;
    p.spot_r = 9.0; p.spot_phi_deg = 40.0; p.spot_size = 1.3; p.spot_amp = 5.0; p.flare_t = 150.0; p.flare_w = 30.0; p.flare_boost = 2.0;
    std::vector<double> in;
    uint32_t h = 4242u;
    auto rnd = [&]() { h = h * 1664525u + 1013904223u; return double(h >> 8) / 16777216.0; };
    for (int i = 0; i < 3000; ++i) in.insert(in.end(), {6.5 + 9.0 * rnd(), 6.283185307 * rnd(), (rnd() - 0.5) * 0.3});
    std::vector<double> g;
    kcuda::turb_batch(p, in, g);
    turb::Spot sp; sp.r = p.spot_r; sp.phi0 = p.spot_phi_deg * M_PI / 180.0; sp.size = p.spot_size; sp.amp = p.spot_amp; sp.fl_t = p.flare_t; sp.fl_w = p.flare_w; sp.fl_boost = p.flare_boost;
    double wd = 0, ws = 0;
    for (size_t i = 0; i < g.size() / 2; ++i) {
      const double r = in[3 * i], ph = in[3 * i + 1], mu = in[3 * i + 2];
      const double hh = p.hr;  // flare = 0: H/r = hr
      const double d = turb::density_factor(r, ph, mu, p.disk_time, p.a, hh, p.turb, p.turb_scale);
      const double s = turb::spot_T_factor(sp, p.a, r, ph, mu, p.disk_time);
      wd = std::max(wd, std::abs(g[2 * i] - d) / d);
      ws = std::max(ws, std::abs(g[2 * i + 1] - s) / s);
    }
    check(wd < 5e-3, "GPU (float) density factor vs core (double), t = 137, 3000 points", wd, 5e-3);
    check(ws < 1e-4, "GPU spot T factor vs core (with flare)", ws, 1e-4);
  }
  // 2. spot period: at t and t + 2 pi / Omega(r_h) the image is the same; at half a period it is different
  {
    kcuda::Params p = base; p.spot_r = 9.0; p.spot_phi_deg = 100.0; p.spot_size = 1.3; p.spot_amp = 6.0;
    const double T = 2.0 * M_PI / turb::omega(p.spot_r, p.a);
    p.disk_time = 10.0;
    const auto i0 = hdr_of(p);
    p.disk_time = 10.0 + T;
    const auto i1 = hdr_of(p);
    p.disk_time = 10.0 + 0.5 * T;
    const auto i2 = hdr_of(p);
    double d1 = 0, d2 = 0, sc = 0;
    for (size_t i = 0; i < i0.size() / 4; ++i) { d1 += std::abs(lum(i0, i) - lum(i1, i)); d2 += std::abs(lum(i0, i) - lum(i2, i)); sc += lum(i0, i); }
    check(d1 / sc < 1e-4 && d2 / sc > 5e-3, "spot: image(t) = image(t + 2 pi / Omega(r_h)) and != at half a period", d1 / sc, 1e-4);
    std::printf("    period %.2f M; |diff|/sum: full period %.2e, half period %.2e\n", T, d1 / sc, d2 / sc);
  }
  // 3. rotation direction: the spot (starting from the far side) moves towards the approaching (brighter, Doppler) side
  {
    kcuda::Params p = base; p.spot_r = 9.0; p.spot_phi_deg = 180.0; p.spot_size = 1.2; p.spot_amp = 8.0;
    kcuda::Params q = p; q.spot_amp = 0.0;
    const auto b0 = hdr_of(q);
    double xb = 0, sb = 0;
    for (int j = 0; j < p.h; ++j) for (int i = 0; i < p.w; ++i) { const double L = lum(b0, size_t(j) * p.w + i); xb += L * (i + 0.5 - 0.5 * p.w); sb += L; }
    const double side = xb / sb;  // < 0: the left side (approaching) is the brighter one
    auto centroid = [&](double t) {
      p.disk_time = t;
      const auto s = hdr_of(p);
      double x = 0, w = 0;
      for (int j = 0; j < p.h; ++j) for (int i = 0; i < p.w; ++i) { const double d = std::max(0.0, lum(s, size_t(j) * p.w + i) - lum(b0, size_t(j) * p.w + i)); x += d * (i + 0.5 - 0.5 * p.w); w += d; }
      return x / w;
    };
    const double dt = 0.5 / turb::omega(p.spot_r, p.a);  // 0.5 rad
    const double c0 = centroid(0.0), c1 = centroid(dt);
    check((c1 - c0) * side > 0.0 && std::abs(c1 - c0) > 2.0, "spot: moves towards the approaching (brighter, Doppler) side", c1 - c0, 0.0);
    std::printf("    bright side (image centroid) %.1f px; spot centroid %.1f -> %.1f px in 0.5 rad\n", side, c0, c1);
  }
  // 4. turbulence: preserves the mean luminance (lognormal normalisation) but changes the image; evolves in time; finite
  {
    kcuda::Params p = base; p.turb = 0.7; p.disk_time = 0.0;
    const auto t0 = hdr_of(p);
    p.disk_time = 60.0;
    const auto t1 = hdr_of(p);
    kcuda::Params q = base;
    const auto s0 = hdr_of(q);
    double m0 = 0, ms = 0, dt = 0; bool finite = true;
    for (size_t i = 0; i < t0.size() / 4; ++i) { m0 += lum(t0, i); ms += lum(s0, i); dt += std::abs(lum(t0, i) - lum(t1, i)); }
    for (float v : t1) finite &= std::isfinite(v);
    check(std::abs(m0 / ms - 1.0) < 0.10 && finite, "turbulence: mean luminance = smooth +- 10 % (and finite)", m0 / ms, 0.10);
    check(dt / m0 > 1e-3, "turbulence: the image evolves with the disk time (t = 0 vs 60)", dt / m0, 1e-3);
  }
  return bad;
}

static int selftest_v10(const Cli& c);
static int selftest_v22b(const Cli& c);
static int selftest_v22f(const Cli& c);
static double render_route_frame(const route::Route& r, const route::Trajectory& tr, kcuda::Params p, int f, int N, double shutter);
// v0.9c2: slow light. Flight time accumulated on the GPU vs kerr::trace::t_disk (Schwarzschild validated by quadrature in the core), and the
// end-to-end oracle: a uniform flare peaks at each pixel at t_f + t_flight(pixel) - T_ref.
static int selftest_v09c2(const Cli& c) {
  int bad = 0;
  auto check = [&](bool ok, const char* what, double v, double lim) {
    std::printf("  %-62s %.3e (limit %.1e) %s\n", what, v, lim, ok ? "" : "FAILED");
    bad += !ok;
  };
  auto tref_of = [](double D) { return (D + 2.0 * std::log(D / 2.0 - 1.0)) - (10.0 + 2.0 * std::log(4.0)); };
  // 1. GPU flight time (T where the transmittance drops to 1/2, thin opaque layer) vs the CPU's t_disk
  for (double a : {0.0, 0.9}) {
    kcuda::Params p = c.p; p.a = a; p.dist = 60.0; p.theta_deg = a == 0.0 ? 1.0 : 70.0; p.fov_deg = a == 0.0 ? 40.0 : 20.0; p.prec = kcuda::Precision::Double; p.tol = 1e-8;
    p.rout = 40.0; p.hr = 0.0005; p.tau = 100.0; p.vol_sub = 64; p.slowlight = true;
    // T_half is the time where the transmittance drops to 1/2, ~2.5 H ABOVE the plane: the offset ~ 2.5 H / cos(ray inclination) is systematic (measured with
    // hr = 0.004: 0.14 M at a = 0, 0.53 M at a = 0.9 and theta = 70). With hr = 0.0005 it is 8x smaller
    const double rin = kerr::isco(a, true), tan_half = std::tan(0.5 * p.fov_deg * M_PI / 180.0);
    std::vector<double> rays;
    for (int j = 0; j < 14; ++j)
      for (int i = 0; i < 14; ++i) {
        const double x = (2.0 * (i + 0.5) / 14 - 1.0) * tan_half, y = (2.0 * (j + 0.5) / 14 - 1.0) * tan_half, nrm = std::sqrt(1 + x * x + y * y);
        rays.insert(rays.end(), {1.0 / nrm, y / nrm, -x / nrm});
      }
    std::vector<double> g;
    kcuda::vol_flight_batch(p, rays, g);
    kerr::Options ko; ko.atol = 1e-10; ko.rtol = 1e-9;
    double worst = 0; int n = 0;
    for (size_t k = 0; k < g.size(); ++k) {
      const auto t = kerr::trace(a, p.dist, p.theta_deg * M_PI / 180.0, rays[3 * k], rays[3 * k + 1], rays[3 * k + 2], kerr::Disk{rin, p.rout}, ko);
      if (!t.disk_hit || t.disk_r < 1.15 * rin || g[k] < 0) continue;
      worst = std::max(worst, std::abs(g[k] - t.t_disk) / t.t_disk);
      ++n;
    }
    char what[128];
    std::snprintf(what, sizeof what, "GPU flight time vs kerr::trace t_disk, a = %.1f (%d rays), max relative error", a, n);
    check(n > 15 && worst < 3e-3, what, worst, 3e-3);
  }
  // 2. uniform flare (giant spot): the peak of each pixel is at t_f + t_flight - T_ref (slow light) or at t_f (instantaneous light)
  {
    kcuda::Params p = c.p;
    p.w = 24; p.h = 14; p.prec = kcuda::Precision::Float; p.tol = 2e-5; p.a = 0.0; p.dist = 60.0; p.theta_deg = 60.0; p.fov_deg = 16.0; p.use_sky = false; p.samples = 1;
    p.rout = 16; p.hr = 0.01; p.tau = 50.0; p.vol_sub = 4;
    p.spot_r = 10.0; p.spot_phi_deg = 0.0; p.spot_size = 1e4; p.spot_amp = 1.0; p.flare_t = 100.0; p.flare_w = 12.0; p.flare_boost = 20.0;
    const double tref = tref_of(p.dist), tan_half = std::tan(0.5 * p.fov_deg * M_PI / 180.0), aspect = double(p.w) / p.h, rin = kerr::isco(p.a, true);
    struct Px { int i, j; double shift; };
    std::vector<Px> px;
    for (int j = 1; j < p.h; j += 2)
      for (int i = 1; i < p.w; i += 3) {
        const double x = (2.0 * ((i + 0.5) / p.w) - 1.0) * tan_half * aspect, y = (1.0 - 2.0 * ((j + 0.5) / p.h)) * tan_half, nrm = std::sqrt(1 + x * x + y * y);
        kerr::Options ko; ko.atol = 1e-10; ko.rtol = 1e-9;
        const auto t = kerr::trace(p.a, p.dist, p.theta_deg * M_PI / 180.0, 1.0 / nrm, y / nrm, -x / nrm, kerr::Disk{rin, p.rout}, ko);
        if (t.disk_hit && t.disk_r > 7.0 && t.disk_r < 14.0 && std::abs(t.t_disk - tref) > 3.0) px.push_back({i, j, t.t_disk - tref});
      }
    // time sweep: peak of each pixel by a parabolic fit to the logarithm around the maximum
    const int nt = 41;
    const double t0 = 70.0, dt = 2.0;
    auto peaks = [&](bool slow) {
      kcuda::Params q = p; q.slowlight = slow;
      std::vector<std::vector<double>> v(px.size(), std::vector<double>(nt));
      for (int k = 0; k < nt; ++k) {
        q.disk_time = t0 + dt * k;
        kcuda::render(q);
        std::vector<float> h; kcuda::download_hdr(h);
        for (size_t m = 0; m < px.size(); ++m) { const size_t o = 4 * (size_t(px[m].j) * p.w + px[m].i); v[m][k] = std::log(std::max(1e-12, double(h[o + 1]))); }
      }
      std::vector<double> pk;
      for (size_t m = 0; m < px.size(); ++m) {
        int kb = 1; for (int k = 1; k < nt - 1; ++k) if (v[m][k] > v[m][kb]) kb = k;
        const double y0 = v[m][kb - 1], y1 = v[m][kb], y2 = v[m][kb + 1], den = y0 - 2 * y1 + y2;
        pk.push_back(t0 + dt * (kb + (den != 0 ? 0.5 * (y0 - y2) / den : 0.0)));
      }
      return pk;
    };
    const auto pk_slow = peaks(true), pk_fast = peaks(false);
    double worst_slow = 0, worst_fast = 0, min_shift = 1e9;
    for (size_t m = 0; m < px.size(); ++m) {
      worst_slow = std::max(worst_slow, std::abs(pk_slow[m] - (p.flare_t + px[m].shift)));
      worst_fast = std::max(worst_fast, std::abs(pk_fast[m] - p.flare_t));
      min_shift = std::min(min_shift, std::abs(px[m].shift));
    }
    char what[128];
    std::snprintf(what, sizeof what, "flare: per-pixel peak = t_f + t_flight - T_ref (%zu pixels, deviation |t| > 3 M)", px.size());
    check(px.size() >= 6 && worst_slow < 1.0, what, worst_slow, 1.0);
    check(worst_fast < 1.0, "flare without slow light: the peak is at t_f in all pixels", worst_fast, 1.0);
    std::printf("    measured time offset in the pixels: min |t_flight - T_ref| = %.1f M, flare at t_f = %.0f\n", min_shift, p.flare_t);
  }
  // 3. without time dependence (turb = 0, no spot) slow light does not change the image
  {
    kcuda::Params p = c.p;
    p.w = 128; p.h = 72; p.prec = kcuda::Precision::Float; p.tol = 2e-5; p.a = 0.9; p.theta_deg = 75; p.use_sky = false; p.samples = 1; p.hr = 0.06; p.tau = 6.0; p.rout = 16; p.fov_deg = 30;
    kcuda::render(p); std::vector<float> h0; kcuda::download_hdr(h0);
    p.slowlight = true; kcuda::render(p); std::vector<float> h1; kcuda::download_hdr(h1);
    double d = 0, s = 0;
    for (size_t i = 0; i < h0.size(); ++i) { d += std::abs(h0[i] - h1[i]); s += std::abs(h0[i]); }
    check(d / s < 1e-6, "slow light without turbulence or spot: image unchanged", d / s, 1e-6);
  }
  return bad;
}

static int selftest_v08b(const Cli& c) {
  int bad = 0;
  auto check = [&](bool ok, const char* what, double v, double lim) {
    std::printf("  %-66s %.3e (limit %.1e) %s\n", what, v, lim, ok ? "" : "FAILED");
    bad += !ok;
  };
  std::vector<double> xy;
  for (int j = 0; j < 17; ++j) for (int i = 0; i < 31; ++i) xy.insert(xy.end(), {(i - 15) * 0.0243, (j - 8) * 0.0431});
  const size_t n = xy.size() / 2;
  // 1. default basis: bit-for-bit (1, y, -x)/nrm
  {
    kcuda::Params p = c.p; std::vector<double> out;
    kcuda::camera_rays(p, xy, out);
    // the device may contract 1 + x*x + y*y into an FMA (the host does not): equality to 1e-15; the bit-for-bit proof of the kernel is the md5 golden
    // of tools/regress_v07d.sh (ctest), generated before this generalisation
    double worst = 0;
    for (size_t i = 0; i < n; ++i) {
      const double x = xy[2 * i], y = xy[2 * i + 1], nrm = std::sqrt(1.0 + x * x + y * y);
      worst = std::max({worst, std::abs(out[3 * i] - 1.0 / nrm), std::abs(out[3 * i + 1] - y / nrm), std::abs(out[3 * i + 2] + x / nrm)});
    }
    check(worst < GPU_LIM(1e-15, 5e-6), "default basis: rays vs (1, y, -x)/nrm", worst, GPU_LIM(1e-15, 5e-6));
  }
  // 2. rotated basis (yaw 90, pitch 30, roll 20 degrees) vs the host formula n' = -d'/|d'|; |n'| = 1
  {
    flight::Basis b;
    flight::yaw(b, M_PI / 2); flight::pitch(b, 30 * M_PI / 180); flight::roll(b, 20 * M_PI / 180);
    kcuda::Params p = c.p;
    const Vec3* v[3] = {&b.fwd, &b.right, &b.up};
    double* dst[3] = {p.fwd, p.right, p.up};
    for (int k = 0; k < 3; ++k) { dst[k][0] = v[k]->x; dst[k][1] = v[k]->y; dst[k][2] = v[k]->z; }
    std::vector<double> out;
    kcuda::camera_rays(p, xy, out);
    double worst = 0, nerr = 0;
    for (size_t i = 0; i < n; ++i) {
      const Vec3 d = b.fwd + xy[2 * i] * b.right + xy[2 * i + 1] * b.up;
      const Vec3 ref = (-1.0 / norm(d)) * d;
      const Vec3 g{out[3 * i], out[3 * i + 1], out[3 * i + 2]};
      worst = std::max(worst, norm(g - ref)); nerr = std::max(nerr, std::abs(norm(g) - 1.0));
    }
    check(worst < GPU_LIM(1e-14, 5e-6) && nerr < GPU_LIM(1e-14, 5e-6), "rotated basis (yaw 90, pitch 30, roll 20): GPU vs host", std::max(worst, nerr), GPU_LIM(1e-14, 5e-6));
    const double ortho = std::max({std::abs(dot(b.fwd, b.right)), std::abs(dot(b.fwd, b.up)), std::abs(dot(b.right, b.up)), std::abs(norm(b.fwd) - 1.0)});
    check(ortho < 1e-15, "yaw/pitch/roll rotations preserve orthonormality", ortho, 1e-15);
    // yaw 90 degrees: the central ray now comes from the direction +right/-... : n'(0,0) = -fwd
    const double cx = out[3 * (8 * 31 + 15)], cy = out[3 * (8 * 31 + 15) + 1], cz = out[3 * (8 * 31 + 15) + 2];
    const Vec3 center = -1.0 * b.fwd;
    check(norm(Vec3{cx, cy, cz} - center) < GPU_LIM(1e-14, 5e-6), "central ray = -fwd", norm(Vec3{cx, cy, cz} - center), GPU_LIM(1e-14, 5e-6));
  }
  // 3a. flight controls (host): thruster, brake, look, capture and reset
  {
    flight::Flight f(0.9, 30.0, 80.0, 0.0, flight::Start::Zamo);
    f.timescale = 5.0;
    flight::Controls fw; fw.fwd = 1;
    for (int i = 0; i < 120; ++i) f.step(1.0 / 60, fw, false);  // 2 s of real time = 10 M at 0.02 c/M
    const auto s1 = f.state();
    check(s1.beta.x < -0.15 && std::abs(s1.beta.y) < 1e-3 && std::abs(s1.beta.z) < 1e-3, "W: forward thruster (-e_r) accelerates ~0.02 c/M x 10 M", -s1.beta.x, 0.15);
    flight::Controls br; br.brake = true;
    double bmax_after = 0;
    for (int i = 0; i < 600; ++i) { f.step(1.0 / 60, br, false); }
    bmax_after = norm(f.state().beta);
    check(bmax_after < 0.01, "Ctrl: the brake cancels the velocity relative to the ZAMO (without reversing)", bmax_after, 0.01);
    {  // inertial ship: the camera keeps its direction in space, so after moving along phi it no longer points at the hole; the default basis turns with the position
      flight::Flight o(0.9, 30.0, 80.0, 0.0, flight::Start::Orbit), q(0.9, 30.0, 80.0, 0.0, flight::Start::Orbit);
      o.inertial = true; o.timescale = q.timescale = 5.0;
      for (int i = 0; i < 300; ++i) { o.step(1.0 / 60, flight::Controls{}, false); q.step(1.0 / 60, flight::Controls{}, false); }
      const auto& bo = o.basis(); const auto& bq = q.basis();
      check(norm(bq.fwd - Vec3{-1, 0, 0}) < 1e-12 && norm(bo.fwd - Vec3{-1, 0, 0}) > 0.05, "inertial ship: fwd leaves -e_r while orbiting (tracking basis: it stays)", norm(bo.fwd - Vec3{-1, 0, 0}), 0.05);
      check(std::abs(norm(bo.fwd) - 1) < 1e-12 && std::abs(dot(bo.fwd, bo.right)) < 1e-12 && std::abs(dot(bo.fwd, bo.up)) < 1e-12 && std::abs(dot(bo.right, bo.up)) < 1e-12, "inertial ship: the basis stays orthonormal", std::abs(dot(bo.fwd, bo.right)), 1e-12);
      o.face_hole();
      check(norm(o.basis().fwd - Vec3{-1, 0, 0}) < 1e-15, "face_hole(): fwd = -e_r again", 0.0, 1e-15);
    }
    {  // orbit assist: orbital controls and the autopilot
      flight::Flight oc(0.9, 30.0, 90.0, 0.0, flight::Start::Orbit); oc.timescale = 5.0; oc.orbital_controls = true;
      const double v0 = norm(oc.state().beta);
      flight::Controls w; w.fwd = 1;
      for (int i = 0; i < 60; ++i) oc.step(1.0 / 60, w, false);
      check(norm(oc.state().beta) > v0 + 0.05, "orbital controls: W speeds up along the orbit (prograde)", norm(oc.state().beta) - v0, 0.05);
      flight::Flight ap(0.9, 30.0, 90.0, 0.0, flight::Start::Orbit); ap.timescale = 5.0;
      ap.go_to(12.0);
      int n = 0; for (; n < 60 * 120 && ap.assist != flight::Flight::Assist::Off; ++n) ap.step(1.0 / 60, flight::Controls{}, false);
      double rmin = 1e9, rmax = 0; for (int i = 0; i < 60 * 30; ++i) { ap.step(1.0 / 60, flight::Controls{}, false); rmin = std::min(rmin, ap.state().r); rmax = std::max(rmax, ap.state().r); }
      check(ap.assist == flight::Flight::Assist::Off && std::abs(ap.state().r - 12.0) < 0.5, "autopilot: go_to(12) from a circular orbit at 30 ends near r = 12", std::abs(ap.state().r - 12.0), 0.5);
      check(rmax - rmin < 0.1 && !ap.captured(), "autopilot: the final orbit is circular (30 s of coasting, r varies < 0.1 M)", rmax - rmin, 0.1);
      flight::Flight ck(0.9, 30.0, 90.0, 0.0, flight::Start::Orbit); ck.go_to(12.0); ck.step(1.0 / 60, w, false);
      check(ck.assist == flight::Flight::Assist::Off, "a key press cancels the autopilot", 0.0, 0.5);
    }
    flight::Basis b0 = f.basis();
    f.look(M_PI / 2, 0, 0);
    check(norm(f.basis().fwd - b0.right) < 1e-12, "look: a 90-degree yaw puts fwd on the old right", norm(f.basis().fwd - b0.right), 1e-12);
    // capture: fall from r = 2.6 at rest
    flight::Flight g(0.9, 2.6, 85.0, 0.0, flight::Start::Zamo);
    g.timescale = 5.0;
    for (int i = 0; i < 600 && !g.captured(); ++i) g.step(1.0 / 60, flight::Controls{}, false);
    const bool cap = g.captured();
    const double r_stop = g.state().r;
    g.step(1.0 / 60, flight::Controls{}, false);  // paused: nothing changes
    check(cap && g.state().r == r_stop, "horizon: captured() and the simulation stops (Backspace resets)", cap ? 0.0 : 1.0, 0.5);
    g.reset();
    check(!g.captured() && std::abs(g.state().r - 2.6) < 1e-12 && g.state().tau == 0.0, "Backspace: reset restores the initial state", std::abs(g.state().r - 2.6), 1e-12);
  }
  // 3. scripted flight (clip): 900 frames at 60 fps, timescale 8.5: constants conserved between burns, never NaN, never captured;
  //    and the kernel never produces non-finite values along the flight
  {
    flight::Flight fl(0.9, 30.0, 80.0, 0.0, flight::Start::Orbit);
    fl.timescale = 8.5;
    kcuda::Params p = c.p; p.w = 96; p.h = 54; p.a = 0.9; p.prec = kcuda::Precision::Float; p.tol = 2e-5; p.samples = 1;
    p.nodisk = false;
    bool nan_seen = false, kernel_bad = false;
    double rmin = 1e9, dE = 0, dL = 0, dQ = 0;
    pilot::Consts c0 = fl.pilot().consts(), c1{};
    { const auto s0 = fl.state(); const auto z = pilot::zamo(0.9, s0.r, s0.theta); const double g0 = 1.0 / std::sqrt(1.0 - dot(s0.beta, s0.beta)); c0.E = g0 * (z.alpha + z.omega * z.varpi * s0.beta.z); c0.L = g0 * z.varpi * s0.beta.z; }
    bool have1 = false;
    const auto& scr = flight::flight_script();
    for (int i = 0; i < 900; ++i) {
      const double tau = fl.state().tau;
      if (i > 0) fl.step_accel(1.0 / 60.0, flight::script_accel(tau));
      const auto s = fl.state();
      nan_seen |= !std::isfinite(s.r) || !std::isfinite(s.theta) || !std::isfinite(s.phi) || !std::isfinite(norm(s.beta));
      rmin = std::min(rmin, s.r);
      // coasting (between burns): the constants do not change
      const bool coast_a = s.tau > 0.1 && s.tau < scr[0].t0 - 0.2;           // before the brake
      const bool coast_b = s.tau > scr[1].t1 + 0.3 && s.tau < scr[2].t0 - 0.3;  // free fall
      if (coast_a || coast_b) {
        auto cc = fl.pilot().consts();
        {  // E and L recomputed from the STATE (r, theta, beta), not just the stored constants: they test the integration
          const auto z = pilot::zamo(0.9, s.r, s.theta);
          const double g = 1.0 / std::sqrt(1.0 - dot(s.beta, s.beta));
          cc.E = g * (z.alpha + z.omega * z.varpi * s.beta.z);
          cc.L = g * z.varpi * s.beta.z;
        }
        if (!have1) { c1 = cc; have1 = true; }
        if (coast_b && have1 && s.tau < scr[1].t1 + 0.6) c1 = cc;  // free-fall reference = 1st sample after the burn
        if (coast_a) { dE = std::max(dE, std::abs(cc.E - c0.E)); dL = std::max(dL, std::abs(cc.L - c0.L)); dQ = std::max(dQ, std::abs(cc.Q - c0.Q)); }
        else { dE = std::max(dE, std::abs(cc.E - c1.E)); dL = std::max(dL, std::abs(cc.L - c1.L)); dQ = std::max(dQ, std::abs(cc.Q - c1.Q)); }
      }
      if (i % 3 == 0) {  // 300 frames rendered
        fill_flight_params(p, fl);
        kcuda::render(p);
        kernel_bad |= !kcuda::accum_finite();
      }
    }
    check(!nan_seen && !fl.captured(), "scripted flight (900 frames): no NaN and no capture", nan_seen ? 1.0 : 0.0, 0.5);
    check(rmin > kerr::horizon(0.9) + 2.0 && rmin < 5.0, "clip periastron at r ~ 4.4 (above the horizon)", rmin, 5.0);
    check(dE < 1e-7 && dL < 1e-6 && dQ < 1e-6, "E, L (from the state) and Q conserved between burns (max |dE|,|dL|,|dQ|)", std::max({dE, dL, dQ}), 1e-6);
    check(!kernel_bad, "kernel: accumulator finite throughout the flight (300 frames rendered)", kernel_bad ? 1.0 : 0.0, 0.5);
  }
  return bad;
}

// v0.8c: OptiX denoiser. Without OptiX (stub) the option must fail with a clear message; with OptiX a synthetic image with known noise
// must end up with a smaller error and the pipeline (HDR average -> denoiser -> bloom -> tone mapping) must run.
// GRMHD playback with time interpolation (v4.0): snapshots idx and idx+1 are resident; playing forward costs one swap and ONE load per snapshot (the other texture set is reused).
struct BlendState { int idx0 = -1, idx1 = -1; bool active = false; };
static bool blend_step(BlendState& bs, const std::string& dir, int idx, double tau, std::string& err, bool prefetch = true) {
  char pa[1024], pb[1024];
  std::snprintf(pa, sizeof pa, "%s/mad_%05d.bgm", dir.c_str(), idx); std::snprintf(pb, sizeof pb, "%s/mad_%05d.bgm", dir.c_str(), idx + 1);
  if (bs.idx0 == idx - 1 && bs.idx1 == idx && kcuda::grmhd_has_next()) { kcuda::grmhd_advance(); bs.idx0 = idx; bs.idx1 = -1; }
  else if (bs.idx0 == idx - 2 && kcuda::grmhd_loaded() && kcuda::grmhd_adopt_prefetch(pa)) { bs.idx0 = idx; bs.idx1 = -1; }  // O5c: a jump of two: the prefetched snapshot rotates in as the first
  else if (bs.idx0 != idx || !kcuda::grmhd_loaded()) { if (!kcuda::grmhd_load(pa, err)) { bs.idx0 = bs.idx1 = -1; return false; } bs.idx0 = idx; bs.idx1 = -1; }
  if (bs.idx1 != idx + 1) { if (!kcuda::grmhd_load_next(pb, err)) { bs.idx1 = -1; return false; } bs.idx1 = idx + 1; }
  kcuda::grmhd_set_blend(tau, 2.0); bs.active = true;
  char pc[1024]; std::snprintf(pc, sizeof pc, "%s/mad_%05d.bgm", dir.c_str(), idx + 2);
  if (prefetch && std::filesystem::exists(pc)) kcuda::grmhd_prefetch(pc);  // the NEXT swap will only need the upload
  return true;
}

// v4.0: the playback sequence of the UI (blend_step) on real dumps: at tau = 0 the interpolated image equals the static snapshot idx, at tau = 1 it equals idx + 1,
// the swap path (idx -> idx + 1) gives the same image as loading from disk, and the middle differs from both. Needs mad_%05d.bgm for idx0, idx0 + 1, idx0 + 2 in `dir`.
static int selftest_blend(const Cli& c, const std::string& dir, int idx0 = 100) {
  int bad = 0;
  auto check = [&](bool ok, const char* what) { std::printf("  %-78s %s\n", what, ok ? "" : "FAILED"); bad += !ok; };
  kcuda::Params p = c.p; p.w = 160; p.h = 90; p.samples = 1; p.prec = kcuda::Precision::Float; p.tol = 2e-5; p.use_sky = false; p.model = 2; p.dist = 150; p.fov_deg = 16; p.theta_deg = 17;
  p.mbh = 6.5e9; p.nu_ghz = 230; p.tb_lo = 8.5; p.tb_hi = 11; p.electrons = 1; p.rhigh = 20; p.munit = 7.361e24; p.emission = 1; p.nodisk = false;
  std::string err; char pa[1024];
  std::snprintf(pa, sizeof pa, "%s/mad_%05d.bgm", dir.c_str(), idx0);
  if (!kcuda::grmhd_load(pa, err)) { std::printf("  (skipped: %s)\n", err.c_str()); return 0; }
  p.a = kcuda::grmhd_spin();
  auto img = [&]() { kcuda::render(p); std::vector<uint8_t> v; kcuda::download_rgb(v); return v; };
  auto stat = [&](int idx) { std::snprintf(pa, sizeof pa, "%s/mad_%05d.bgm", dir.c_str(), idx); kcuda::grmhd_set_blend(-1.0, 2.0); kcuda::grmhd_load(pa, err); return img(); };
  const auto s0 = stat(idx0), s1 = stat(idx0 + 1), s2 = stat(idx0 + 2);
  BlendState bs;
  check(blend_step(bs, dir, idx0, 0.0, err), "blend_step(idx, tau = 0) loads two snapshots"); const auto b00 = img();
  check(b00 == s0, "tau = 0 reproduces the static snapshot idx");
  blend_step(bs, dir, idx0, 1.0, err); const auto b01 = img();
  check(b01 == s1, "tau = 1 reproduces the static snapshot idx + 1");
  blend_step(bs, dir, idx0, 0.5, err); const auto bm = img();
  check(bm != s0 && bm != s1, "tau = 0.5 differs from both snapshots");
  blend_step(bs, dir, idx0 + 1, 0.0, err);  // the swap path: idx + 1 was resident as slot 1
  check(bs.idx0 == idx0 + 1 && bs.idx1 == idx0 + 2, "playing forward keeps (idx + 1, idx + 2) resident"); const auto sw = img();
  check(sw == s1, "after the swap, tau = 0 reproduces the static snapshot idx + 1 (no stale texture)");
  blend_step(bs, dir, idx0 + 1, 1.0, err);
  check(img() == s2, "after the swap, tau = 1 reproduces the static snapshot idx + 2");
  {  // O5c: a jump of two snapshots between frames (the prefetched idx + 2 becomes the first); needs idx0 + 3 as the second
    char p3[1024]; std::snprintf(p3, sizeof p3, "%s/mad_%05d.bgm", dir.c_str(), idx0 + 3);
    if (std::filesystem::exists(p3)) {
      BlendState bj; blend_step(bj, dir, idx0, 0.3, err);  // prefetches idx0 + 2
      blend_step(bj, dir, idx0 + 2, 0.0, err);
      check(bj.idx0 == idx0 + 2 && bj.idx1 == idx0 + 3, "a jump of two keeps (idx + 2, idx + 3) resident");
      check(img() == s2, "after a jump of two, tau = 0 reproduces the static snapshot idx + 2 (no stale texture)");
      blend_step(bj, dir, idx0 + 2, 1.0, err);
      const auto s3 = stat(idx0 + 3);
      blend_step(bj, dir, idx0 + 2, 1.0, err);
      check(img() == s3, "after a jump of two, tau = 1 reproduces the static snapshot idx + 3");
    } else std::printf("  (jump-of-two check skipped: no mad_%05d.bgm)\n", idx0 + 3);
  }
  return bad;
}


// O5: the playback loop of the UI without a window. Every simulated frame (1/fps s) the dump clock advances by rate/fps; a new snapshot is needed whenever the
// integer part changes, exactly as in the UI (play_acc, blend_idx, blend_tau). Per frame: blend_step (swap + load of the next snapshot + prefetch) and the render.
// Prints the distribution of the two parts and of the frames that needed a snapshot, so the cost of playback (as opposed to a static frame) is a number.
static int bench_playback(const Cli& c) {
  kcuda::Params p = c.p; p.samples = 1; p.prec = kcuda::Precision::Float; p.tol = 2e-5; p.use_sky = false; p.model = 2; p.dist = 150; p.fov_deg = 16; p.theta_deg = 17;
  p.mbh = 6.5e9; p.nu_ghz = 230; p.tb_lo = 8.5; p.tb_hi = 11; p.electrons = 1; p.rhigh = 20; p.munit = 7.361e24; p.emission = 1; p.nodisk = false;
  std::string err; char pa[1024];
  std::snprintf(pa, sizeof pa, "%s/mad_%05d.bgm", c.bench_playback.c_str(), c.play_first);
  if (!kcuda::grmhd_load(pa, err)) { std::fprintf(stderr, "bench-playback: %s\n", err.c_str()); return 1; }
  p.a = kcuda::grmhd_spin();
  using clk = std::chrono::steady_clock;
  auto ms = [](clk::time_point a, clk::time_point b) { return 1000.0 * std::chrono::duration<double>(b - a).count(); };
  BlendState bs; double acc = 0; int idx = c.play_first;
  std::vector<double> t_step, t_rend, t_frame, t_step_new; int swaps = 0;
  for (int f = 0; f < c.play_frames; ++f) {
    acc += c.play_rate / c.play_fps; bool newsnap = false;
    while (acc >= 1.0) { acc -= 1.0; ++idx; newsnap = true; }
    const auto a0 = clk::now();
    if (!blend_step(bs, c.bench_playback, idx, acc, err, !c.play_nopf)) { std::fprintf(stderr, "bench-playback: %s\n", err.c_str()); return 1; }
    const auto a1 = clk::now();
    kcuda::render(p); (void)kcuda::last_timing();  // last_timing reads the CUDA events, so the frame is finished here
    const auto a2 = clk::now();
    if (f == 0) continue;  // warm-up (first launch, JIT of the sampler, cold caches)
    t_step.push_back(ms(a0, a1)); t_rend.push_back(ms(a1, a2)); t_frame.push_back(ms(a0, a2));
    if (newsnap) { t_step_new.push_back(ms(a0, a1)); ++swaps; }
  }
  auto q = [](std::vector<double> v, double pc) { if (v.empty()) return 0.0; std::sort(v.begin(), v.end()); return v[std::min(v.size() - 1, size_t(pc * double(v.size())))]; };
  auto mean = [](const std::vector<double>& v) { double s = 0; for (double x : v) s += x; return v.empty() ? 0.0 : s / double(v.size()); };
  std::printf("playback bench: %dx%d float, %.1f dumps/s at %.0f fps (%.3f dumps/frame), %d frames, %d snapshot changes, prefetch %s\n", p.w, p.h, c.play_rate, c.play_fps, c.play_rate / c.play_fps,
              c.play_frames, swaps, c.play_nopf ? "OFF" : "on");
  std::printf("  %-34s mean %7.2f  p50 %7.2f  p95 %7.2f  max %7.2f ms\n", "blend_step (all frames)", mean(t_step), q(t_step, .5), q(t_step, .95), q(t_step, 1.0));
  std::printf("  %-34s mean %7.2f  p50 %7.2f  p95 %7.2f  max %7.2f ms\n", "blend_step (frames with a new dump)", mean(t_step_new), q(t_step_new, .5), q(t_step_new, .95), q(t_step_new, 1.0));
  std::printf("  %-34s mean %7.2f  p50 %7.2f  p95 %7.2f  max %7.2f ms\n", "render", mean(t_rend), q(t_rend, .5), q(t_rend, .95), q(t_rend, 1.0));
  std::printf("  %-34s mean %7.2f  p50 %7.2f  p95 %7.2f  max %7.2f ms  (%.1f fps mean)\n", "frame (step + render)", mean(t_frame), q(t_frame, .5), q(t_frame, .95), q(t_frame, 1.0), 1000.0 / std::max(1e-9, mean(t_frame)));
  return 0;
}

// v4.0 Interstellar preset (uniform disk temperature, no frequency shift, smooth disk): two oracles that follow from the definition, no reference image needed.
//  (1) with g = 1 and a uniform T every ray that reaches the disk returns the SAME intensity (the order of the image, the radius and the azimuth do not matter): max/min of the nonzero HDR pixels = 1;
//  (2) with g = 1 and a = 0 the image is left/right symmetric (without the Doppler shift nothing distinguishes the approaching side).
static int selftest_preset(const Cli& c) {
  int bad = 0;
  auto check = [&](bool ok, const char* what, double v, double lim) { std::printf("  %-72s %.3e (limit %.1e) %s\n", what, v, lim, ok ? "" : "FAILED"); bad += !ok; };
  kcuda::Params p = c.p; p.w = 256; p.h = 144; p.samples = 1; p.use_sky = false; p.prec = kcuda::Precision::Double; p.tol = 1e-8;
  kcuda::apply_preset_interstellar(p);
  p.edge_soft = 0; p.edge_noise = 0; p.uniform_disk = true; p.tpeak = 4500.0; p.nt = false; p.smooth_disk = true; p.tex_amp = 0.0; p.exposure = 0.9;  // the test is about the documented flat disk (the paper's choices), not the film look of the preset
  p.bloom = 0; p.glare = 0; p.grain = 0; p.vignette = 0; p.chroma = 0;
  auto hdr_lum = [&](const kcuda::Params& q) { kcuda::render(q); std::vector<float> h; kcuda::download_hdr(h); std::vector<double> L(h.size() / 4); for (size_t i = 0; i < L.size(); ++i) L[i] = 0.2126 * h[4 * i] + 0.7152 * h[4 * i + 1] + 0.0722 * h[4 * i + 2]; return L; };
  p.a = 0.6; p.theta_deg = 60; p.dist = 40; p.fov_deg = 40;  // a = 0.6: the lensed orders must also have the same intensity
  const auto L = hdr_lum(p);
  double mn = 1e300, mx = 0; size_t n = 0;
  for (double v : L) if (v > 1e-9) { mn = std::min(mn, v); mx = std::max(mx, v); ++n; }
  check(n > 1000, "the disk covers pixels (all orders)", double(n), 1000);
  check(mx / mn - 1.0 < 1e-5, "uniform T, g = 1: max/min of the nonzero pixels - 1", mx / mn - 1.0, 1e-5);
  p.a = 0.0; p.theta_deg = 80;
  const auto S = hdr_lum(p);
  double worst = 0, ref = 0;
  for (int y = 0; y < p.h; ++y) for (int x = 0; x < p.w; ++x) { const double a = S[size_t(y) * p.w + x], b = S[size_t(y) * p.w + (p.w - 1 - x)]; worst = std::max(worst, std::fabs(a - b)); ref = std::max(ref, a); }
  check(worst < 1e-6 * std::max(ref, 1.0), "a = 0, g = 1: left/right symmetry (max |I(x) - I(-x)| / max I)", worst / std::max(ref, 1e-30), 1e-6);
  return bad;
}

// v4.0 parametric RIAF: the emitter against the formulas that define the model (density profile, Theta_e profile, B from the plasma beta, emission energy of circular
// orbits at a = 0) and float against double. Points on the equator and above it, several radii, two spins.
// E1 spherical inflow against Narayan, Johnson & Gammie 2019 (ApJL 885 L33): Schwarzschild, P = 1/[(1-2/r)^1/2 4 pi r^4], j = P/4pi, bolometric I = int g^4 j ds.
//  - b = 0, gas at rest: I = int (1-2/r) / (16 pi^2 r^4) dr = 1/(1536 pi^2) = 6.596e-5 (paper: 6.60e-5); free fall (g = 1 - sqrt(2/r)): 4.157e-6 (paper: 4.16e-6)
//    (references here by host quadrature with the same cut r_out and the camera factor (1 - 2/D)^-2 of a static camera at finite D)
//  - the shadow edge of free-falling gas (the jump of I(b)) is at the critical curve b = sqrt(27) for every inner cut r_in from 2 to 6 (paper, Fig. 5).
//    Tested as the position of the steepest rise of I(b); with r_in = 2 it is also a (logarithmic) peak, with r_in = 6 there is no gas near r = 3 and no peak
//  - gas at rest: luminosity at infinity 4 pi int I 2 pi b db = 19/60 (paper)
static int selftest_spherical(const Cli& c) {
  int bad = 0;
  auto check = [&](bool ok, const char* what, double v, double lim) { std::printf("  %-72s %.3e (limit %.1e) %s\n", what, v, lim, ok ? "" : "FAILED"); bad += !ok; };
  const double D = 1e4, rout = 5000.0;
  kcuda::Params p = c.p; p.model = 4; p.use_sky = false; p.a = 0.0; p.dist = D; p.theta_deg = 90; p.sph_narayan = true; p.sph_rin = 0; p.sph_rout = rout;
  p.prec = kcuda::Precision::Double; p.tol = 1e-9; p.max_steps = 200000; p.vol_sub = 8;
  // host reference: r = 2 + s^2 removes the (1 - 2/r)^-1/2 singularity; composite Simpson in s
  auto ref_b0 = [&](bool infall) {
    const int n = 400000; const double smax = std::sqrt(rout - 2.0), h = smax / n;
    auto f = [&](double s) {
      const double r = 2.0 + s * s, g = infall ? 1.0 - std::sqrt(2.0 / r) : std::sqrt(1.0 - 2.0 / r);
      // g^4 j ds, ds = dr/g, j = 1/(16 pi^2 r^4 sqrt(1-2/r)), dr = 2 s ds, sqrt(1-2/r) = s/sqrt(r)
      return g * g * g * 2.0 * std::sqrt(r) / (16.0 * M_PI * M_PI * r * r * r * r);
    };
    double acc = f(0) + f(smax);
    for (int i = 1; i < n; ++i) acc += (i % 2 ? 4.0 : 2.0) * f(i * h);
    return acc * h / 3.0 / ((1.0 - 2.0 / D) * (1.0 - 2.0 / D));  // static camera at D: (E_loc)^4 = (1 - 2/D)^-2
  };
  // ray with impact parameter b on the equator: L = D sin(alpha)/sqrt(1-2/D), Q = 0
  auto ray = [&](double b, std::vector<double>& rays) { const double sa = b * std::sqrt(1.0 - 2.0 / D) / D; rays.insert(rays.end(), {std::sqrt(1.0 - sa * sa), 0.0, sa}); };
  for (int flow : {1, 0}) {
    p.sph_flow = flow;
    for (auto pr : {kcuda::Precision::Double, kcuda::Precision::Float}) {
      kcuda::Params q = p; q.prec = pr; if (pr == kcuda::Precision::Float) q.tol = 2e-5;
      std::vector<double> rays, I; ray(0.0, rays);
      kcuda::radio_intensity_batch(q, rays, I);
      const double ref = ref_b0(flow == 0), err = std::fabs(I[0] / ref - 1.0);
      char buf[160]; std::snprintf(buf, sizeof buf, "b = 0, %s, %s: I = %.5e vs reference %.5e (relative)", flow ? "gas at rest" : "free fall", pr == kcuda::Precision::Double ? "double" : "float", I[0], ref);
      check(err < (pr == kcuda::Precision::Double ? 1e-4 : 2e-3), buf, err, pr == kcuda::Precision::Double ? 1e-4 : 2e-3);
    }
  }
  check(std::fabs(ref_b0(false) * (1.0 - 2.0 / D) * (1.0 - 2.0 / D) * 1536.0 * M_PI * M_PI - 1.0) < 1e-6, "host reference, gas at rest: 1536 pi^2 I(0) - 1 (closed form, cut at r_out)",
        std::fabs(ref_b0(false) * (1.0 - 2.0 / D) * (1.0 - 2.0 / D) * 1536.0 * M_PI * M_PI - 1.0), 1e-6);
  // critical curve: steepest rise of I(b) (shadow edge) for free fall, r_in = 2 and 6
  const double bc = std::sqrt(27.0);
  for (double rin : {2.0, 6.0}) {
    kcuda::Params q = p; q.sph_flow = 0; q.sph_rin = rin;
    std::vector<double> rays, I, bs;
    for (double b = 4.0; b <= 7.0 + 1e-9; b += 0.005) { bs.push_back(b); ray(b, rays); }
    kcuda::radio_intensity_batch(q, rays, I);
    size_t k = 1;
    for (size_t i = 1; i < I.size(); ++i) if (I[i] - I[i - 1] > I[k] - I[k - 1]) k = i;
    const double edge = 0.5 * (bs[k] + bs[k - 1]);
    char buf[160]; std::snprintf(buf, sizeof buf, "free fall, r_in = %.0f: shadow edge (steepest rise of I(b)) at b = %.4f vs sqrt(27) = %.4f (|db|)", rin, edge, bc);
    check(std::fabs(edge - bc) < 0.005, buf, std::fabs(edge - bc), 0.005);
  }
  // luminosity at infinity of the gas at rest: 4 pi int_0^B I 2 pi b db + Newtonian tail pi/(4B) (I ~ 1/(32 pi b^3) at large b)
  {
    kcuda::Params q = p; q.sph_flow = 1;
    std::vector<double> rays, I, bs;
    for (double b = 0.0; b < 4.5; b += 0.01) bs.push_back(b);
    for (double b = 4.5; b < 6.0; b += 0.0005) bs.push_back(b);
    for (double b = 6.0; b < 20.0; b += 0.01) bs.push_back(b);
    for (double b = 20.0; b <= 400.0; b *= 1.002) bs.push_back(b);
    for (double b : bs) ray(b, rays);
    kcuda::radio_intensity_batch(q, rays, I);
    const double cam = (1.0 - 2.0 / D) * (1.0 - 2.0 / D);  // back to infinity
    double L = 0;
    for (size_t i = 1; i < bs.size(); ++i) L += 0.5 * (I[i] * bs[i] + I[i - 1] * bs[i - 1]) * (bs[i] - bs[i - 1]);
    L = 8.0 * M_PI * M_PI * L * cam + M_PI / (4.0 * bs.back());
    char buf[160]; std::snprintf(buf, sizeof buf, "gas at rest: luminosity at infinity %.5f vs 19/60 = %.5f (relative)", L, 19.0 / 60.0);
    check(std::fabs(L / (19.0 / 60.0) - 1.0) < 5e-3, buf, std::fabs(L / (19.0 / 60.0) - 1.0), 5e-3);
  }
  // Kerr a = 0.9, r^-4, free fall: finite and positive everywhere (to the horizon), float vs double
  {
    kcuda::Params q = c.p; q.model = 4; q.use_sky = false; q.a = 0.9; q.dist = 100; q.theta_deg = 60; q.sph_narayan = false; q.sph_alpha = 4; q.sph_rin = 0; q.sph_rout = 200; q.max_steps = 200000; q.vol_sub = 8;
    std::vector<double> rays, Id, If;
    for (int j = 0; j < 41; ++j) for (int i = 0; i < 41; ++i) { const double x = (i - 20) * 0.006, y = (j - 20) * 0.006, n = std::sqrt(1 + x * x + y * y); rays.insert(rays.end(), {1.0 / n, y / n, -x / n}); }
    q.prec = kcuda::Precision::Double; q.tol = 1e-9; kcuda::radio_intensity_batch(q, rays, Id);
    q.prec = kcuda::Precision::Float; q.tol = 2e-5; kcuda::radio_intensity_batch(q, rays, If);
    int badv = 0; double worst = 0;
    for (size_t i = 0; i < Id.size(); ++i) { if (!(std::isfinite(Id[i]) && Id[i] > 0 && std::isfinite(If[i]) && If[i] > 0)) ++badv; else worst = std::max(worst, std::fabs(If[i] / Id[i] - 1.0)); }
    check(badv == 0, "Kerr a = 0.9 free fall: rays with a non-finite or non-positive intensity (1681)", double(badv), 0.0);
    check(worst < 5e-3, "Kerr a = 0.9 free fall: float vs double intensity (max relative)", worst, 5e-3);
  }
  return bad;
}

// E3: the sigma cut of the GRMHD emission (sigma = b^2/rho; EHT M87 Papers V/VIII: 1). Loads a MAD dump itself (BHS_GRMHD_TEST, else the Illinois MAD a = 0):
// a test must not rely on whichever dump an earlier test left on the GPU (the synthetic torus has sigma <= 1 everywhere and made the cut look like a no-op).
static int selftest_sigma_cut(const Cli& c) {
  int bad = 0;
  auto check = [&](bool ok, const char* what, double v, double lim) { std::printf("  %-72s %.3e (limit %.1e) %s\n", what, v, lim, ok ? "" : "FAILED"); bad += !ok; };
  const char* env = std::getenv("BHS_GRMHD_TEST");
  const std::string path = env ? env : bhs_data("/bgm/MAD_a0_5500.bgm");
  std::string err;
  if (!kcuda::grmhd_load(path, err)) { std::printf("  (skipped: %s)\n", err.c_str()); return 0; }
  kcuda::Params p = c.p;
  p.model = 2; p.a = kcuda::grmhd_spin(); p.prec = kcuda::Precision::Float; p.tol = 2e-5; p.mbh = 6.5e9; p.nu_ghz = 230.0; p.use_sky = false; p.dist = 150; p.theta_deg = 17; p.fov_deg = 16;
  const double tan_half = std::tan(0.5 * p.fov_deg * M_PI / 180.0);
  std::vector<double> rays;
  for (int j = 0; j < 48; ++j) for (int i = 0; i < 48; ++i) {
    const double x = (2.0 * (i + 0.5) / 48 - 1) * tan_half, y = (1 - 2.0 * (j + 0.5) / 48) * tan_half, n = std::sqrt(1 + x * x + y * y);
    rays.insert(rays.end(), {1.0 / n, y / n, -x / n});
  }
  auto total = [&](double cut) { kcuda::Params q = p; q.grmhd_sigma_cut = cut; std::vector<double> I; kcuda::radio_intensity_batch(q, rays, I); double s = 0; for (double v : I) s += v; return s; };
  const double off = total(0.0), huge = total(1e30), c25 = total(25.0), c10 = total(10.0), c1 = total(1.0);
  check(huge == off, "cut 1e30 == no cut (bit-identical total)", std::fabs(huge - off), 0.0);
  check(c1 > 0.0 && c1 <= c10 && c10 <= c25 && c25 <= off, "0 < I(cut 1) <= I(cut 10) <= I(cut 25) <= I(no cut)", c1 / off, 1.0);
  check(c1 < off, "the cut removes some emission of a MAD (sigma > 1 in its funnel)", 1.0 - c1 / off, 0.0);
  std::printf("    flux fraction removed: cut 25 %.3e, cut 10 %.3e, cut 1 %.3e (theta = 17 deg, 48x48 rays over 16 deg)\n", 1.0 - c25 / off, 1.0 - c10 / off, 1.0 - c1 / off);
  return bad;
}

// E2 dual-cone jet walls (Papoutsis, Bauboeck, Chang & Gammie 2023). Oracles from the geometry and the paper:
//  1. a = 0, observer inside the cone (i = 20 deg): the thin ring sits on the critical curve b = sqrt(27) in every image direction
//     (rays with b = D sin(psi)/sqrt(1 - 2/D) from a static camera at D = 1e4; peak of I(b) along 4 directions)
//  2. a = 0, i = 80 deg: left/right mirror symmetry of the image
//  3. observer outside the cone (i = 80 deg): the jet centreline (midpoint of the two wall ridges at 12 M above the hole) does not depend on the spin (paper)
//  4. float vs double, finite and non-negative
static int selftest_cones(const Cli& c) {
  int bad = 0;
  auto check = [&](bool ok, const char* what, double v, double lim) { std::printf("  %-72s %.3e (limit %.1e) %s\n", what, v, lim, ok ? "" : "FAILED"); bad += !ok; };
  kcuda::Params p = c.p; p.model = 5; p.use_sky = false; p.cone_theta_deg = 30; p.cone_w = 1.0 / 128.0; p.cone_alpha = 5; p.cone_rout = 60; p.max_steps = 400000; p.vol_sub = 8;
  p.prec = kcuda::Precision::Double; p.tol = 1e-9;
  const double D = 1e4;
  // 1. ring radius
  {
    kcuda::Params q = p; q.a = 0.0; q.dist = D; q.theta_deg = 20;
    double worst = 0;
    for (int dir = 0; dir < 4; ++dir) {
      const double ph = dir * M_PI / 2.0;
      std::vector<double> rays, I, bs;
      for (double b = 4.8; b <= 5.6 + 1e-9; b += 0.002) {
        const double s = b * std::sqrt(1.0 - 2.0 / D) / D;
        bs.push_back(b); rays.insert(rays.end(), {std::sqrt(1.0 - s * s), s * std::cos(ph), s * std::sin(ph)});
      }
      kcuda::radio_intensity_batch(q, rays, I);
      const size_t k = size_t(std::max_element(I.begin(), I.end()) - I.begin());
      worst = std::max(worst, std::fabs(bs[k] - std::sqrt(27.0)));
    }
    check(worst < 0.004, "a = 0, i = 20 deg (inside the cone): ring at b = sqrt(27) in 4 directions (|db|, grid 0.002)", worst, 0.004);
  }
  // image grid helper (static camera at D = 100, FOV 24 deg)
  auto grid = [&](const kcuda::Params& q, int n, std::vector<double>& rays) {
    const double th = std::tan(12.0 * M_PI / 180.0);
    rays.clear();
    for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) {
      const double x = (2.0 * (i + 0.5) / n - 1) * th, y = (1 - 2.0 * (j + 0.5) / n) * th, nn = std::sqrt(1 + x * x + y * y);
      rays.insert(rays.end(), {1.0 / nn, y / nn, -x / nn});
    }
    (void)q;
  };
  // 2. mirror symmetry at a = 0, and 4. float vs double
  {
    kcuda::Params q = p; q.a = 0.0; q.dist = 100; q.theta_deg = 80;
    const int n = 64; std::vector<double> rays, Id, If;
    grid(q, n, rays);
    kcuda::radio_intensity_batch(q, rays, Id);
    double worst = 0, mx = 0;
    for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) { const double a = Id[j * n + i], b = Id[j * n + (n - 1 - i)]; worst = std::max(worst, std::fabs(a - b)); mx = std::max(mx, a); }
    check(worst <= 1e-6 * mx, "a = 0, i = 80 deg: left/right symmetry (max |I(x) - I(-x)| / max I)", worst / mx, 1e-6);
    q.a = 0.5; kcuda::radio_intensity_batch(q, rays, Id);
    q.prec = kcuda::Precision::Float; q.tol = 2e-5; kcuda::radio_intensity_batch(q, rays, If);
    int badv = 0; double tot_d = 0, tot_f = 0;
    for (size_t i = 0; i < Id.size(); ++i) { if (!(std::isfinite(Id[i]) && Id[i] >= 0 && std::isfinite(If[i]) && If[i] >= 0)) ++badv; tot_d += Id[i]; tot_f += If[i]; }
    check(badv == 0, "a = 0.5, i = 80 deg: non-finite or negative intensities (4096 rays, float and double)", double(badv), 0.0);
    check(std::fabs(tot_f / tot_d - 1.0) < 2e-3, "a = 0.5, i = 80 deg: total intensity float vs double (relative)", std::fabs(tot_f / tot_d - 1.0), 2e-3);
  }
  // 3. jet centreline vs spin: the two wall ridges on the row 12 M above the hole (camera at D = 1e4, rays across x in M)
  {
    auto mid = [&](double a) {
      kcuda::Params q = p; q.a = a; q.dist = D; q.theta_deg = 80;
      std::vector<double> rays, I, xs;
      const double yM = 12.0;
      for (double x = -12.0; x <= 12.0 + 1e-9; x += 0.004) {
        const double tx = x / D, ty = yM / D, nn = std::sqrt(1 + tx * tx + ty * ty);
        xs.push_back(x); rays.insert(rays.end(), {1.0 / nn, ty / nn, -tx / nn});
      }
      kcuda::radio_intensity_batch(q, rays, I);
      const size_t half = xs.size() / 2;
      const size_t kl = size_t(std::max_element(I.begin(), I.begin() + half) - I.begin()), kr = half + size_t(std::max_element(I.begin() + half, I.end()) - (I.begin() + half));
      return 0.5 * (xs[kl] + xs[kr]);
    };
    const double m0 = mid(0.0), m9 = mid(0.9);
    std::printf("    wall midpoint 12 M above the hole: a = 0 -> %.4f M, a = 0.9 -> %.4f M\n", m0, m9);
    check(std::fabs(m0) < 0.005, "a = 0: jet centreline at x = 0 (|x|, grid 0.004 M)", std::fabs(m0), 0.005);
    check(std::fabs(m9 - m0) < 0.01, "outside the cone: centreline independent of the spin (|x(a=0.9) - x(0)|, M)", std::fabs(m9 - m0), 0.01);
  }
  return bad;
}

static int selftest_riaf(const Cli& c) {
  int bad = 0;
  auto check = [&](bool ok, const char* what, double v, double lim) { std::printf("  %-72s %.3e (limit %.1e) %s\n", what, v, lim, ok ? "" : "FAILED"); bad += !ok; };
  kcuda::Params p = c.p; p.model = 3; p.use_sky = false; p.nu_ghz = 230; p.mbh = 6.5e9; p.ne0 = 1e4; p.plasma_beta = 10; p.theta_e_max = 12; p.ti_te = 10; p.rin = 3.0; p.dist = 150; p.theta_deg = 17;
  p.riaf_pn = 1.1; p.riaf_pt = 0.84; p.riaf_hr = 0.3; p.riaf_xi = 0.5; p.riaf_rout = 40;
  p.a = 0.0;
  std::vector<double> in; const double rs[] = {4.0, 6.0, 10.0, 20.0}, mus[] = {0.0, 0.1, 0.25};
  for (double r : rs) for (double mu : mus) { in.push_back(r); in.push_back(mu); in.push_back(0.0); }
  std::vector<kcuda::TorusPoint> g, gf;
  kcuda::torus_batch(p, in, g); kcuda::torus_batch(p, in, gf, true);
  double e_rho = 0, e_th = 0, e_B = 0, e_em = 0, e_ff = 0;
  for (size_t k = 0; k < g.size(); ++k) {
    const double r = in[3 * k], mu = in[3 * k + 1], x = r / 6.0, H = p.riaf_hr * r, z = r * mu;
    const double rho = std::pow(x, -p.riaf_pn) * std::exp(-0.5 * z * z / (H * H)), th = p.theta_e_max * std::pow(x, -p.riaf_pt);
    const double ne = p.ne0 * rho, thI = th * p.ti_te * synch::kMe / synch::kMp;
    const double B = std::sqrt(8.0 * M_PI * synch::kC * synch::kC / p.plasma_beta * ne * (synch::kMp * thI + synch::kMe * th));
    const double Om = p.riaf_xi / std::pow(r, 1.5), ut = 1.0 / std::sqrt(1.0 - 2.0 / r - r * r * (1.0 - mu * mu) * Om * Om);  // Schwarzschild (g_phiphi = r^2 sin^2 theta), L = 0: e_emit = u^t
    e_rho = std::max(e_rho, std::fabs(g[k].rho / rho - 1.0)); e_th = std::max(e_th, std::fabs(g[k].thE / th - 1.0));
    e_B = std::max(e_B, std::fabs(g[k].B / B - 1.0)); e_em = std::max(e_em, std::fabs(g[k].e_emit / ut - 1.0));
    if (g[k].j > 0) e_ff = std::max(e_ff, std::fabs(gf[k].j / g[k].j - 1.0));
  }
  check(e_rho < GPU_LIM(1e-12, 5e-6), "density profile n_e ~ r^-p exp(-z^2/2H^2): relative error", e_rho, GPU_LIM(1e-12, 5e-6));
  check(e_th < GPU_LIM(1e-12, 5e-6), "Theta_e ~ r^-q: relative error", e_th, GPU_LIM(1e-12, 5e-6));
  check(e_B < GPU_LIM(1e-12, 5e-6), "B from the plasma beta: relative error", e_B, GPU_LIM(1e-12, 5e-6));
  check(e_em < GPU_LIM(1e-12, 5e-6), "emission energy of the circular orbit (a = 0): relative error", e_em, GPU_LIM(1e-12, 5e-6));
  check(e_ff < 5e-4, "emissivity: float vs double (production precision)", e_ff, 5e-4);
  // outside the model: below the ISCO and beyond riaf_rout no gas
  std::vector<double> out_in = {2.5, 0.0, 0.0, 45.0, 0.0, 0.0}; std::vector<kcuda::TorusPoint> go;
  kcuda::torus_batch(p, out_in, go);
  check(go[0].j == 0.0 && go[1].j == 0.0, "no emission below r_in and beyond riaf_rout", go[0].j + go[1].j, 0.0);
  return bad;
}

// E4 X-ray lamppost: the table the kernel reads against the analytic oracle's own table (an independent path: raw Table, ln-ln interpolation, no resampling)
static int selftest_lamppost(const Cli& c) {
  int bad = 0;
  { kcuda::Params q = c.p; q.lp_h = 6.0; std::string why; if (!kcuda::supported(q, why)) { std::printf("  SKIPPED (%s)\n", why.c_str()); return 0; } }
  auto check = [&](bool ok, const char* what, double v, double lim) { std::printf("  %-72s %.3e (limit %.1e) %s\n", what, v, lim, ok ? "" : "FAILED"); bad += !ok; };
  kcuda::Params p = c.p; p.model = 0; p.hr = 0; p.nodisk = false; p.use_sky = false; p.a = 0.9; p.lp_h = 6.0; p.lp_samples = 1000; p.rin = -1; p.rout = 16; p.charge = 0; p.lambda = 0; p.wormhole = false;
  const double rin = kerr::isco(p.a), rtab = std::max(2.0 * p.rout, 100.0);
  const lamppost::Table t = lamppost::emissivity(p.a, p.lp_h, rin, rtab, p.lp_samples);
  const lamppost::LogTable lt = lamppost::log_table(t, 2048);
  check(t.r.size() > 50 && !lt.log10e.empty(), "table built (points)", double(t.r.size()), 50.0);
  if (t.r.size() < 2) return bad + 1;
  auto ref = [&](double r) {  // log10 eps_E by linear interpolation of ln eps in ln r on the raw table
    size_t k = 0; while (k + 2 < t.r.size() && r > t.r[k + 1]) ++k;
    const double f = (std::log(r) - std::log(t.r[k])) / (std::log(t.r[k + 1]) - std::log(t.r[k]));
    return ((1 - f) * std::log(t.eps_e[k]) + f * std::log(t.eps_e[k + 1])) / std::log(10.0);
  };
  std::vector<double> rs; for (double x : {1.02, 1.2, 1.6, 2.3, 3.0, 4.5, 6.0, 9.0, 14.0, 16.0, 30.0}) rs.push_back(rin * x);
  std::vector<double> g; kcuda::lamppost_batch(p, rs, g);
  double e = 0, mxg = -1e300; for (size_t i = 0; i < rs.size(); ++i) { e = std::max(e, std::fabs((g[i] - g[0]) - (ref(rs[i]) - ref(rs[0])))); mxg = std::max(mxg, g[i]); }
  check(e < 5e-3, "kernel table vs oracle table (log10 eps_E differences, 11 radii)", e, 5e-3);
  check(mxg <= 1e-6, "normalised: the maximum of log10 eps_E is 0", mxg, 1e-6);
  std::vector<double> lo = {0.5 * t.r.front()}, hi = {10.0 * t.r.back()}, glo, ghi; kcuda::lamppost_batch(p, lo, glo); kcuda::lamppost_batch(p, hi, ghi);
  check(std::fabs(glo[0] - double(lt.log10e.front())) < 1e-6, "below the first radius: the first value", std::fabs(glo[0] - double(lt.log10e.front())), 1e-6);
  const double want = double(lt.log10e.back()) + lt.slope_out * std::log(10.0) * 0.43429448190325176;  // factor 10 in r
  check(std::fabs(ghi[0] - want) < 1e-6, "beyond the table: power-law continuation with the last slope", std::fabs(ghi[0] - want), 1e-6);
  {  // power-law band: the table of the kernel with Gamma = 1.5 against the oracle's table with the same Gamma; R_f scaling
    kcuda::Params q = p; q.lp_plunge = false; q.lp_gamma = 1.5; q.lp_samples = 800; q.lp_refl = 0.0;
    const lamppost::Table tb = lamppost::emissivity(q.a, q.lp_h, rin, rtab, q.lp_samples, q.lp_gamma, q.rout);
    auto refb = [&](double r) { size_t k = 0; while (k + 2 < tb.r.size() && r > tb.r[k + 1]) ++k; const double f = (std::log(r) - std::log(tb.r[k])) / (std::log(tb.r[k + 1]) - std::log(tb.r[k])); return ((1 - f) * std::log(tb.eps_e[k]) + f * std::log(tb.eps_e[k + 1])) / std::log(10.0); };
    std::vector<double> rb; for (double x : {1.1, 1.6, 2.3, 4.5, 9.0, 14.0}) rb.push_back(rin * x);
    std::vector<double> gb; kcuda::lamppost_batch(q, rb, gb);
    double eb = 0; for (size_t i = 0; i < rb.size(); ++i) eb = std::max(eb, std::fabs((gb[i] - gb[0]) - (refb(rb[i]) - refb(rb[0]))));
    check(eb < 5e-3, "band Gamma = 1.5: kernel table vs oracle table (log10 eps differences)", eb, 5e-3);
    std::vector<double> g2; kcuda::Params q2 = q; q2.lp_gamma = 2.0; kcuda::lamppost_batch(q2, rb, g2);
    double ed = 0; for (size_t i = 0; i < rb.size(); ++i) ed = std::max(ed, std::fabs((gb[i] - gb[0]) - (g2[i] - g2[0])));
    check(ed > 1e-3, "the photon index changes the profile (Gamma 1.5 vs 2)", ed, 1e-3);
    check(tb.refl_frac > 0.1 && tb.refl_frac < 20.0, "geometric reflection fraction N_disk/N_inf is finite and positive", tb.refl_frac, 20.0);
  }
  // plunging region: the kernel's g = E_obs / E_gas against an independent route (E_gas = -p.u with u^t, u^phi from the covariant (E, L) through the inverse metric, u^r from u.u = -1,
  // p_r from the null condition g^{mu nu} p_mu p_nu = 0 instead of Carter's R)
  p.lp_plunge = true;
  const double ri = kerr::isco(p.a), rh = 1.0 + std::sqrt(1.0 - p.a * p.a), Ec = [&] { const double sr = std::sqrt(ri); return (ri * sr - 2.0 * sr + p.a) / (std::pow(ri, 0.75) * std::sqrt(ri * sr - 3.0 * sr + 2.0 * p.a)); }(),
               Lc = [&] { const double sr = std::sqrt(ri); return (ri * ri - 2.0 * p.a * sr + p.a * p.a) / (std::pow(ri, 0.75) * std::sqrt(ri * sr - 3.0 * sr + 2.0 * p.a)); }();
  std::vector<double> in; struct Ph { double L, Q; };
  for (double f : {0.15, 0.4, 0.7, 0.95}) for (Ph ph : {Ph{0.0, 30.0}, Ph{2.5, 20.0}, Ph{-3.0, 40.0}, Ph{1.0, 5.0}}) for (double vr : {-1.0, 1.0}) { in.push_back(rh + f * (ri - rh)); in.push_back(ph.L); in.push_back(ph.Q); in.push_back(vr); }
  std::vector<double> gg; kcuda::lamppost_plunge_g_batch(p, in, gg);
  double ep = 0; int used = 0;
  const double a = p.a, th = std::min(179.999, std::max(0.001, p.theta_deg)) * M_PI / 180.0, ro = p.dist;
  const double Sg = ro * ro + a * a * std::cos(th) * std::cos(th), Dg = ro * ro - 2.0 * ro + a * a, Ag = std::pow(ro * ro + a * a, 2) - a * a * Dg * std::sin(th) * std::sin(th);
  for (size_t k = 0; k < gg.size(); ++k) {
    const double r = in[4 * k], L = in[4 * k + 1], Q = in[4 * k + 2], vr = in[4 * k + 3];
    const double D = r * r - 2.0 * r + a * a, Aa = std::pow(r * r + a * a, 2) - a * a * D;
    const double gtt = -(1.0 - 2.0 / r), gtp = -2.0 * a / r, gpp = Aa / (r * r), det = gtt * gpp - gtp * gtp;
    const double itt = gpp / det, itp = -gtp / det, ipp = gtt / det;
    const double ut = itt * (-Ec) + itp * Lc, up = itp * (-Ec) + ipp * Lc;
    const double ur2 = (-1.0 - (gtt * ut * ut + 2.0 * gtp * ut * up + gpp * up * up)) / (r * r / D), ur = -std::sqrt(std::max(0.0, ur2));
    const double nul = itt * 1.0 - 2.0 * itp * L + ipp * L * L + Q / (r * r);  // g^{mu nu} p_mu p_nu without the p_r term, p = (-1, p_r, sqrt(Q), L)
    const double pr = (vr > 0.0 ? -1.0 : 1.0) * std::sqrt(std::max(0.0, -nul * r * r / D));
    const double Egas = ut - L * up - pr * ur;
    const double Eobs = (1.0 - 2.0 * a * ro / Ag * L) / std::sqrt(Sg * Dg / Ag);
    if (nul > 0.0) continue;  // the photon cannot be at this radius
    ep = std::max(ep, std::fabs(gg[k] / (Eobs / Egas) - 1.0)); ++used;
  }
  check(used > 10, "plunging gas: photons that can exist at their radius (count)", double(used), 10.0);
  check(ep < GPU_LIM(1e-9, 1e-4), "plunging gas: kernel g vs independent E_gas = -p.u: relative error", ep, GPU_LIM(1e-9, 1e-4));
  return bad;
}

static int selftest_denoise(const Cli& c) {
  int bad = 0;
  auto check = [&](bool ok, const char* what, double v, double lim) {
    std::printf("  %-66s %.3e (limit %.1e) %s\n", what, v, lim, ok ? "" : "FAILED");
    bad += !ok;
  };
  kcuda::Params p = c.p;
  p.w = 192; p.h = 108; p.denoise = true;
  std::string err;
  if (!kcuda::denoise_available()) {
    const bool ok = !kcuda::denoise_enable(p, err) && err.find("not available") != std::string::npos;
    std::printf("  without OptiX (stub): \"%s\"\n", err.c_str());
    check(ok, "without OptiX: --denoise optix fails with a clear message", ok ? 0.0 : 1.0, 0.5);
    return bad;
  }
  std::printf("  %s\n", kcuda::denoise_version());
  // 1. synthetic image: smooth HDR (gradient + bright blob) + known multiplicative Gaussian noise (LCG + Box-Muller)
  const int w = 256, h = 144;
  std::vector<float> clean(size_t(w) * h * 4), noisy(clean.size()), out;
  uint64_t st = 0x9E3779B97F4A7C15ull;
  auto u01 = [&] { st = st * 6364136223846793005ull + 1442695040888963407ull; return ((st >> 11) + 0.5) / 9007199254740992.0; };
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      const double g = 1.0 + 3.0 * std::exp(-((x - 128.0) * (x - 128.0) + (y - 72.0) * (y - 72.0)) / (2.0 * 30.0 * 30.0));
      const double base[3] = {(0.2 + 0.8 * x / w) * g, (0.3 + 0.5 * y / h) * g, (0.1 + 0.4 * double(x + y) / (w + h)) * g};
      for (int k = 0; k < 3; ++k) {
        const double z = std::sqrt(-2.0 * std::log(u01())) * std::cos(2.0 * M_PI * u01());
        clean[(size_t(y) * w + x) * 4 + k] = float(base[k]);
        noisy[(size_t(y) * w + x) * 4 + k] = float(base[k] * (1.0 + 0.25 * z));
      }
      clean[(size_t(y) * w + x) * 4 + 3] = noisy[(size_t(y) * w + x) * 4 + 3] = 1.f;
    }
  if (!kcuda::denoise_image(noisy, w, h, out, err)) { check(false, "denoise_image failed", 1.0, 0.5); std::printf("    %s\n", err.c_str()); return bad + 0; }
  double mn = 0, md = 0;
  for (size_t i = 0; i < clean.size(); i += 4) for (int k = 0; k < 3; ++k) { const double a = noisy[i + k] - clean[i + k], b = out[i + k] - clean[i + k]; mn += a * a; md += b * b; }
  check(md < 0.5 * mn, "synthetic image (25 % noise): denoised MSE < 0.5 x noisy MSE", md / mn, 0.5);
  // 2. full pipeline on a small scene: finite, different from the non-denoised one, time measured
  kcuda::Params q = p;
  q.prec = kcuda::Precision::Float; q.tol = 2e-5; q.a = 0.9; q.theta_deg = 80; q.samples = 2; q.sample_offset = 10; q.denoise = true;
  if (!kcuda::denoise_enable(q, err)) { check(false, "denoise_enable failed", 1.0, 0.5); std::printf("    %s\n", err.c_str()); return bad; }
  std::vector<uint8_t> a1, a2;
  kcuda::render(q); kcuda::download_rgb(a1);
  const float dn_ms = kcuda::last_timing().denoise_ms;
  std::vector<float> hdr;
  kcuda::download_hdr(hdr);
  bool finite = true;
  for (float v : hdr) finite &= std::isfinite(v);
  q.denoise = false; kcuda::render(q); kcuda::download_rgb(a2);
  size_t d = 0;
  for (size_t i = 0; i < a1.size(); ++i) d += a1[i] != a2[i];
  check(finite && dn_ms > 0.f, "pipeline with denoiser: finite HDR and denoiser executed (ms > 0)", dn_ms, 0.0);
  check(d > 0, "the denoiser changes the image (bytes differ from --denoise none)", double(d), 0.5);
  return bad;
}

// Regression (2026-11-16): the camera azimuth never reached the kernel (k.phi was swallowed by a // comment), so dragging
// the mouse horizontally changed nothing. A hot spot at a fixed azimuth makes the image depend on the camera phi without a sky.
static int selftest_camera_phi(const Cli& c) {
  int bad = 0;
  auto check = [&](bool ok, const char* what, double v, double lim) {
    std::printf("  %-62s %.3e (limit %.1e) %s\n", what, v, lim, ok ? "" : "FAILED");
    bad += !ok;
  };
  auto hdr_of = [&](const kcuda::Params& q) { kcuda::render(q); std::vector<float> h; kcuda::download_hdr(h); return h; };
  kcuda::Params p = c.p;
  p.w = 192; p.h = 108; p.prec = kcuda::Precision::Float; p.tol = 2e-5; p.a = 0.9; p.theta_deg = 75; p.use_sky = false; p.samples = 1;
  p.fov_deg = 30; p.hr = 0.06; p.tau = 6.0; p.rout = 16;
  p.spot_r = 9.0; p.spot_phi_deg = 40.0; p.spot_size = 1.3; p.spot_amp = 8.0;
  auto reldiff = [&](const std::vector<float>& x, const std::vector<float>& y) {
    double d = 0, s = 0;
    for (size_t i = 0; i < x.size(); ++i) { d += std::abs(x[i] - y[i]); s += std::abs(x[i]); }
    return d / s;
  };
  p.phi_deg = 0.0;   const auto i0 = hdr_of(p);
  p.phi_deg = 90.0;  const auto i90 = hdr_of(p);
  p.phi_deg = 360.0; const auto i360 = hdr_of(p);
  check(reldiff(i0, i90) > 5e-3, "camera phi 0 -> 90 deg changes the image (hot spot)", reldiff(i0, i90), 5e-3);
  check(reldiff(i0, i360) < 1e-6, "camera phi 360 deg == phi 0", reldiff(i0, i360), 1e-6);
#ifdef BHS_IMGUI  // the scenario list (and so the Own GRMHD setup) lives in the panel code
  {  // 2026-11-18: the GRMHD snapshot is not axisymmetric, so the camera azimuth must turn the view too (add_grmhd used to ignore it)
    int gi = -1;
    for (int i = 0; i < ui::scenario_count(); ++i) if (std::strncmp(ui::scenario_title(i), "Own GRMHD (M87", 14) == 0) gi = i;
    ui::Setup su = gi >= 0 ? ui::make_setup(gi, c.p) : ui::Setup{};
    std::string gerr;
    if (gi >= 0 && !su.grmhd.empty() && kcuda::grmhd_load(su.grmhd, gerr)) {
      kcuda::Params g = su.p; g.w = 160; g.h = 160; g.samples = 1; g.use_sky = false; g.a = kcuda::grmhd_spin();
      g.theta_deg = su.cam.theta_deg; g.dist = su.cam.dist;
      g.phi_deg = 0.0;   const auto g0 = hdr_of(g);
      g.phi_deg = 90.0;  const auto g90 = hdr_of(g);
      g.phi_deg = 360.0; const auto g360 = hdr_of(g);
      check(reldiff(g0, g90) > 5e-3, "GRMHD: camera phi 0 -> 90 deg changes the image", reldiff(g0, g90), 5e-3);
      check(reldiff(g0, g360) < 1e-6, "GRMHD: camera phi 360 deg == phi 0", reldiff(g0, g360), 1e-6);
    } else std::printf("  (GRMHD camera-phi check skipped: no snapshot)\n");
  }
#else
  std::printf("  (GRMHD camera-phi check skipped: built without ImGui)\n");
#endif
  return bad;
}

static int selftest(const Cli& c) {
  int bad = 0;
  for (double a : {0.0, 0.9, 0.998})
    for (double th : {80.0, 86.0}) {
      kcuda::Params p = c.p;
      p.tol = 1e-10;  // equivalence: tight tolerance (the difference to the CPU scales with it, see the notes)
      p.r_tail = 0; p.integ = 0;  // GPU port vs CPU kerr::trace (same DP45 integrator): both integrate to the same r_far (the analytic tail has its own test, tests/escape_tail.py)
      p.a = a; p.theta_deg = th;
      p.rin = kerr::isco(a, true);
      const int nx = 64, ny = 36;
      const double tan_half = std::tan(0.5 * p.fov_deg * M_PI / 180.0), aspect = 16.0 / 9.0;
      std::vector<double> rays;
      std::vector<std::pair<double, double>> xy;
      for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
          const double x = (2 * (i + 0.5) / nx - 1) * tan_half * aspect, y = (1 - 2 * (j + 0.5) / ny) * tan_half;
          const double nrm = std::sqrt(1 + x * x + y * y);
          rays.insert(rays.end(), {1.0 / nrm, y / nrm, -x / nrm});
        }
      std::vector<kcuda::RayOut> g;
      kcuda::trace_batch(p, rays, g);
      kerr::Options ko; ko.rtol = p.tol; ko.atol = p.tol * 0.1;
      int fate_bad = 0, n = nx * ny, both_esc = 0, hit_both = 0;
      std::vector<double> dang, drad;
      for (int i = 0; i < n; ++i) {
        const auto t = kerr::trace(a, p.dist, th * M_PI / 180.0, rays[3 * i], rays[3 * i + 1], rays[3 * i + 2], kerr::Disk{p.rin, p.rout}, ko);
        const int cf = t.fate == kerr::Fate::Escaped ? 0 : t.fate == kerr::Fate::Captured ? 1 : 2;
        if (cf != g[i].fate || int(t.disk_hit) != g[i].disk_hit) { ++fate_bad; continue; }
        if (cf == 0) {
          ++both_esc;
          const double dth = std::acos(g[i].mu_end) - t.theta_end;
          double dph = g[i].phi_end - t.phi_end;
          dang.push_back(std::hypot(dth, dph));
        }
        if (t.disk_hit) { ++hit_both; drad.push_back(std::abs(g[i].disk_r - t.disk_r)); }
      }
      std::sort(dang.begin(), dang.end()); std::sort(drad.begin(), drad.end());
      auto q = [](const std::vector<double>& v, double f) { return v.empty() ? 0.0 : v[size_t(f * (v.size() - 1))]; };
      std::printf("a=%.3f th=%2.0f: %d/%d rays with a different fate | escape: n=%d dang p50=%.2e p99=%.2e max=%.2e | disk: n=%d dr p99=%.2e max=%.2e\n",
                  a, th, fate_bad, n, both_esc, q(dang, .5), q(dang, .99), q(dang, 1), hit_both, q(drad, .99), q(drad, 1));
      if (fate_bad > n / 200 || q(dang, .99) > 1e-6 || q(drad, .99) > GPU_LIM(1e-6, 5e-6)) ++bad;
    }
  bad += selftest_axis(c);
  std::printf("v0.7d:\n");
  bad += selftest_v07d(c);
  std::printf("v0.8b:\n");
  bad += selftest_v08b(c);
  std::printf("v0.9a:\n");
  bad += selftest_v09a(c);
  std::printf("v0.9a2:\n");
  bad += selftest_v09a2(c);
  bad += selftest_v21(c);
  bad += selftest_v21c(c);
  bad += selftest_v21e(c);
  std::printf("float robustness audit (120 scenarios, seed 777)\n"); bad += audit_float(c, 120, 777);
  bad += selftest_v21d(c);
  std::printf("v0.9b:\n");
  bad += selftest_v09b(c);
  std::printf("v0.9c:\n");
  bad += selftest_v09c(c);
  std::printf("v0.9c2:\n");
  bad += selftest_v09c2(c);
  std::printf("v1.0:\n");
  bad += selftest_v10(c);
  std::printf("v2.2b:\n");
  bad += selftest_v22b(c);
  std::printf("v2.2f:\n");
  bad += selftest_v22f(c);
  std::printf("E3 GRMHD sigma cut:\n");
  bad += selftest_sigma_cut(c);
  std::printf("v0.8c:\n");
  bad += selftest_denoise(c);
  bad += selftest_preset(c);
  bad += selftest_riaf(c);
  std::printf("E4 X-ray lamppost:\n");
  bad += selftest_lamppost(c);
  std::printf("E1 spherical inflow (Narayan, Johnson & Gammie 2019):\n");
  bad += selftest_spherical(c);
  std::printf("E2 dual-cone jet walls (Papoutsis et al. 2023):\n");
  bad += selftest_cones(c);
  std::printf("camera azimuth:\n");
  bad += selftest_camera_phi(c);
  std::printf(bad ? "selftest FAILED (%d configurations)\n" : "selftest OK\n", bad);
  return bad ? 1 : 0;
}

// ---------------------------------------------------------------- shot
// R0.3 (refinement phase): per-ray geodesic results on a grid over the camera, for comparing an optimisation against a
// reference (e.g. --prec double --tol 1e-9 --rfar 1e8). Same camera and metric as the shot; thin-disk tracing only (no volume).
// File: "BHSRAYS1", int32 nx, int32 ny, then per ray: int32 fate, disk_hit, steps, rejects; float64 mu_end, phi_end, disk_r, disk_phi.
static int dump_rays(const Cli& c) {
  const kcuda::Params& p = c.p;
  const int nx = c.dump_grid, ny = std::max(2, int(std::lround(double(nx) * p.h / p.w)));
  const double tan_half = std::tan(0.5 * p.fov_deg * M_PI / 180.0), aspect = double(p.w) / p.h;
  std::vector<double> xy;
  xy.reserve(size_t(nx) * ny * 2);
  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i) xy.insert(xy.end(), {(2.0 * (i + 0.5) / nx - 1) * tan_half * aspect, (1 - 2.0 * (j + 0.5) / ny) * tan_half});
  std::vector<double> rays;
  kcuda::camera_rays(p, xy, rays);
  if (p.beta[0] != 0.0 || p.beta[1] != 0.0 || p.beta[2] != 0.0) {
    std::vector<double> boosted;
    kcuda::boost_batch(rays, p.beta, boosted);
    const size_t n = rays.size() / 3;
    for (size_t k = 0; k < n; ++k) {
      rays[3 * k] = boosted[4 * k];
      rays[3 * k + 1] = boosted[4 * k + 1];
      rays[3 * k + 2] = boosted[4 * k + 2];
    }
  }
  std::vector<kcuda::RayOut> g;
  const auto t0 = std::chrono::steady_clock::now();
  if (c.dump_oracle) {  // O4c: the analytic oracle: exact at infinity (r_far = 0), disk from the ISCO (or --rin) to --rout, the same camera rays
    if (p.charge > 0.0 || p.lambda > 0.0 || p.wormhole || p.hr > 0.0 || p.model != 0) { std::fprintf(stderr, "--dump-oracle: Kerr thin disk / sky only\n"); return 1; }
    const size_t n = rays.size() / 3;
    g.assign(n, kcuda::RayOut{});
    kerr::Disk disk; disk.r_in = p.rin < 0 ? kerr::isco(p.a, true) : p.rin; disk.r_out = p.nodisk ? 0.0 : p.rout;
    kerr_an::Options opt; opt.r_far = 0.0;
    const double th = std::min(179.999, std::max(0.001, p.theta_deg)) * M_PI / 180.0;
    std::atomic<size_t> next{0}, unsup{0};
    auto work = [&] {
      for (size_t i; (i = next.fetch_add(64)) < n;)
        for (size_t k = i; k < std::min(n, i + 64); ++k) {
          const kerr_an::Result o = kerr_an::trace(p.a, p.dist, th, rays[3 * k], rays[3 * k + 1], rays[3 * k + 2], disk, opt);
          kcuda::RayOut& r = g[k];
          r = kcuda::RayOut{};
          if (!o.supported) { r.fate = 2; ++unsup; continue; }
          r.fate = int(o.t.fate); r.disk_hit = o.t.disk_hit; r.mu_end = std::cos(o.t.theta_end); r.phi_end = o.t.phi_end; r.disk_r = o.t.disk_r; r.disk_phi = o.t.disk_phi;
        }
    };
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < std::max(1u, std::thread::hardware_concurrency()); ++t) pool.emplace_back(work);
    for (auto& t : pool) t.join();
    if (unsup) std::fprintf(stderr, "--dump-oracle: %zu rays unsupported by the oracle (recorded as orbiting)\n", size_t(unsup));
  } else
  kcuda::trace_batch(p, rays, g);
  const double ms = 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  FILE* f = std::fopen(c.dump_rays.c_str(), "wb");
  if (!f) { std::fprintf(stderr, "cannot write %s\n", c.dump_rays.c_str()); return 1; }
  std::fwrite("BHSRAYS1", 1, 8, f);
  const int32_t dims[2] = {nx, ny};
  std::fwrite(dims, sizeof dims, 1, f);
  long long steps = 0, rej = 0;
  for (const auto& r : g) {
    const int32_t iv[4] = {r.fate, r.disk_hit, r.steps, r.rejects};
    const double dv[4] = {r.mu_end, r.phi_end, r.disk_r, r.disk_phi};
    std::fwrite(iv, sizeof iv, 1, f);
    std::fwrite(dv, sizeof dv, 1, f);
    steps += r.steps; rej += r.rejects;
  }
  std::fclose(f);
  std::printf("dumped %d x %d rays to %s (prec=%s tol=%g rfar=%g): accepted steps mean %.1f, rejected %.2f %% of attempts, %.0f ms\n", nx, ny, c.dump_rays.c_str(),
              prec_name(p.prec), p.tol, p.r_far, double(steps) / g.size(), 100.0 * double(rej) / double(std::max(1LL, steps + rej)), ms);
  return 0;
}

static int shot(Cli& c) {
  auto& p = c.p;
  if (p.rin < 0) p.rin = kerr::isco(p.a, true);
  apply_observer(p, c.observer);
  if (!c.dump_rays.empty()) return dump_rays(c);
  std::unique_ptr<flight::Flight> fl;
  if (c.mode == "flight") {  // initial flight state (--start) at the given (dist, theta, phi) position
    fl = std::make_unique<flight::Flight>(p.a, p.dist, p.theta_deg, p.phi_deg, start_of(c.start));
    fl->timescale = c.timescale;
    fill_flight_params(p, *fl);
  }
  if (p.denoise) {
    std::string derr;
    if (!kcuda::denoise_enable(p, derr)) { std::fprintf(stderr, "--denoise optix: %s\n", derr.c_str()); return 1; }
    std::printf("denoiser: %s\n", kcuda::denoise_version());
  }
  kcuda::Stats st;
  float first = kcuda::render(p, &st);
  double sum = first, tr = 0, rs = 0, bl = 0, dn = 0;
  int bench_runs = 1;
  if (c.batch_active && c.runs <= 1) {
    const auto t = kcuda::last_timing();
    tr = t.trace_ms; rs = t.resolve_ms; bl = t.bloom_ms; dn = t.denoise_ms;
  } else {
    for (int i = 0; i < 2; ++i) kcuda::render(p);  // warm-up
    sum = 0;
    bench_runs = c.runs;
    for (int i = 0; i < bench_runs; ++i) {
      sum += kcuda::render(p);
      const auto t = kcuda::last_timing();
      tr += t.trace_ms; rs += t.resolve_ms; bl += t.bloom_ms; dn += t.denoise_ms;  // trace_ms = last sample only
    }
  }
  std::printf("Kerr a=%.3f theta=%.1f D=%.1f %dx%d tol=%g prec=%s profile=%s observer=%s%s: first %.1f ms; mean of %d: %.3f ms/frame (%.1f fps)\n",
              p.a, p.theta_deg, p.dist, p.w, p.h, p.tol, prec_name(p.prec), p.nt ? "nt" : "newtonian", c.observer.c_str(),
              std::abs(p.beta[0]) + std::abs(p.beta[1]) + std::abs(p.beta[2]) > 0 ? "" : "", first, bench_runs, sum / bench_runs, 1000.0 * bench_runs / sum);
  std::printf("  stages (mean): sample %.3f ms x %d samples | resolve (mean+tone mapping) %.3f ms | bloom %.3f ms | denoiser %.3f ms | tone mapping %s, bloom %g, beaming %g%s\n",
              tr / bench_runs, p.samples, rs / bench_runs, bl / bench_runs, dn / bench_runs, p.tonemap == kcuda::Tonemap::Aces ? "aces" : "reinhard", p.bloom, p.beaming,
              c.cinematic ? " [cinematic: AESTHETIC, not physical]" : "");
  std::printf("steps per ray: mean %.1f, max %d; warp efficiency (sum/sum of max*32) %.2f\n", st.steps_mean, st.steps_max, st.warp_eff);
  if (st.stuck_rays) std::printf("WARNING: %d rays hit max_steps (did not terminate); one of them at pixel (%d, %d)\n", st.stuck_rays, st.stuck_pixel % c.p.w, st.stuck_pixel / c.p.w);
  if (!c.hdr_out.empty()) {  // RGB float PFM (rows from bottom to top, little-endian)
    std::vector<float> px;
    kcuda::download_hdr(px);
    if (FILE* f = std::fopen(c.hdr_out.c_str(), "wb")) {
      std::fprintf(f, "PF\n%d %d\n-1.0\n", p.w, p.h);
      std::vector<float> row(size_t(p.w) * 3);
      for (int j = p.h - 1; j >= 0; --j) {
        for (int i = 0; i < p.w; ++i) for (int k = 0; k < 3; ++k) row[size_t(i) * 3 + k] = px[(size_t(j) * p.w + i) * 4 + k];
        std::fwrite(row.data(), sizeof(float), row.size(), f);
      }
      std::fclose(f);
      std::printf("wrote %s (HDR)\n", c.hdr_out.c_str());
    }
  }
  if (fl && c.hud_offline) draw_flight_hud(*fl, p, p.h);
  std::vector<uint8_t> rgb;
  kcuda::download_rgb(rgb);
  if (!c.stokes_out.empty()) {
    std::vector<float> iquv;
    kcuda::download_stokes(iquv);
    const char* chans[4] = {"I", "Q", "U", "V"};
    for (int ch = 0; ch < 4; ++ch) {
      const std::string ppath = c.stokes_out + "_" + chans[ch] + ".pfm";
      if (FILE* f = std::fopen(ppath.c_str(), "wb")) {
        std::fprintf(f, "Pf\n%d %d\n-1.0\n", p.w, p.h);
        std::vector<float> row(size_t(p.w));
        for (int j = p.h - 1; j >= 0; --j) {
          for (int i = 0; i < p.w; ++i) row[size_t(i)] = iquv[(size_t(j) * p.w + i) * 4 + ch];
          std::fwrite(row.data(), sizeof(float), row.size(), f);
        }
        std::fclose(f);
      }
    }
    double i_max = 0.0;
    for (size_t idx = 0; idx < size_t(p.w) * p.h; ++idx) i_max = std::max(i_max, double(iquv[4 * idx]));
    const int sc = std::max(1, (640 + p.w - 1) / p.w);
    const int ew = p.w * sc, eh = p.h * sc;
    std::vector<uint8_t> evpa_rgb(size_t(ew) * eh * 3);
    for (int y = 0; y < eh; ++y) {
      const int sy = y / sc;
      for (int x = 0; x < ew; ++x) {
        const int sx = x / sc;
        for (int k = 0; k < 3; ++k) evpa_rgb[(size_t(y) * ew + x) * 3 + k] = rgb[(size_t(sy) * p.w + sx) * 3 + k];
      }
    }
    if (i_max > 0.0) {
      const int step = std::max(4, std::min(p.w, p.h) / 28);
      for (int sy = step / 2; sy < p.h; sy += step) {
        for (int sx = step / 2; sx < p.w; sx += step) {
          const float* stp = &iquv[(size_t(sy) * p.w + sx) * 4];
          if (stp[0] <= 0.05f * i_max) continue;
          const double P = std::hypot(double(stp[1]), double(stp[2]));
          if (!(P > 0.0)) continue;
          const double chi = 0.5 * std::atan2(double(stp[2]), double(stp[1]));
          const double hl = 0.45 * step * sc * std::clamp(P / (0.5 * i_max), 0.25, 1.0);
          const double vx = -std::sin(chi), vy = -std::cos(chi);  // North = -y, East = -x in top-down sky PNG
          const double cx = (sx + 0.5) * sc, cy = (sy + 0.5) * sc;
          const int npts = std::max(2, int(std::ceil(2.0 * hl)) + 1);
          for (int t = 0; t <= npts; ++t) {
            const double u = -hl + 2.0 * hl * double(t) / double(npts);
            const int px = int(std::lround(cx + u * vx)), py = int(std::lround(cy + u * vy));
            if (px >= 0 && px < ew && py >= 0 && py < eh) {
              uint8_t* dst = &evpa_rgb[(size_t(py) * ew + px) * 3];
              dst[0] = 140; dst[1] = 240; dst[2] = 255;
            }
          }
        }
      }
    }
    const std::string evpa_path = c.stokes_out + "_evpa.png";
    png::write_file(evpa_path, png::encode_rgb(ew, eh, evpa_rgb));
    std::printf("wrote Stokes {I,Q,U,V}.pfm and %s (I_max = %.4e cgs)\n", evpa_path.c_str(), i_max);
  }
  if (!png::write_file(c.shot, png::encode_rgb(p.w, p.h, rgb))) { std::fprintf(stderr, "error writing %s\n", c.shot.c_str()); return 1; }
  std::printf("wrote %s\n", c.shot.c_str());
  return 0;
}

// ---------------------------------------------------------------- video (v0.7e)
static double smooth(double t) { t = std::min(1.0, std::max(0.0, t)); return t * t * (3.0 - 2.0 * t); }

// parameters of frame i of n for each clip
static void clip_frame(const Cli& c, int i, int n, kcuda::Params& p, std::string& obs) {
  const double t = n > 1 ? double(i) / (n - 1) : 0.0;
  obs = "static";
  if (c.clip == "spin") {  // A: spin sweep 0 -> 0.998, fixed camera (theta 80, D 40)
    p.a = 0.998 * smooth(t); p.theta_deg = 80; p.dist = 40; p.phi_deg = 0;
  } else if (c.clip == "orbit") {  // B: camera orbit: theta 100 -> 60 (from below, from the side, from above) and phi 0 -> 360, a = 0.9
    p.a = 0.9; p.dist = 40; p.theta_deg = 100.0 - 40.0 * smooth(t); p.phi_deg = 360.0 * t;
  } else if (c.clip == "disk") {  // D (v0.9c): fixed camera, the disk time runs (turbulence, spot, flare); volumetric-disk defaults if the user did not give --hr
    p.a = 0.9; p.theta_deg = 75; p.dist = 40; p.phi_deg = 0;
  } else if (c.clip == "infall") {  // C: radial infall from r = 40 to r = 4, uniform PROPER time: r = (r0^1.5 - 1.5 sqrt(2) tau)^(2/3)
    const double r0 = 40.0, r1 = 4.0;
    const double tau_total = (r0 * std::sqrt(r0) - r1 * std::sqrt(r1)) / (1.5 * std::sqrt(2.0));
    p.a = 0.9; p.theta_deg = 75; p.phi_deg = 0;
    p.dist = std::pow(std::pow(r0, 1.5) - 1.5 * std::sqrt(2.0) * tau_total * t, 2.0 / 3.0);
    obs = "infall";
  }
  apply_observer(p, obs);
}

static std::string build_ffmpeg_pipe_cmd(const std::string& codec, bool use_16bit_pipe, int w, int h, int fps, int qval, bool hdr10, const std::string& out_path) {
  char cmd[1536];
  if (codec == "prores" && hdr10) {
    std::snprintf(cmd, sizeof cmd,
                  "ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb48le -s %dx%d -r %d -i - "
                  "-vf scale=in_range=full:out_range=tv:out_color_matrix=bt2020nc,format=yuv422p10le "
                  "-c:v prores_ks -profile:v 3 -pix_fmt yuv422p10le -colorspace bt2020nc -color_primaries bt2020 -color_trc smpte2084 -color_range tv \"%s\"",
                  w, h, fps, out_path.c_str());
  } else if (codec == "prores") {
    std::snprintf(cmd, sizeof cmd,
                  "ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb48le -s %dx%d -r %d -i - "
                  "-c:v prores_ks -profile:v 3 -pix_fmt yuv422p10le \"%s\"",
                  w, h, fps, out_path.c_str());
  } else if (codec == "hevc_nvenc" || codec == "av1_nvenc") {
    const char* tag = (codec == "hevc_nvenc") ? " -tag:v hvc1" : "";
    if (hdr10) {
      std::snprintf(cmd, sizeof cmd,
                    "ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb48le -s %dx%d -r %d -i - "
                    "-vf scale=in_range=full:out_range=tv:out_color_matrix=bt2020nc,format=p010le "
                    "-c:v %s -preset p6 -cq %d -pix_fmt p010le%s -colorspace bt2020nc -color_primaries bt2020 -color_trc smpte2084 -color_range tv \"%s\"",
                    w, h, fps, codec.c_str(), qval, tag, out_path.c_str());
    } else {
      std::snprintf(cmd, sizeof cmd,
                    "ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb48le -s %dx%d -r %d -i - "
                    "-vf format=p010le -c:v %s -preset p6 -cq %d -pix_fmt p010le%s -movflags +faststart \"%s\"",
                    w, h, fps, codec.c_str(), qval, tag, out_path.c_str());
    }
  } else if (use_16bit_pipe) {
    if (hdr10) {
      std::snprintf(cmd, sizeof cmd,
                    "ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb48le -s %dx%d -r %d -i - "
                    "-vf scale=in_range=full:out_range=tv:out_color_matrix=bt2020nc,format=yuv420p10le "
                    "-c:v libx265 -preset slow -crf %d -pix_fmt yuv420p10le -tag:v hvc1 "
                    "-colorspace bt2020nc -color_primaries bt2020 -color_trc smpte2084 -color_range tv -x265-params log-level=error \"%s\"",
                    w, h, fps, qval, out_path.c_str());
    } else {
      std::snprintf(cmd, sizeof cmd,
                    "ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb48le -s %dx%d -r %d -i - "
                    "-c:v libx265 -preset slow -crf %d -pix_fmt yuv420p10le -tag:v hvc1 -x265-params log-level=error \"%s\"",
                    w, h, fps, qval, out_path.c_str());
    }
  } else {
    std::snprintf(cmd, sizeof cmd,
                  "ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s %dx%d -r %d -i - "
                  "-c:v libx264 -preset medium -crf %d -pix_fmt yuv420p -movflags +faststart \"%s\"",
                  w, h, fps, qval, out_path.c_str());
  }
  return std::string(cmd);
}

static int video(Cli& c) {
  auto& p = c.p;
  const double secs = c.seconds > 0 ? c.seconds : (c.clip == "flight" ? 15.0 : c.clip == "infall" ? 12.0 : 10.0);
  const int n = int(std::lround(secs * c.fps));
  const double disk_t0 = p.disk_time;
  if (c.clip == "disk") {  // disk-clip defaults: volume with turbulence and time running at 20 M/s (period at r = 10: ~10 s)
    if (p.hr <= 0.0) { p.hr = 0.08; p.flare = 0.15; p.tau = 4.0; p.edge_soft = 0.12; if (p.turb <= 0.0) { p.turb = 1.2; p.turb_scale = 1.2; } }
    if (c.disk_rate <= 0.0) c.disk_rate = 20.0;
  }
  const std::string vcodec = c.codec_set ? c.codec : "libx264";
  const bool pipe16 = (vcodec == "hevc_nvenc" || vcodec == "av1_nvenc" || vcodec == "prores" || vcodec == "h265" || vcodec == "libx265" || p.hdr);
  const std::string cmd = build_ffmpeg_pipe_cmd(vcodec, pipe16, p.w, p.h, c.fps, c.crf, p.hdr, c.video);
  FILE* ff = popen(cmd.c_str(), "w");
  if (!ff) { std::fprintf(stderr, "could not launch ffmpeg\n"); return 1; }
  if (c.clip == "flight" && !c.cinematic) std::printf("(warning: the flight clip was designed with --cinematic)\n");
  std::printf("video '%s': clip %s, %d frames (%.1f s at %d fps), %dx%d, %s, %d samples/frame, codec %s%s, profile %s%s\n", c.video.c_str(), c.clip.c_str(), n, secs,
              c.fps, p.w, p.h, prec_name(p.prec), p.samples, vcodec.c_str(), pipe16 ? " (10-bit)" : "", p.nt ? "nt" : "newtonian", c.cinematic ? ", CINEMATIC (aesthetic)" : "");
  const auto t0 = Clock::now();
  std::vector<uint8_t> rgb;
  std::vector<uint16_t> rgb16;
  double gpu_ms = 0;
  if (p.denoise) {
    std::string derr;
    if (!kcuda::denoise_enable(p, derr)) { std::fprintf(stderr, "--denoise optix: %s\n", derr.c_str()); pclose(ff); return 1; }
  }
  std::unique_ptr<flight::Flight> fl;
  double rmin = 1e9, bmax = 0;
  if (c.clip == "flight") {  // the pilot starts at r = 30 on a circular orbit (a = 0.9, theta = 80); everything written in flight::flight_script()
    p.a = 0.9;
    fl = std::make_unique<flight::Flight>(p.a, 30.0, 80.0, 0.0, flight::Start::Orbit);
    fl->timescale = 8.5;  // 15 s -> 127.5 M of proper time
  }
  for (int i = 0; i < n; ++i) {
    std::string obs;
    if (fl) {
      if (i > 0) fl->step_accel(1.0 / c.fps, flight::script_accel(fl->state().tau));
      fill_flight_params(p, *fl);
      const auto s = fl->state();
      rmin = std::min(rmin, s.r); bmax = std::max(bmax, norm(s.beta));
      if (fl->captured()) { std::fprintf(stderr, "the pilot crossed the horizon at frame %d\n", i); pclose(ff); return 1; }
    } else clip_frame(c, i, n, p, obs);
    if (c.disk_rate > 0) p.disk_time = disk_t0 + (double(i) / c.fps) * c.disk_rate;
    p.frame_index = i;
    gpu_ms += kcuda::render(p);
    if (fl && c.hud_offline) draw_flight_hud(*fl, p, p.h);
    if (pipe16) {
      kcuda::download_rgb16(rgb16);
      if (std::fwrite(rgb16.data(), 2, rgb16.size(), ff) != rgb16.size()) { std::fprintf(stderr, "write to ffmpeg failed (frame %d)\n", i); pclose(ff); return 1; }
    } else {
      kcuda::download_rgb(rgb);
      if (std::fwrite(rgb.data(), 1, rgb.size(), ff) != rgb.size()) { std::fprintf(stderr, "write to ffmpeg failed (frame %d)\n", i); pclose(ff); return 1; }
    }
    if (i % 60 == 0) { std::printf("  frame %d/%d (a=%.3f theta=%.1f phi=%.0f D=%.2f |beta|=%.3f)\n", i, n, p.a, p.theta_deg, p.phi_deg, p.dist, std::abs(p.beta[0]) + std::abs(p.beta[2])); std::fflush(stdout); }
  }
  const int rc = pclose(ff);
  const double wall = std::chrono::duration<double>(Clock::now() - t0).count();
  if (fl) std::printf("flight: r_min = %.3f (horizon %.3f), max |beta| = %.3f, final tau = %.1f, final r = %.2f\n", rmin, kerr::horizon(p.a), bmax, fl->state().tau, fl->state().r);
  std::printf("render+encode: %.1f s de relogio (%.1f ms/frame; GPU %.1f ms/frame), ffmpeg rc=%d\n", wall, 1000.0 * wall / n, gpu_ms / n, rc);
  return rc == 0 ? 0 : 1;
}

// ---------------------------------------------------------------- interactive
// 'Save snapshot' (panel): saves the frame on screen (snapshots/bhs_NNN.png) and a text file with the HDR statistics and the command line that reproduces the parameters,
// so that a visual problem seen in the window can be reproduced and analysed offline with --shot.
static void take_snapshot(const kcuda::Params& p, const std::string& observer) {
  namespace fs = std::filesystem;
  std::error_code ec; fs::create_directories("snapshots", ec);
  int n = 0; char base[64];
  do { std::snprintf(base, sizeof base, "snapshots/bhs_%03d", n++); } while (fs::exists(std::string(base) + ".png", ec) && n < 1000);
  std::vector<uint8_t> rgb; kcuda::download_rgb(rgb);
  std::vector<float> hdr; kcuda::download_hdr(hdr);
  const size_t npx = hdr.size() / 4; size_t nonfinite = 0, big = 0; double mx = 0, sum = 0;
  for (size_t i = 0; i < npx; ++i) { const float l = (hdr[4 * i] + hdr[4 * i + 1] + hdr[4 * i + 2]) / 3.f; if (!std::isfinite(l)) { ++nonfinite; continue; } mx = std::max<double>(mx, l); sum += l; }
  const double mean = npx ? sum / double(npx) : 0; for (size_t i = 0; i < npx; ++i) { const float l = (hdr[4 * i] + hdr[4 * i + 1] + hdr[4 * i + 2]) / 3.f; if (std::isfinite(l) && l > 200.0 * mean) ++big; }
  png::write_file(std::string(base) + ".png", png::encode_rgb(p.w, p.h, rgb));
  std::ofstream f(std::string(base) + ".txt");
  char line[1024];
  std::snprintf(line, sizeof line, "--a %.9g --charge %.9g --lambda %.9g --theta %.9g --phi %.9g --dist %.9g --fov %.9g --rout %.9g --exposure %.9g --prec %s --tol %.3g --observer %s%s%s%s",
                p.a, p.charge, p.lambda, p.theta_deg, p.phi_deg, p.dist, p.fov_deg, p.rout, p.exposure, prec_name(p.prec), p.tol,
                observer.c_str(), p.nodisk ? " --nodisk" : "", p.nodoppler ? " --nodoppler" : "", p.nt ? "" : " --profile newtonian");
  f << "repro: v3_1-kerr-cuda-ui --nohud " << line << " --w " << p.w << " --h " << p.h << " --shot out.png\n";
  f << "hdr: " << p.w << "x" << p.h << " mean " << mean << " max " << mx << " pixels > 200x mean: " << big << " non-finite: " << nonfinite << "\n";
  std::printf("snapshot: %s.png (+ .txt with the command line)\n", base);
}

struct App {
  BlendState bs;  // GRMHD time interpolation: which snapshots are resident
  bhs::whorbit::State wo{}; double wo_th0 = 90.0, wo_ph0 = 0.0;  // free-fall wormhole orbit (panel / scenario)
  double wh_l_seen = 4.0;  // last value written to p.wh_lc by the loop (to detect changes made by the panel)
  double wh_l = 4.0;  // wormhole: signed position of the camera along l (wheel / travel / slider)
  bool snap = false;  // panel button: save the current frame + a command line that reproduces it
  Cli c;
  camera::Orbit cam;
  std::unique_ptr<flight::Flight> fl;  // != nullptr <=> flight mode
  bool dragging = false, frozen = false, hud = true, want_reset = false;
  std::string denoise_msg;  // last denoiser error message (shown in the title)
  double lastx = 0, lasty = 0, look_dx = 0, look_dy = 0;  // accumulated mouse movement (px) since the last frame
  int dump_serial = 0;  // increments when another GRMHD dump is loaded (restarts the accumulation)
  std::unique_ptr<freefly::FreeFly> ff; bool ff_limit = false; double ff_q0 = 0, ff_th0 = 0, ff_ph0 = 0;  // free-fly camera (x, y, z, no gravity), its start for the reset
  ui::FlightMap fmap;  // flight panel: orbit prediction and the path flown
  ui::State ust;  // panel state (v3.1); without ImGui it only keeps the defaults the loop reads (resolution mode, free-fly speed, wormhole travel)
};
static void enter_flight(App& a) {
  if (a.c.p.wormhole || a.c.p.charge != 0 || a.c.p.lambda != 0) return;  // the ship is a Kerr geodesic pilot: not defined in the wormhole, Kerr-Newman or Schwarzschild-de Sitter metrics
  a.fl = std::make_unique<flight::Flight>(a.c.p.a, a.cam.dist, a.cam.theta * 180.0 / M_PI, a.cam.phi * 180.0 / M_PI, start_of(a.c.start));
  a.fl->timescale = a.c.timescale;
  a.fl->orbital_controls = true;  // W/S prograde/retrograde, A/D radial in/out (the panel / K switch to camera axes)
  a.fmap.clear();
  a.fl->inertial = false;  // default: the view stays locked on the hole (basis turns with the position); the panel / L unlocks it (camera keeps its direction in space)
}
static void enter_free(App& a) {
  if (a.fl) return;
  const auto& p = a.c.p;
  const double q = p.wormhole ? a.wh_l : a.cam.dist;
  a.ff_q0 = q; a.ff_th0 = a.cam.theta; a.ff_ph0 = a.cam.phi;
  a.ff = std::make_unique<freefly::FreeFly>(p.wormhole, q, a.cam.theta, a.cam.phi);
  a.ff->whp.rho = p.wh_rho; a.ff->whp.ellis = p.wh_ellis; a.ff->whp.a = p.wh_a; a.ff->whp.M = p.wh_M;  // the throat profile r(l) for the angular rate
  a.ff_limit = false;
}
static void leave_free(App& a) {  // back to the orbit view at the same place
  const bool wh = a.c.p.wormhole;
  if (wh) { a.wh_l = a.ff->q(); a.cam.dist = std::max(0.1, std::fabs(a.wh_l)); }
  else a.cam.dist = a.ff->q();
  a.cam.theta = a.ff->theta(); a.cam.phi = a.ff->phi();
  a.cam.clamp();
  a.ff.reset();
}
static void leave_flight(App& a) {
  const auto s = a.fl->state();
  a.cam.dist = s.r; a.cam.theta = s.theta; a.cam.phi = s.phi;
  a.cam.clamp();
  a.fl.reset();
  a.fmap.clear();
}
static void on_scroll(GLFWwindow* w, double, double dy) {
#ifdef BHS_IMGUI
  if (ui::wants_mouse()) return;
#endif
  auto* a = static_cast<App*>(glfwGetWindowUserPointer(w));
  if (a->fl || a->ff) return;  // in flight the wheel does nothing (the distance is a consequence of the trajectory)
  if (a->c.p.wormhole) {  // wormhole: the wheel moves the camera along l and goes THROUGH the throat (scrolling forward = towards and past l = 0)
    a->wh_l -= dy * 0.12 * std::max(std::fabs(a->wh_l), 0.4);
    a->wh_l = std::min(60.0, std::max(-60.0, a->wh_l));
    return;
  }
  a->cam.dist *= std::exp(-0.08 * dy);
  a->cam.clamp();
}
static void on_button(GLFWwindow* w, int b, int act, int) {
#ifdef BHS_IMGUI
  if (ui::wants_mouse() && act == GLFW_PRESS) return;
#endif
  auto* a = static_cast<App*>(glfwGetWindowUserPointer(w));
  if (b == GLFW_MOUSE_BUTTON_LEFT) { a->dragging = act == GLFW_PRESS; glfwGetCursorPos(w, &a->lastx, &a->lasty); }
}
static void on_cursor(GLFWwindow* w, double x, double y) {
#ifdef BHS_IMGUI
  if (ui::wants_mouse() && !static_cast<App*>(glfwGetWindowUserPointer(w))->dragging) return;
#endif
  auto* a = static_cast<App*>(glfwGetWindowUserPointer(w));
  if (a->dragging) {
    if (a->fl || a->ff) { a->look_dx += x - a->lastx; a->look_dy += y - a->lasty; }
    else { a->cam.phi -= (x - a->lastx) * 0.005; a->cam.theta -= (y - a->lasty) * 0.005; a->cam.clamp(); }
  }
  a->lastx = x; a->lasty = y;
}
static void on_key(GLFWwindow* w, int key, int, int act, int) {
#ifdef BHS_IMGUI
  if (key == GLFW_KEY_F1 && act == GLFW_PRESS) { static_cast<App*>(glfwGetWindowUserPointer(w))->ust.show = !static_cast<App*>(glfwGetWindowUserPointer(w))->ust.show; return; }
  if (ui::wants_keyboard()) return;
#endif
  if (act != GLFW_PRESS && act != GLFW_REPEAT) return;
  auto* a = static_cast<App*>(glfwGetWindowUserPointer(w));
  [[maybe_unused]] auto& p = a->c.p;
  const bool in_flight = a->fl != nullptr;
  // The only shortcuts: Esc (quit), F1 (hide the panel, above), F (enter / leave the ship) and, in flight, the ship's own keys. Everything else is in the panel.
  if (key == GLFW_KEY_ESCAPE) glfwSetWindowShouldClose(w, GLFW_TRUE);
  else if (key == GLFW_KEY_F && act == GLFW_PRESS) { if (in_flight) leave_flight(*a); else if (a->ff) leave_free(*a); else enter_flight(*a); }
  else if (a->ff) {  // free fly: its own keys
    if (key == GLFW_KEY_H && act == GLFW_PRESS) a->hud = !a->hud;
    else if (key == GLFW_KEY_R && act == GLFW_PRESS) a->ff->face_hole();
    else if (key == GLFW_KEY_BACKSPACE && act == GLFW_PRESS) { a->ff = std::make_unique<freefly::FreeFly>(a->c.p.wormhole, a->ff_q0, a->ff_th0, a->ff_ph0); }
    else if (key == GLFW_KEY_EQUAL || key == GLFW_KEY_KP_ADD) a->ust.free_speed = std::min(300.f, a->ust.free_speed * 1.25f);
    else if (key == GLFW_KEY_MINUS || key == GLFW_KEY_KP_SUBTRACT) a->ust.free_speed = std::max(0.1f, a->ust.free_speed / 1.25f);
  }
  else if (!in_flight) return;
  else if (key == GLFW_KEY_H && act == GLFW_PRESS) a->hud = !a->hud;
  else if (key == GLFW_KEY_Z && act == GLFW_PRESS) a->frozen = !a->frozen;
  else if (key == GLFW_KEY_BACKSPACE && act == GLFW_PRESS) { a->fl->reset(); a->frozen = false; }
  else if (key == GLFW_KEY_R && act == GLFW_PRESS) a->fl->face_hole();
  else if (key == GLFW_KEY_L && act == GLFW_PRESS) a->fl->inertial = !a->fl->inertial;
  else if (key == GLFW_KEY_C && act == GLFW_PRESS) a->fl->circularize();
  else if (key == GLFW_KEY_K && act == GLFW_PRESS) a->fl->orbital_controls = !a->fl->orbital_controls;
  else if (key == GLFW_KEY_COMMA) a->fl->timescale = std::max(0.05, a->fl->timescale / 1.25);
  else if (key == GLFW_KEY_PERIOD) a->fl->timescale = std::min(100.0, a->fl->timescale * 1.25);
  else if (key == GLFW_KEY_EQUAL || key == GLFW_KEY_KP_ADD) a->fl->level = std::min(6, a->fl->level + 1);
  else if (key == GLFW_KEY_MINUS || key == GLFW_KEY_KP_SUBTRACT) a->fl->level = std::max(0, a->fl->level - 1);
}

static int g_argc = 1;  // number of command-line arguments (1 = started with no options)
static int interactive(Cli& c) {
  App a;
  a.c = c;
  a.hud = c.hud;
  if (!glfwInit()) { std::fprintf(stderr, "glfwInit failed\n"); return 1; }
  glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
#ifdef __APPLE__
  glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 1);  // macOS stops at OpenGL 4.1 (core profile needs forward compatibility)
  glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
  const char* const kWindowTitle = "black-hole-sim v4.0 (Metal)";
#else
  glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 6);
  const char* const kWindowTitle = "black-hole-sim v4.0 (CUDA)";
#endif
  glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
  GLFWwindow* win = glfwCreateWindow(c.p.w > 1920 ? 1280 : c.p.w, c.p.w > 1920 ? 720 : c.p.h, kWindowTitle, nullptr, nullptr);
  if (!win) { std::fprintf(stderr, "could not create the OpenGL window\n"); return 1; }
  glfwMakeContextCurrent(win);
  glfwSwapInterval(c.vsync ? 1 : 0);
  if (!gl::load()) return 1;
  std::printf("GL %s | %s\n", gl::GetString(GL_VERSION), gl::GetString(GL_RENDERER));
  a.cam.theta = c.p.theta_deg * M_PI / 180.0; a.cam.phi = c.p.phi_deg * M_PI / 180.0; a.cam.dist = c.p.dist; a.cam.clamp();
  a.c.p.rin = -1.0;  // ISCO follows the spin
  // interactive budget: a legitimate ray needs < ~1000 steps; one ray that never terminates (rare float pathology, 2026-11-16 sweep: KN a = 0.5, Q = 0.5, r = 1.741, 320x180) holds the whole
  // kernel for max_steps x 60 us = 12 s at 200000. 10000 steps bound that to 0.6 s; such rays end as 'orbiting' (black) exactly as before.
  if (!c.max_steps_given) a.c.p.max_steps = std::min(a.c.p.max_steps, 10000);
#ifdef BHS_IMGUI
  { std::string n2; ensure_default_sky2(a.c, n2); a.ust.sky2_note = n2; }
  if (g_argc <= 1)  // started with the defaults: they are the Novikov-Thorne scenario (a = 0.9, i = 80, r = 40); highlight it so the panel says what is on screen
    for (int i = 0; i < ui::scenario_count(); ++i) if (std::strncmp(ui::scenario_title(i), "Novikov-Thorne and photon rings", 31) == 0) a.ust.scenario = i;
#endif
  if (c.mode == "flight") enter_flight(a);

  glfwSetWindowUserPointer(win, &a);
  glfwSetScrollCallback(win, on_scroll);
  glfwSetMouseButtonCallback(win, on_button);
  glfwSetCursorPosCallback(win, on_cursor);
  glfwSetKeyCallback(win, on_key);
#ifdef BHS_IMGUI
  const bool imgui_ok = ui::init(win);  // after our callbacks: the backend chains them
  if (!imgui_ok) std::fprintf(stderr, "ImGui: init failed (continuing without the panel)\n");
#endif

  GLuint tex = 0, fbo = 0;
  gl::CreateFramebuffers(1, &fbo);
  int w = 0, h = 0;
  auto make_tex = [&](int nw, int nh) {
    if (tex) { kcuda::gl_unregister(); gl::DeleteTextures(1, &tex); }
    w = nw; h = nh;
    gl::CreateTextures(GL_TEXTURE_2D, 1, &tex);
    gl::TextureStorage2D(tex, 1, GL_RGBA8, w, h);
    gl::NamedFramebufferTexture(fbo, GL_COLOR_ATTACHMENT0, tex, 0);
    std::string err;
    if (!kcuda::gl_register(tex, w, h, err)) { std::fprintf(stderr, "CUDA-GL interop failed: %s\n", err.c_str()); std::exit(1); }
  };
  auto last = Clock::now(), t_start = last, t_frame = last;
  int frames = 0, total = 0, k = 0;
  const int max_samples = c.samples_set ? c.p.samples : 128;  // progressive samples when the scene is still
  std::vector<double> key, key_prev;
  DebrisSim dsim;  // Level A: the cloud of --disk-model debris (the panel edits p.debris_*; the loop rebuilds, advances and uploads it)
  float ms = 0;
  double fps_smooth = 0;
  bool last_scaled = false;
  a.ust.res_mode = c.res_mode; a.ust.res_custom_h = c.res_custom_h;
  bool overlay_hud = false;  // true when ImGui draws the HUD at window resolution (otherwise the bitmap HUD at render resolution)
#ifdef BHS_IMGUI
  overlay_hud = imgui_ok;
#endif
  auto hud_string = [&]() -> std::string {  // the flight / orbit HUD text (the loop's current mode)
    auto& p = a.c.p;
    if (a.fl) {
      const auto s = a.fl->state();
      const auto cs = flight::center_shift(a.c.p.a, s, a.fl->basis(), kerr::isco(a.c.p.a), p.rout);
      return flight::hud_text(a.ff ? "FREE FLY" : "FLIGHT", a.c.p.a, s, a.fl->pilot().consts(), cs, flight::accel_level(a.fl->level), a.fl->timescale, a.fl->captured(), a.frozen, true);
    }
    const pilot::State s{p.dist, p.theta_deg * M_PI / 180.0, p.phi_deg * M_PI / 180.0, Vec3{p.beta[0], p.beta[1], p.beta[2]}, 0, 0};
    const auto cs = flight::center_shift(p.a, s, flight::Basis{}, kerr::isco(p.a), p.rout);
    return flight::hud_text(a.ff ? "FREE FLY" : "ORBIT", p.a, s, pilot::Consts{p.a, 0, 0, 0}, cs, 0, 0, false, false, false);
  };
#ifdef BHS_IMGUI
  auto apply_dump_requests = [&](const ui::Request& rq) {  // GRMHD playback (blend between snapshots / load): the same in every mode
    auto& p = a.c.p; (void)p;
        if (rq.blend) {
          std::string gerr;
          if (blend_step(a.bs, a.ust.dump_dir, rq.blend_idx, rq.blend_tau, gerr)) { a.c.p.a = kcuda::grmhd_spin(); ++a.dump_serial; }
          else std::fprintf(stderr, "GRMHD: %s\n", gerr.c_str());
        } else if (a.bs.active) { kcuda::grmhd_set_blend(-1.0, 2.0); a.bs.active = false; ++a.dump_serial; }  // stopped: back to the static snapshot idx0
        if (rq.load_dump) { std::string gerr; if (kcuda::grmhd_load(rq.dump_path, gerr)) { a.c.p.a = kcuda::grmhd_spin(); ++a.dump_serial; a.bs = BlendState{}; } else std::fprintf(stderr, "GRMHD: %s\n", gerr.c_str()); }
  };
#endif
  while (!glfwWindowShouldClose(win)) {
    glfwPollEvents();
#ifdef BHS_IMGUI
    if (imgui_ok) ui::new_frame();
#endif
    int fw, fh;
    glfwGetFramebufferSize(win, &fw, &fh);
    if (fw <= 0 || fh <= 0) { glfwWaitEvents(); continue; }
    if (fw != w || fh != h) make_tex(fw, fh);
    auto& p = a.c.p;
    const auto now = Clock::now();
    const double dt = std::min(0.1, std::chrono::duration<double>(now - t_frame).count());  // limits the jump after pauses
    t_frame = now;
    if (dt > 0) fps_smooth = fps_smooth == 0 ? 1.0 / dt : 0.9 * fps_smooth + 0.1 / dt;
    { const auto rs = bhs::resolution::render_size(bhs::resolution::Mode(std::clamp(a.ust.res_mode, 0, bhs::resolution::kModes - 1)), w, h, a.ust.res_custom_h); p.w = rs.first; p.h = rs.second; }
    const char* mode_name = "ORBIT";
    if (a.fl) {
      mode_name = "FLIGHT";
      // continuous keys -> thrust and camera rotation
      flight::Controls ct;
      auto down = [&](int k) { return glfwGetKey(win, k) == GLFW_PRESS; };
      ct.fwd = (down(GLFW_KEY_W) ? 1.0 : 0.0) - (down(GLFW_KEY_S) ? 1.0 : 0.0);
      ct.right = (down(GLFW_KEY_D) ? 1.0 : 0.0) - (down(GLFW_KEY_A) ? 1.0 : 0.0);
      ct.up = (down(GLFW_KEY_SPACE) ? 1.0 : 0.0) - (down(GLFW_KEY_LEFT_SHIFT) ? 1.0 : 0.0);
      ct.brake = down(GLFW_KEY_LEFT_CONTROL);
      const double roll = ((down(GLFW_KEY_E) ? 1.0 : 0.0) - (down(GLFW_KEY_Q) ? 1.0 : 0.0)) * 1.2 * dt;
      a.fl->look(a.look_dx * 0.003, -a.look_dy * 0.003, roll);  // drag right = look right; up = look up
      a.look_dx = a.look_dy = 0;
      a.fl->step(dt, ct, a.frozen);
      fill_flight_params(p, *a.fl);
    } else if (a.ff) {
      mode_name = "FREE FLY";
      auto down = [&](int k) { return glfwGetKey(win, k) == GLFW_PRESS; };
      freefly::Controls ct;
      ct.fwd = (down(GLFW_KEY_W) ? 1.0 : 0.0) - (down(GLFW_KEY_S) ? 1.0 : 0.0);
      ct.right = (down(GLFW_KEY_D) ? 1.0 : 0.0) - (down(GLFW_KEY_A) ? 1.0 : 0.0);
      ct.up = (down(GLFW_KEY_SPACE) ? 1.0 : 0.0) - (down(GLFW_KEY_LEFT_SHIFT) ? 1.0 : 0.0);
      const double roll = ((down(GLFW_KEY_E) ? 1.0 : 0.0) - (down(GLFW_KEY_Q) ? 1.0 : 0.0)) * 1.2 * dt;
      a.ff->speed = a.ust.free_speed; a.ff->scale_with_distance = a.ust.free_scale;
      a.ff->look(a.look_dx * 0.003, -a.look_dy * 0.003, roll); a.look_dx = a.look_dy = 0;
      a.ff->step(dt, ct);
      a.ff_limit = false;
      if (!p.wormhole) {  // horizon (and the cosmological horizon): the camera stops there, it can only move away
        const double qv = a.ff->q(), ok = kcuda::clamp_camera(p, qv, "static");
        if (std::abs(ok - qv) > 1e-9) { a.ff->set_q(ok); a.ff_limit = true; }
      }
      const double qv = a.ff->q();
      const auto lb = a.ff->local_basis();
      p.dist = p.wormhole ? std::max(0.1, std::fabs(qv)) : qv;
      if (p.wormhole) { p.wh_lc = qv; a.wh_l = qv; a.wh_l_seen = qv; }
      p.theta_deg = std::min(179.5, std::max(0.5, a.ff->theta() * 180.0 / M_PI)); p.phi_deg = a.ff->phi() * 180.0 / M_PI;
      p.beta[0] = p.beta[1] = p.beta[2] = 0.0;  // a ZAMO: at rest in the local frame
      const Vec3* v[3] = {&lb.fwd, &lb.right, &lb.up}; double* dst[3] = {p.fwd, p.right, p.up};
      for (int k = 0; k < 3; ++k) { dst[k][0] = v[k]->x; dst[k][1] = v[k]->y; dst[k][2] = v[k]->z; }
    } else {
      if (p.wormhole) {  // signed position along l: slider (p.wh_lc), wheel (a.wh_l), travel
        if (p.wh_lc != a.wh_l_seen) a.wh_l = p.wh_lc;  // the panel slider or a scenario changed it
        if (a.ust.wh_travel) { a.wh_l -= 5.0 * double(a.ust.wh_speed) * dt; if (a.wh_l < -30.0) a.wh_l = 30.0; }  // g_tt = -1: constant dl/dtau, so beta is constant along the fall
        p.wh_lc = a.wh_l; a.wh_l_seen = p.wh_lc; a.cam.dist = std::max(0.1, std::fabs(a.wh_l));
      } else a.cam.dist = kcuda::clamp_camera(p, a.cam.dist, a.c.observer);  // wheel / spin keys / metric changes can never put the camera inside the horizon (or beyond r_c)
      p.dist = a.cam.dist; p.theta_deg = a.cam.theta * 180.0 / M_PI; p.phi_deg = a.cam.phi * 180.0 / M_PI;
      apply_observer(p, a.c.observer);
      if (p.wormhole && a.ust.wh_travel) { p.beta[0] = -double(a.ust.wh_speed); p.beta[1] = p.beta[2] = 0.0; }  // moving towards decreasing l: aberration of the travelling observer
      for (int i = 0; i < 3; ++i) { p.fwd[i] = i == 0 ? -1 : 0; p.right[i] = i == 2 ? 1 : 0; p.up[i] = i == 1 ? -1 : 0; }
      if (p.wormhole && a.ust.wh_orbit_on) {  // free-fall geodesic: same pose as --wh-orbit, advanced in real time
        bhs::wh::Params wp; wp.rho = p.wh_rho; wp.a = p.wh_a; wp.M = p.wh_M; wp.ellis = p.wh_ellis;
        if (a.ust.wh_orbit_reset || std::fabs(a.wo.l) > 60.0 || a.ust.wh_tau > 120.0) {
          a.wo = bhs::whorbit::from_local(wp, a.ust.wh_orbit_v[0], a.ust.wh_orbit_v[1], a.ust.wh_orbit_v[2]);
          a.ust.wh_tau = 0.0; a.ust.wh_orbit_reset = false; a.wo_th0 = p.theta_deg; a.wo_ph0 = p.phi_deg;
        } else { bhs::whorbit::advance(wp, a.wo, dt * double(a.ust.wh_orbit_rate)); a.ust.wh_tau += dt * double(a.ust.wh_orbit_rate); }
        const auto pl = bhs::whorbit::plane_from(a.wo_th0 * M_PI / 180.0, a.wo_ph0 * M_PI / 180.0, double(a.ust.wh_orbit_v[3]) * M_PI / 180.0);
        const auto po = bhs::whorbit::pose(wp, pl, a.wo);
        p.wh_lc = po.l; a.wh_l = po.l; a.wh_l_seen = po.l; a.cam.dist = std::max(0.1, std::fabs(po.l)); p.dist = a.cam.dist;
        p.theta_deg = po.theta * 180.0 / M_PI; p.phi_deg = po.phi * 180.0 / M_PI;
        for (int k = 0; k < 3; ++k) p.beta[k] = po.beta[k];
        const double bn = std::sqrt(po.beta[0] * po.beta[0] + po.beta[1] * po.beta[1] + po.beta[2] * po.beta[2]);
        if (bn > 1e-9) {
          set_camera_basis(p, bhs::whorbit::camera_basis(po, double(a.ust.wh_orbit_v[2])));
        }
      }
    }
    if (p.model == 6) { std::string derr; if (dsim.sync(p, derr)) ++a.dump_serial; else if (!derr.empty()) { std::fprintf(stderr, "debris: %s\n", derr.c_str()); p.model = 0; p.nodisk = true; } }
    // everything that affects the image; any change (mouse, keys, spin, flight) restarts the accumulation
    key = {double(p.w), double(p.h), p.a, p.dist, p.theta_deg, p.phi_deg, p.exposure, p.sky_exposure, double(p.nodisk), double(p.nodoppler), double(p.noshift), double(p.uniform_disk), double(p.smooth_disk),
           double(int(p.prec)), double(p.nt), p.beta[0], p.beta[1], p.beta[2], double(int(p.tonemap)), p.bloom, p.beaming, p.clamp_lum, p.fcol, double(p.limb), double(p.expose_physical), p.edge_soft, p.edge_noise, p.hr, p.tau, p.flare,
           p.fwd[0], p.fwd[1], p.fwd[2], p.right[0], p.right[1], p.right[2], p.up[0], p.up[1], p.up[2], double(a.hud), p.glare, p.grain, p.vignette, p.chroma, double(p.denoise),
           p.charge, p.lambda, double(p.wormhole), double(p.wh_ellis), p.wh_lc, p.wh_rho, p.fov_deg, p.rin, p.rout, double(p.model), p.hr, p.tau, p.flare, p.turb, p.disk_time, double(p.slowlight),
           p.ne0, p.plasma_beta, p.theta_e_max, p.rhigh, p.munit, p.tb_lo, p.tb_hi, double(p.emission), double(p.electrons), double(p.hdr), double(a.dump_serial), p.debris_gain, p.sph_lo, p.sph_hi,
           double(p.wavefront), double(p.adaptive), double(p.debris_gridless), p.debris_radius,
           double(p.debris_rt), double(p.polarized), double(p.pol_view), p.grmhd_sigma_cut};
    const bool changed = key != key_prev;
    key_prev = key;
    // reduced resolution only while the scene changes (--move-scale); when it stops, it restarts accumulating at full resolution
    const bool scaled_now = changed && c.move_scale < 1.0;
    const bool restart = changed || last_scaled;
    last_scaled = scaled_now;
    kcuda::Params q = p;
    if (scaled_now) { q.w = std::max(16, int(p.w * c.move_scale)); q.h = std::max(16, int(p.h * c.move_scale)); }
    if (restart) { kcuda::set_size(q.w, q.h); kcuda::accum_reset(); k = 0; }
    const bool converged = k >= max_samples && !restart;
    if (!converged) {
      ms = kcuda::accum_sample(q, k++);
      kcuda::resolve(q);
      if (q.polarized && q.model == 2) {
        a.ust.evpa_gx = 36; a.ust.evpa_gy = 24;
        kcuda::download_evpa_grid(a.ust.evpa_gx, a.ust.evpa_gy, a.ust.evpa_grid, a.ust.pol_sum);
      } else {
        a.ust.pol_sum = kcuda::PolSummary{};
      }
      if (!overlay_hud) { std::string why; if (!kcuda::supported(q, why)) kcuda::hud_draw("!NOT AVAILABLE IN THIS RENDERER YET:\n!" + why, std::max(1, q.h / 540)); }
      if (a.hud && !overlay_hud) { const std::string t = hud_string(); kcuda::hud_draw(t, std::max(1, q.h / 540), true); }
    } else glfwWaitEventsTimeout(0.05);  // converged image: do not spend GPU
    if (a.snap) { a.snap = false; take_snapshot(p, a.c.observer); }
    kcuda::gl_copy();
    const bool scaled = kcuda::render_w() != w || kcuda::render_h() != h;
    gl::BlitNamedFramebuffer(fbo, 0, 0, 0, kcuda::render_w(), kcuda::render_h(), 0, h, w, 0, GL_COLOR_BUFFER_BIT, scaled && a.ust.res_smooth ? GL_LINEAR : GL_NEAREST);
#ifdef BHS_IMGUI
    if (imgui_ok) {
      if (a.ust.pol_evpa && p.polarized && p.model == 2 && a.ust.pol_sum.i_max > 0.0)
        ui::evpa_overlay(a.ust.evpa_grid, a.ust.evpa_gx, a.ust.evpa_gy, a.ust.pol_sum.i_max);
      a.ust.in_flight = a.fl != nullptr;
      if (a.ff) {
        ui::FreeInfo fi; fi.q = a.ff->q(); fi.theta_deg = a.ff->theta() * 180.0 / M_PI; fi.phi_deg = a.ff->phi() * 180.0 / M_PI; fi.wormhole = p.wormhole; fi.at_limit = a.ff_limit; fi.hud = a.hud;
        fi.speed = a.ust.free_speed * (a.ust.free_scale ? std::max(0.3, std::fabs(fi.q) / 10.0) : 1.0);
        apply_dump_requests(ui::animate(a.ust, p, dt));  // the disk / debris / GRMHD animation goes on in free fly
        const ui::FreeReq fr = ui::draw_free(a.ust, fps_smooth, fi);
        if (fr.face_hole) a.ff->face_hole();
        if (fr.reset) { const auto w0 = a.ff->whp; a.ff = std::make_unique<freefly::FreeFly>(p.wormhole, a.ff_q0, a.ff_th0, a.ff_ph0); a.ff->whp = w0; }
        if (fr.toggle_hud) a.hud = !a.hud;
        if (fr.leave) leave_free(a);
      } else if (a.fl) {
        ui::FlightInfo fi; { const auto s = a.fl->state(); fi.paused = a.frozen; fi.hud = a.hud; fi.view_free = a.fl->inertial; fi.orbital_controls = a.fl->orbital_controls; fi.assisting = a.fl->assist != flight::Flight::Assist::Off;
          fi.level = a.fl->level; fi.timescale = a.fl->timescale; fi.r = s.r; fi.speed = norm(s.beta); fi.v_radial = s.beta.x; fi.v_circ = a.fl->circular_speed(); fi.r_isco = kerr::isco(a.c.p.a); fi.assist = a.fl->assist_name();
          // orbit map: re-predict when the constants change (a thruster fired) and every 20 frames (the start of the path is the ship's position); the flown path every 0.1 s of real time
          auto& m = a.fmap; const auto& c0 = a.fl->pilot().consts();
          if (!m.have || m.frame++ % 20 == 0 || std::abs(c0.E - m.E) > 1e-12 || std::abs(c0.L - m.L) > 1e-12 || std::abs(c0.Q - m.Q) > 1e-12) { m.pv = bhs::orbit::predict(a.fl->pilot()); m.have = true; m.E = c0.E; m.L = c0.L; m.Q = c0.Q; }
          m.trail_clock += dt; if (m.trail_clock > 0.1 && !a.frozen) { m.trail_clock = 0; m.trail.push_back({s.r, s.theta, s.phi}); if (m.trail.size() > 900) m.trail.erase(m.trail.begin(), m.trail.begin() + 100); }
          fi.map = &m; fi.spin = a.c.p.a; fi.r_horizon = kerr::horizon(a.c.p.a); fi.r_photon = 2.0 * (1.0 + std::cos(2.0 / 3.0 * std::acos(-a.c.p.a))); fi.ship = {s.r, s.theta, s.phi}; }
        apply_dump_requests(ui::animate(a.ust, p, dt));  // ... and in flight
        const ui::FlightReq fr = ui::draw_flight(a.ust, fps_smooth, fi);
        if (fr.circularize) a.fl->circularize();
        if (fr.go_to) a.fl->go_to(fr.go_to_r);
        if (fr.cancel_assist) a.fl->cancel_assist();
        if (fr.toggle_orbital) a.fl->orbital_controls = !a.fl->orbital_controls;
        if (fr.reset) { a.fl->reset(); a.frozen = false; a.fmap.clear(); }
        if (fr.face_hole) a.fl->face_hole();
        if (fr.toggle_lock) a.fl->inertial = !a.fl->inertial;
        if (fr.toggle_pause) a.frozen = !a.frozen;
        if (fr.toggle_hud) a.hud = !a.hud;
        a.fl->level = std::min(6, std::max(0, a.fl->level + fr.level_delta));
        a.fl->timescale = std::min(100.0, std::max(0.05, a.fl->timescale * fr.timescale_mul));
        if (fr.leave) leave_flight(a);
      }
      else {
        ui::Camera uc{a.cam.theta * 180.0 / M_PI, a.cam.phi * 180.0 / M_PI, a.cam.dist};
        const ui::Camera uc0 = uc;
        ui::Perf perf{fps_smooth, double(ms), std::max(0, k), kcuda::render_w(), kcuda::render_h(), w, h};
        ui::Request rq = ui::draw(a.ust, p, uc, a.c.observer, a.c.cinematic, perf, dt);
        if (uc.theta_deg != uc0.theta_deg || uc.phi_deg != uc0.phi_deg || uc.dist != uc0.dist) { a.cam.theta = uc.theta_deg * M_PI / 180.0; a.cam.phi = uc.phi_deg * M_PI / 180.0; a.cam.dist = uc.dist; a.cam.clamp(); }
        if (rq.toggle_flight) enter_flight(a);
        if (rq.toggle_free) enter_free(a);
        if (rq.want_screenshot) a.snap = true;
        if (rq.toggle_cinematic) { a.c.cinematic = !a.c.cinematic; apply_cinematic(p, a.c.cinematic); }
        if (rq.apply_setup) {
          a.ust.wh_orbit_on = rq.setup.wh_orbit; for (int k = 0; k < 4; ++k) a.ust.wh_orbit_v[k] = rq.setup.wh_orbit_v[k]; a.ust.wh_orbit_reset = true;
          p = rq.setup.p; a.c.observer = rq.setup.observer; a.c.cinematic = rq.setup.cinematic; apply_cinematic(p, a.c.cinematic);
          a.cam.theta = rq.setup.cam.theta_deg * M_PI / 180.0; a.cam.phi = rq.setup.cam.phi_deg * M_PI / 180.0; a.cam.dist = rq.setup.cam.dist; a.cam.clamp();
          if (!rq.setup.grmhd.empty()) {
            std::string gerr;
            if (kcuda::grmhd_load(rq.setup.grmhd, gerr)) { p.a = kcuda::grmhd_spin(); ++a.dump_serial; a.bs = BlendState{}; a.ust.dump_dir = std::filesystem::path(rq.setup.grmhd).parent_path().string(); int idx = 0; std::sscanf(std::filesystem::path(rq.setup.grmhd).filename().string().c_str(), "mad_%d.bgm", &idx); a.ust.dump_idx = idx; }
            else { std::fprintf(stderr, "GRMHD: %s\n", gerr.c_str()); p.model = 0; p.nodisk = true; }
          }
        }
        apply_dump_requests(rq);
      }
      {  // HUD at window resolution on top of the scaled image
        std::string why;
        if (!kcuda::supported(q, why)) ui::hud_overlay("!NOT AVAILABLE IN THIS RENDERER YET:\n!" + why, false);
        else if (a.hud) ui::hud_overlay(hud_string(), true);
      }
      ui::render();
    }
#endif
#if !defined(__APPLE__)
    if (!c.dump_frame.empty() && c.autoexit && total + 1 >= c.autoexit) {
      std::vector<uint8_t> px(size_t(fw) * fh * 3), rgb(px.size());
      using PixelStoreFn = void (*)(unsigned, int); using ReadBufferFn = void (*)(unsigned); using ReadPixelsFn = void (*)(int, int, int, int, unsigned, unsigned, void*);
      const auto ps = reinterpret_cast<PixelStoreFn>(glfwGetProcAddress("glPixelStorei")); const auto rb = reinterpret_cast<ReadBufferFn>(glfwGetProcAddress("glReadBuffer")); const auto rp = reinterpret_cast<ReadPixelsFn>(glfwGetProcAddress("glReadPixels"));
      if (ps && rb && rp) { ps(0x0D05 /*GL_PACK_ALIGNMENT*/, 1); rb(0x0405 /*GL_BACK*/); rp(0, 0, fw, fh, 0x1907 /*GL_RGB*/, 0x1401 /*GL_UNSIGNED_BYTE*/, px.data()); }
      for (int y = 0; y < fh; ++y) std::memcpy(&rgb[size_t(y) * fw * 3], &px[size_t(fh - 1 - y) * fw * 3], size_t(fw) * 3);
      if (!png::write_file(c.dump_frame, png::encode_rgb(fw, fh, rgb))) std::fprintf(stderr, "error writing %s\n", c.dump_frame.c_str());
    }
#endif
    glfwSwapBuffers(win);
    ++frames; ++total;
    const double dtt = std::chrono::duration<double>(Clock::now() - last).count();
    if (dtt >= 0.5) {
      char t[320];
      const char* cap = a.fl && a.fl->captured() ? " | HORIZON: simulation paused" : "";
      std::snprintf(t, sizeof t, "black-hole-sim v4.0 " BHS_BACKEND_NAME " %s%s | %.0f fps | sample %.2f ms | N=%d | a=%.3f r=%.1f theta=%.0f %s %s %s bloom=%.2f beaming=%.2f%s%s%s",
                    mode_name, a.c.cinematic ? " [CINEMATIC: aesthetic, not physical]" : "", frames / dtt, ms, std::min(k, max_samples), p.a, p.dist, p.theta_deg,
                    prec_name(p.prec), p.nt ? "NT" : "newt", p.tonemap == kcuda::Tonemap::Aces ? "aces" : "reinhard", p.bloom, p.beaming,
                    p.nodoppler ? " | no Doppler" : "", p.nodisk ? " | no disk" : "", cap);
      if (p.denoise) std::snprintf(t + std::strlen(t), sizeof t - std::strlen(t), " | denoise OptiX");
      else if (!a.denoise_msg.empty()) std::snprintf(t + std::strlen(t), sizeof t - std::strlen(t), " | denoiser unavailable (N)");
      glfwSetWindowTitle(win, t);
      if (c.autoexit) std::printf("%s\n", t);
      frames = 0; last = Clock::now();
    }
    if (c.autoexit && total >= c.autoexit) {
      const double s = std::chrono::duration<double>(Clock::now() - t_start).count();
      std::printf("autoexit: %d frames in %.2f s = %.1f fps average (%dx%d, move-scale %.2f)\n", total, s, total / s, w, h, c.move_scale);
      break;
    }
  }
  kcuda::gl_unregister();
#ifdef BHS_IMGUI
  if (imgui_ok) ui::shutdown();
#endif
  glfwTerminate();
  return 0;
}

// ---------------------------------------------------------------- v1.0: offline routes
static bool load_route(const std::string& path, route::Route& r, std::string& err) {
  std::ifstream in(path);
  if (!in) { err = "could not open " + path; return false; }
  std::stringstream ss; ss << in.rdbuf();
  json::Value v;
  if (!json::parse(ss.str(), v, err)) return false;
  return route::from_json(v, r, err);
}

// parameters that are constant along the frame (spin, FOV, exposure, disk) from the route; t = middle of the frame
static void route_frame_params(const route::Route& r, int f, kcuda::Params& p) {
  const double t = (double(f) + 0.5) / r.fps;
  p.a = r.spin_value(t); p.fov_deg = r.fov_value(t); p.exposure = r.exposure_value(t);
  p.frame_index = f;
  const auto& d = r.disk;
  p.hr = d.hr; p.tau = d.tau; p.flare = d.flare; p.turb = d.turb; p.turb_scale = d.turb_scale; p.edge_soft = d.edge_soft; p.edge_noise = d.edge_noise;
  p.spot_r = d.spot_r; p.spot_phi_deg = d.spot_phi; p.spot_size = d.spot_size; p.spot_amp = d.spot_amp;
  p.flare_t = d.flare_t; p.flare_w = d.flare_w; p.flare_boost = d.flare_boost; p.slowlight = d.slowlight;
  p.rin = kerr::isco(p.a, true);
}

// parameters that vary inside the shutter: ship position and velocity, view orientation, disk time
static void route_time_params(const route::Route& r, const route::Trajectory& tr, double t, kcuda::Params& p) {
  const auto s = tr.at(t);
  p.dist = s.r; p.theta_deg = s.theta * 180.0 / M_PI; p.phi_deg = s.phi * 180.0 / M_PI;
  p.beta[0] = s.beta.x; p.beta[1] = s.beta.y; p.beta[2] = s.beta.z;
  Vec3 b[3];
  r.view_basis(t, s, b);  // v1.0b: with "lookat" the basis depends on the ship position
  double* dst[3] = {p.fwd, p.right, p.up};
  for (int k = 0; k < 3; ++k) { dst[k][0] = b[k].x; dst[k][1] = b[k].y; dst[k][2] = b[k].z; }
  p.disk_time = r.disk_time(t, s.t);
}

// one route frame: N jittered sub-pixel samples, each at its own instant inside the shutter; ends up in S.out/out16 (resolve)
static double render_route_frame(const route::Route& r, const route::Trajectory& tr, kcuda::Params p, int f, int N, double shutter) {
  route_frame_params(r, f, p);
  kcuda::set_size(p.w, p.h);  // before the reset: accum_reset only clears the area of the previous size (defect caught by the determinism selftest)
  kcuda::accum_reset();
  double ms = 0;
  for (int k = 0; k < N; ++k) {
    route_time_params(r, tr, route::sample_time(r.fps, f, k, N, shutter), p);
    ms += kcuda::accum_sample(p, k);
  }
  return ms + kcuda::resolve(p);
}

static std::string chunk_name(const std::string& dir, int ci, const std::string& codec) {
  char b[64]; std::snprintf(b, sizeof b, "chunk_%04d.%s", ci, codec == "prores" ? "mov" : "mp4");
  return dir + "/" + b;
}

static int route_main(Cli& c) {
  route::Route r; std::string err;
  if (!load_route(c.route_file, r, err)) { std::fprintf(stderr, "invalid route: %s\n", err.c_str()); return 1; }
  auto& p = c.p;
  if (!c.prec_set) { p.prec = kcuda::Precision::Float; p.tol = 2e-5; }
  if (!c.samples_set) p.samples = 64;
  const int N = p.samples, F = int(std::lround(r.seconds * r.fps));
  const auto traj = route::build_trajectory(r, 16);
  if (traj.captured) { std::fprintf(stderr, "the ship crosses the horizon at %.2f s of video: impossible route\n", traj.t_capture); return 1; }
  kcuda::set_size(p.w, p.h);
  if (!c.route_shot.empty()) {  // preview of one frame
    const int f = std::min(std::max(c.route_frame, 0), F - 1);
    const double ms = render_route_frame(r, traj, p, f, N, c.shutter);
    std::vector<uint8_t> rgb; kcuda::download_rgb(rgb);
    if (!png::write_file(c.route_shot, png::encode_rgb(p.w, p.h, rgb))) { std::fprintf(stderr, "error writing %s\n", c.route_shot.c_str()); return 1; }
    std::printf("route '%s': frame %d/%d, %d samples, shutter %.2f, %.1f ms -> %s\n", r.name.c_str(), f, F, N, c.shutter, ms, c.route_shot.c_str());
    return 0;
  }
  if (traj.acc_max > 0)  // v1.0b: report of the thrusts generated by the waypoints
  {
    double bmax = 0; for (const auto& q : traj.pts) bmax = std::max(bmax, std::sqrt(dot(q.beta, q.beta)));
    std::printf("waypoints: %zu; max proper thrust %.4g c/M, rms %.4g c/M; max position error %.3g M (proper length); max velocity beta = %.3f (gamma %.2f)\n", r.waypoints.size(), traj.acc_max, traj.acc_rms, traj.err_max, bmax, 1.0 / std::sqrt(1.0 - bmax * bmax));
    if (bmax > 0.7) std::printf("WARNING: relativistic speed (beta > 0.7): strong aberration and Doppler, stars turn into streaks; raise ship.timescale or space the waypoints further apart in time\n");
  }
  if (!c.route_exr.empty()) {  // v1.0b: linear HDR frames in EXR (average of the samples, before bloom/tone mapping); resumes by skipping the existing ones
    std::filesystem::create_directories(c.route_exr);
    const int l = c.last < 0 ? F - 1 : std::min(c.last, F - 1);
    int written = 0;
    for (int f = c.first; f <= l; ++f) {
      char nm[64]; std::snprintf(nm, sizeof nm, "frame_%05d.exr", f);
      const std::string path = c.route_exr + "/" + nm;
      if (std::filesystem::exists(path)) continue;
      render_route_frame(r, traj, p, f, N, c.shutter);
      std::vector<float> h4; kcuda::download_hdr(h4);
      std::vector<float> rgbf(size_t(p.w) * p.h * 3);
      for (size_t i = 0; i < size_t(p.w) * p.h; ++i) { rgbf[3 * i] = h4[4 * i]; rgbf[3 * i + 1] = h4[4 * i + 1]; rgbf[3 * i + 2] = h4[4 * i + 2]; }
      if (!sky::save_exr_rgb(path + ".tmp", rgbf.data(), p.w, p.h, &err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
      std::filesystem::rename(path + ".tmp", path); ++written;
    }
    std::printf("route '%s': %d new EXR frames (float32, linear) in %s (%d..%d)\n", r.name.c_str(), written, c.route_exr.c_str(), c.first, l);
    if (c.route_out.empty()) return 0;
  }
  if (c.route_out.empty()) { std::fprintf(stderr, "missing --route-out out.mp4 (or --route-frame N --route-shot f.png, or --route-exr DIR)\n"); return 1; }
  const std::string dir = c.workdir.empty() ? c.route_out + ".chunks" : c.workdir;
  std::filesystem::create_directories(dir);
  const int last = c.last < 0 ? F - 1 : std::min(c.last, F - 1);
  const int c0 = c.first / c.chunk, c1 = last / c.chunk;
  std::printf("route '%s': %d frames (%.1f s at %d fps), %dx%d, %d samples/frame, shutter %.2f, %s, chunks of %d, folder %s\n", r.name.c_str(), F, r.seconds, r.fps, p.w, p.h, N,
              c.shutter, c.codec.c_str(), c.chunk, dir.c_str());
  const auto t0 = Clock::now();
  int done_frames = 0;
  std::vector<uint16_t> rgb16;
  for (int ci = c0; ci <= c1; ++ci) {
    const int fa = ci * c.chunk, fb = std::min((ci + 1) * c.chunk, F) - 1;
    const std::string file = chunk_name(dir, ci, c.codec), marker = file + ".done";
    if (c.resume && std::filesystem::exists(marker)) { std::printf("  chunk %d (frames %d-%d): already done, skipped\n", ci, fa, fb); continue; }
    const std::string cmd = build_ffmpeg_pipe_cmd(c.codec, true, p.w, p.h, r.fps, c.crf16, p.hdr, file);
    FILE* ff = popen(cmd.c_str(), "w");
    if (!ff) { std::fprintf(stderr, "could not launch ffmpeg\n"); return 1; }
    for (int f = fa; f <= fb; ++f) {
      render_route_frame(r, traj, p, f, N, c.shutter);
      kcuda::download_rgb16(rgb16);
      if (std::fwrite(rgb16.data(), 2, rgb16.size(), ff) != rgb16.size()) { std::fprintf(stderr, "write to ffmpeg failed (frame %d)\n", f); pclose(ff); return 1; }
      ++done_frames;
      const double el = std::chrono::duration<double>(Clock::now() - t0).count();
      if (done_frames % 10 == 0 || f == fb) { std::printf("  frame %d/%d  (%.1f s, %.2f s/frame)\n", f + 1, F, el, el / done_frames); std::fflush(stdout); }
    }
    if (pclose(ff) != 0) { std::fprintf(stderr, "ffmpeg failed on chunk %d\n", ci); return 1; }
    std::ofstream(marker) << "ok\n";
  }
  if (c.first == 0 && last == F - 1) {  // concatenates without recompression
    const std::string list = dir + "/list.txt";
    { std::ofstream l(list); for (int ci = 0; ci <= (F - 1) / c.chunk; ++ci) l << "file '" << std::filesystem::absolute(chunk_name(dir, ci, c.codec)).string() << "'\n"; }
    char cmd[1536];
    std::snprintf(cmd, sizeof cmd, "ffmpeg -y -loglevel error -f concat -safe 0 -i \"%s\" -c copy \"%s\"", list.c_str(), c.route_out.c_str());
    if (std::system(cmd) != 0) { std::fprintf(stderr, "the concatenation failed\n"); return 1; }
    std::printf("video final: %s\n", c.route_out.c_str());
  }
  const double wall = std::chrono::duration<double>(Clock::now() - t0).count();
  std::printf("render+encode: %.1f s (%d frames rendered%s, %.2f s/frame)\n", wall, done_frames, c.resume ? " in this session" : "", done_frames ? wall / done_frames : 0.0);
  return 0;
}

// v1.0: offline routes. Determinism, equivalence with the interactive render, 16-bit output and motion blur.
static int selftest_v10(const Cli& c) {
  int bad = 0;
  auto check = [&](bool ok, const char* what, double v, double lim) {
    std::printf("  %-62s %.3e (limit %.1e) %s\n", what, v, lim, ok ? "" : "FAILED");
    bad += !ok;
  };
  auto mk = [&](const char* text) {
    json::Value v; std::string err; route::Route r;
    if (!json::parse(text, v, err) || !route::from_json(v, r, err)) { std::printf("  invalid test route: %s\n", err.c_str()); ++bad; }
    return r;
  };
  kcuda::Params base = c.p;
  base.w = 160; base.h = 90; base.prec = kcuda::Precision::Float; base.tol = 2e-5; base.use_sky = false; base.samples = 4;
  // 1. determinism: the same frame of the same route, twice, bit for bit; and equal to the interactive render with the same parameters
  {
    const auto r = mk(R"({"fps": 30, "seconds": 2, "spin": 0.9, "fov": 30, "exposure": 3, "ship": {"mode": "static", "r": 40, "theta": 75, "phi": 0}, "disk": {"time": {"mode": "rate", "rate": 0, "t0": 0}}})");  // disk time fixed at 0: since v4.0 the thin-disk pattern turns with the disk time
    const auto tr = route::build_trajectory(r, 16);
    std::vector<uint16_t> a, b, d;
    render_route_frame(r, tr, base, 5, 4, 0.0); kcuda::download_rgb16(a);
    render_route_frame(r, tr, base, 5, 4, 0.0); kcuda::download_rgb16(b);
    size_t diff = 0; for (size_t i = 0; i < a.size(); ++i) diff += a[i] != b[i];
    check(diff == 0, "same frame, same route, 2 renders: differing 16-bit values", double(diff), 0.5);
    kcuda::Params q = base; q.a = 0.9; q.fov_deg = 30; q.exposure = 3; q.dist = 40; q.theta_deg = 75; q.phi_deg = 0; q.samples = 4; q.frame_index = 5; q.rin = kerr::isco(0.9, true);
    kcuda::render(q); kcuda::download_rgb16(d);
    size_t d2 = 0; for (size_t i = 0; i < a.size(); ++i) d2 += a[i] != d[i];
    check(d2 == 0, "offline frame (shutter 0) = interactive render with the same parameters", double(d2), 0.5);
    // 2. 16 bit consistent with 8 bit (same value before quantising)
    std::vector<uint8_t> e;
    kcuda::download_rgb(e);
    size_t worst = 0;
    for (size_t i = 0; i < d.size(); ++i) { const long v8 = long(std::lround(double(d[i]) / 257.0)); worst = std::max<size_t>(worst, size_t(std::labs(v8 - long(e[i])))); }
    check(worst <= 1, "16 bit consistent with 8 bit (|round(v16/257) - v8| <= 1)", double(worst), 1.0);
  }
  // 3. motion blur: a fast orbit blurs with the shutter open; mean luminance preserved
  {
    const auto r = mk(R"({"fps": 30, "seconds": 2, "spin": 0.9, "fov": 30, "exposure": 3, "ship": {"mode": "orbit", "r": 10, "theta": 80, "phi": 0, "timescale": 300}})");
    const auto tr = route::build_trajectory(r, 16);
    auto mean_hdr = [&](double shutter, std::vector<float>* keep) {
      render_route_frame(r, tr, base, 10, 8, shutter);
      std::vector<float> h; kcuda::download_hdr(h);
      double s = 0; for (size_t i = 0; i < h.size(); i += 4) s += 0.2126 * h[i] + 0.7152 * h[i + 1] + 0.0722 * h[i + 2];
      if (keep) *keep = h;
      return s / (h.size() / 4);
    };
    std::vector<float> h0, h1;
    const double m0 = mean_hdr(0.0, &h0), m1 = mean_hdr(1.0, &h1);
    double dsum = 0, ssum = 0;
    for (size_t i = 0; i < h0.size(); ++i) { dsum += std::abs(h0[i] - h1[i]); ssum += std::abs(h0[i]); }
    check(dsum / ssum > 5e-3, "motion blur: shutter 1 differs from shutter 0 on a fast orbit", dsum / ssum, 5e-3);
    check(std::abs(m1 / m0 - 1.0) < 0.05, "motion blur preserves the mean luminance (+- 5 %)", m1 / m0, 0.05);
  }
  return bad;
}

// v2.2b: radio mode. Gas state and emission GPU vs core (torus + synchrotron), field angle, I ~ M scaling in the thin limit, Planck limit in the
// thick one and axisymmetry.
static int selftest_v22b(const Cli& c) {
  int bad = 0;
  auto check = [&](bool ok, const char* what, double v, double lim) {
    std::printf("  %-62s %.3e (limit %.1e) %s\n", what, v, lim, ok ? "" : "FAILED");
    bad += !ok;
  };
  kcuda::Params base = c.p;
  base.a = 0.9; base.model = 1; base.torus_rin = 7.0; base.torus_rmax = 12.0; base.torus_gamma = 4.0 / 3.0; base.ne0 = 1e5; base.plasma_beta = 3.0;
  base.theta_e_max = 20.0; base.nu_ghz = 230.0; base.mbh = 6.5e9; base.prec = kcuda::Precision::Float; base.tol = 2e-5; base.use_sky = false;
  torus::Torus tt;
  if (!torus::make(base.a, base.torus_rin, base.torus_rmax, base.torus_gamma, tt)) { check(false, "torus::make failed", 1.0, 0.5); return bad; }
  // 1. gas state and emission: GPU (double) vs core
  {
    std::vector<double> in;
    uint32_t h = 777u;
    auto rnd = [&]() { h = h * 1664525u + 1013904223u; return double(h >> 8) / 16777216.0; };
    int n = 0;
    while (n < 1500) {
      const double r = 8.0 + 20.0 * rnd(), mu = (rnd() - 0.5) * 0.7, L = (rnd() - 0.5) * 12.0;
      if (tt.density(r, std::acos(mu)) < 1e-4) continue;
      in.insert(in.end(), {r, mu, L}); ++n;
    }
    std::vector<kcuda::TorusPoint> g;
    kcuda::torus_batch(base, in, g);
    double wrho = 0, wB = 0, wj = 0, wa = 0, wth = 0; int used = 0;
    for (size_t i = 0; i < g.size(); ++i) {
      if (g[i].rho <= 0) continue;  // GPU refused (thE < 0.3)
      const double r = in[3 * i], th = std::acos(in[3 * i + 1]);
      const double hh = tt.enthalpy(r, th), rho = tt.density(r, th), thI = tt.theta_ion(r, th);
      const double thE = base.theta_e_max * (hh - 1.0) / (tt.h_max - 1.0);
      const double ne = base.ne0 * rho, P = ne * synch::kC * synch::kC * (synch::kMp * thI + synch::kMe * thE), B = std::sqrt(8.0 * M_PI * P / base.plasma_beta);
      const double nu_em = base.nu_ghz * 1e9 / g[i].g;
      const double j = synch::j_I(ne, thE, B, g[i].sinB, nu_em), al = synch::alpha_nu(ne, thE, B, g[i].sinB, nu_em);
      wrho = std::max(wrho, std::abs(g[i].rho - rho) / rho); wth = std::max(wth, std::abs(g[i].thE - thE) / thE); wB = std::max(wB, std::abs(g[i].B - B) / B);
      if (j > GPU_LIM(1e-300, 1e-30)) { const double ej = std::abs(g[i].j - j) / j, ea = std::abs(g[i].alpha - al) / al; if (std::getenv("BHS_DEBUG") && (ej > 1e-2 || ea > 1e-2)) std::printf("   r=%.3f mu=%.3f L=%.3f: j gpu %.3e ref %.3e | alpha gpu %.3e ref %.3e | thE %.3f B %.3e\n", in[3 * i], in[3 * i + 1], in[3 * i + 2], g[i].j, j, g[i].alpha, al, thE, B); wj = std::max(wj, ej); wa = std::max(wa, ea); }
      ++used;
    }
    check(used > 200 && wrho < GPU_LIM(1e-9, 5e-4) && wth < GPU_LIM(1e-9, 5e-4), "density and Theta_e GPU vs core (double)", std::max(wrho, wth), GPU_LIM(1e-9, 5e-4));
    check(wB < GPU_LIM(1e-9, 5e-4), "magnetic field B GPU vs core", wB, GPU_LIM(1e-9, 5e-4));
    check(wj < GPU_LIM(1e-6, 5e-3) && wa < GPU_LIM(1e-6, 5e-3), "emissivity j and absorption alpha GPU vs core (same g and sinB)", std::max(wj, wa), GPU_LIM(1e-6, 5e-3));
    {  // v2.2b3: the same with the Leung fit (K_2 by A&S polynomial in double vs std::cyl_bessel_k)
      kcuda::Params bl = base; bl.emission = 1; bl.theta_e_min = 0.5;
      std::vector<kcuda::TorusPoint> gl; kcuda::torus_batch(bl, in, gl);
      double wjl = 0, wal = 0, jmx = 0; int ul = 0;
      for (auto& q : gl) jmx = std::max(jmx, q.j);
      for (size_t i = 0; i < gl.size(); ++i) {
        if (gl[i].rho <= 0) continue;
        const double r = in[3 * i], th = std::acos(in[3 * i + 1]), hh = tt.enthalpy(r, th), rho = tt.density(r, th), thI = tt.theta_ion(r, th);
        const double thE = base.theta_e_max * (hh - 1.0) / (tt.h_max - 1.0);
        const double ne = base.ne0 * rho, P = ne * synch::kC * synch::kC * (synch::kMp * thI + synch::kMe * thE), B = std::sqrt(8.0 * M_PI * P / base.plasma_beta);
        const double nu_em = base.nu_ghz * 1e9 / gl[i].g;
        const double j = synch::j_I_leung(ne, thE, B, gl[i].sinB, nu_em), al = synch::alpha_nu(ne, thE, B, gl[i].sinB, nu_em, 1);
        if (j > 1e-12 * jmx) { wjl = std::max(wjl, std::abs(gl[i].j - j) / j); wal = std::max(wal, std::abs(gl[i].alpha - al) / al); ++ul; }
      }
      check(ul > 100 && wjl < GPU_LIM(2e-6, 2e-3) && wal < GPU_LIM(2e-6, 2e-3), "Leung: j and alpha GPU (polynomial K_2) vs core (cyl_bessel_k)", std::max(wjl, wal), GPU_LIM(2e-6, 2e-3));
    }
    // the production path (float) vs the reference one (double), at the same points
    std::vector<kcuda::TorusPoint> gf;
    kcuda::torus_batch(base, in, gf, true);
    double frho = 0, fB = 0, fj = 0, fa = 0, jmax_d = 0; int nf = 0, miss = 0;
    for (auto& q : g) jmax_d = std::max(jmax_d, q.j);
    for (size_t i = 0; i < g.size(); ++i) {
      if (g[i].rho <= 0) continue;
      if (gf[i].rho <= 0) { ++miss; continue; }
      frho = std::max(frho, std::abs(gf[i].rho - g[i].rho) / g[i].rho); fB = std::max(fB, std::abs(gf[i].B - g[i].B) / g[i].B);
      if (g[i].j > 1e-12 * jmax_d) {  // below this the float underflows (j ~ 1e-71 ... 1e-166, ~1e-53 of the maximum) and nothing affects an image
        fj = std::max(fj, std::abs(gf[i].j - g[i].j) / g[i].j); fa = std::max(fa, std::abs(gf[i].alpha - g[i].alpha) / g[i].alpha);
      }
      ++nf;
    }
    std::printf("    float vs double: %d points (%d refused only in float); max error: rho %.1e, B %.1e, j %.1e, alpha %.1e\n", nf, miss, frho, fB, fj, fa);
    check(nf > 200 && miss <= nf / 100 && frho < 1e-3 && fB < 1e-3 && fj < 5e-3 && fa < 5e-3, "float path (production) vs double (reference)", std::max({frho, fB, fj, fa}), 5e-3);
  }
  // 2. field angle: for a photon with L = 0 the ZAMO momentum has no phi component, so in the gas (which moves at gamma along phi)
  //    cos(theta_B) = -v and sin(theta_B) = 1/gamma, gamma = alpha u^t
  {
    std::vector<double> in;
    for (double r : {9.0, 12.0, 16.0}) in.insert(in.end(), {r, 0.0, 0.0});
    std::vector<kcuda::TorusPoint> g;
    kcuda::torus_batch(base, in, g);
    double worst = 0;
    for (size_t i = 0; i < g.size(); ++i) {
      const double r = in[3 * i], a = base.a, Sig = r * r, Del = r * r - 2 * r + a * a, A = (r * r + a * a) * (r * r + a * a) - a * a * Del;
      const auto u = tt.four_velocity(r, M_PI / 2);
      const double gamma = std::sqrt(Sig * Del / A) * u.ut;
      worst = std::max(worst, std::abs(g[i].sinB * gamma - 1.0));
    }
    check(worst < GPU_LIM(1e-9, 1e-6), "L = 0: sin(theta_B) = 1/gamma (aberration of the toroidal field)", worst, GPU_LIM(1e-9, 1e-6));
  }
  {  // v2.2b3: angular scale and flux in Jy. a = 0: |b| = r sin(alpha_loc)/sqrt(1-2/r) exact (Schwarzschild, static observer)
    kcuda::Params q = base; q.a = 0.0; q.dist = 150.0; q.theta_deg = 40.0; q.fov_deg = 12.0; q.w = 32; q.h = 32; q.rout = 16.0; q.prec = kcuda::Precision::Float; q.ne0 = 1e2; q.samples = 1;
    std::vector<double> I, ab; kcuda::radio_image(q, 1, I, ab);
    const double th = std::tan(0.5 * q.fov_deg * M_PI / 180.0); double worst = 0;
    for (int j = 0; j < q.h; ++j) for (int i = 0; i < q.w; ++i) {
      const double x = (2.0 * (i + 0.5) / q.w - 1.0) * th, y = (1.0 - 2.0 * (j + 0.5) / q.h) * th;
      const double sa = std::sqrt((x * x + y * y) / (1 + x * x + y * y)), bex = q.dist * sa / std::sqrt(1.0 - 2.0 / q.dist);
      const double bgot = std::hypot(ab[2 * (size_t(j) * q.w + i)], ab[2 * (size_t(j) * q.w + i) + 1]);
      worst = std::max(worst, std::fabs(bgot - bex) / std::max(bex, 1e-9));
    }
    check(worst < 1e-6, "radio-cal: |(alpha,beta)| = r sin(a_loc)/sqrt(1-2/r) (a = 0)", worst, 1e-6);
  }
  {  // flux in the thin limit: F ~ M^3 / D^2 (I ~ M by the path, dOmega ~ M^2/D^2)
    kcuda::Params q = base; q.dist = 150.0; q.theta_deg = 17.0; q.fov_deg = 12.0; q.w = 48; q.h = 48; q.rout = 16.0; q.prec = kcuda::Precision::Float; q.ne0 = 1e2; q.samples = 1;
    auto flux = [&](double mbh, double D_cm) { kcuda::Params r = q; r.mbh = mbh; return radio_measure(r, 1, D_cm).flux_jy; };
    const double F1 = flux(1e9, 3e24), F2 = flux(2e9, 3e24), F3 = flux(1e9, 6e24);
    check(std::fabs(F2 / F1 / 8.0 - 1.0) < 2e-3, "radio-cal: F(2M)/F(M) = 8 (thin limit)", F2 / F1, 8.0);
    check(std::fabs(F3 / F1 / 0.25 - 1.0) < 1e-9, "radio-cal: F(2D)/F(D) = 1/4", F3 / F1, 0.25);
  }
  // 3. image: rays from a distant camera
  kcuda::Params ip = base;
  ip.dist = 150.0; ip.theta_deg = 17.0; ip.fov_deg = 12.0; ip.rout = 16.0; ip.prec = kcuda::Precision::Float;
  const double tan_half = std::tan(0.5 * ip.fov_deg * M_PI / 180.0);
  std::vector<double> rays;
  for (int j = 0; j < 24; ++j) for (int i = 0; i < 24; ++i) {
    const double x = (2.0 * (i + 0.5) / 24 - 1.0) * tan_half, y = (1.0 - 2.0 * (j + 0.5) / 24) * tan_half, nrm = std::sqrt(1 + x * x + y * y);
    rays.insert(rays.end(), {1.0 / nrm, y / nrm, -x / nrm});
  }
  auto total = [&](const kcuda::Params& q, std::vector<double>* keep = nullptr) {
    std::vector<double> I; kcuda::radio_intensity_batch(q, rays, I);
    double s = 0; for (double v : I) s += v;
    if (keep) *keep = I;
    return s;
  };
  {  // thin limit: I ~ M (path length in cm ~ GM/c^2) without absorption
    kcuda::Params a1 = ip, a2 = ip; a1.ne0 = 1e2; a2.ne0 = 1e2; a1.mbh = 1e9; a2.mbh = 2e9;
    const double r = total(a2) / total(a1);
    check(total(a1) > 0 && std::abs(r - 2.0) < 0.02, "thin limit (ne0 = 1e2): I(2 M) / I(M) = 2 (path length)", r, 2.0);
  }
  {  // thick limit: T_b = I c^2 / (2 k nu^2) <= g T_e,max with g <~ 2 (black body by Kirchhoff)
    kcuda::Params th = ip; th.ne0 = 1e9;
    std::vector<double> I; total(th, &I);
    double tbmax = 0; for (double v : I) tbmax = std::max(tbmax, synch::brightness_temperature(v, th.nu_ghz * 1e9));
    const double Te_max = th.theta_e_max * synch::kMe * synch::kC * synch::kC / synch::kKb;
    check(tbmax > 0.1 * Te_max && tbmax < 2.0 * Te_max, "thick limit (ne0 = 1e9): 0.1 T_e,max < T_b,max < 2 T_e,max (Planck)", tbmax / Te_max, 2.0);
  }
  {  // axisymmetry: rotating the camera in azimuth does not change the image
    kcuda::Params b1 = ip, b2 = ip; b2.phi_deg = 100.0;
    std::vector<double> I1, I2; total(b1, &I1); total(b2, &I2);
    double d = 0, s = 0; for (size_t i = 0; i < I1.size(); ++i) { d += std::abs(I1[i] - I2[i]); s += I1[i]; }
    check(s > 0 && d / s < 2e-3, "axisymmetry: camera at phi = 0 and 100 degrees, equal images", d / s, 2e-3);
  }
  {  // Doppler beaming: in the thin limit the approaching side (left, x < 0) is brighter
    kcuda::Params dp = ip; dp.ne0 = 1e2;
    std::vector<double> I; total(dp, &I);
    double L = 0, R = 0;
    for (int j = 0; j < 24; ++j) for (int i = 0; i < 24; ++i) (i < 12 ? L : R) += I[size_t(j) * 24 + i];
    check(L > 1.2 * R, "Doppler beaming: approaching side brighter (> 1.2x)", L / R, 1.2);
  }
  return bad;
}

// v2.2f: GRMHD reader. Needs a real .bgm (BHS_GRMHD_TEST or $BHS_DATA/bgm/MAD_a0_5500.bgm); skipped without it.
static int selftest_v22f(const Cli& c) {
  int bad = 0;
  auto check = [&](bool ok, const char* what, double v, double lim) {
    std::printf("  %-62s %.3e (limit %.1e) %s\n", what, v, lim, ok ? "" : "FAILED");
    bad += !ok;
  };
  const char* env = std::getenv("BHS_GRMHD_TEST");
  const std::string path = env ? env : bhs_data("/bgm/MAD_a0_5500.bgm");
  grmhd::Field f; std::string err;
  if (!grmhd::load_bgm(path, f, err)) { std::printf("  (skipped: %s)\n", err.c_str()); return 0; }
  std::string e2;
  if (!kcuda::grmhd_loaded() && !kcuda::grmhd_load(path, e2)) { std::printf("  (skipped: %s)\n", e2.c_str()); return 0; }
  kcuda::Params p = c.p;
  p.model = 2; p.a = f.h.a; p.prec = kcuda::Precision::Float; p.tol = 2e-5; p.mbh = 6.5e9; p.nu_ghz = 230.0; p.use_sky = false;
  const auto fm = f.h.fmks();
  // 0. inverse FMKS map on the device: (r, mu = cos theta(X1, X2)) -> X2, error in cell fractions
  {
    std::vector<double> in, X2e; std::vector<double> X1e;
    for (int i = 4; i < int(f.h.n1) - 4; i += 9) for (int j = 3; j < int(f.h.n2) - 3; j += 5) {
      const double X1 = f.h.startx1 + (i + 0.5) * f.h.dx1, X2 = (j + 0.5) * f.h.dx2;
      in.insert(in.end(), {std::exp(X1), std::cos(fm.theta(X1, X2))}); X1e.push_back(X1); X2e.push_back(X2);
    }
    std::vector<float> g;
    kcuda::grmhd_map_batch(p, in, g);
    double w1 = 0, w2 = 0, worst_theta = 0;
    for (size_t n = 0; n < X2e.size(); ++n) { w1 = std::max(w1, std::abs(g[2 * n] - X1e[n]) / f.h.dx1); w2 = std::max(w2, std::abs(g[2 * n + 1] - X2e[n]) / f.h.dx2); }
    (void)worst_theta;
    check(w1 < 1e-2 && w2 < 1e-2, "inverse FMKS map on the device: error in X1 and X2 (in cell fractions)", std::max(w1, w2), 1e-2);
  }
  // 0b. (v2.2h) LUT + 2 Newton vs exact 40-iteration bisection, with dense points next to the poles (X2 in [0, 0.02] and [0.98, 1]) and over the whole r range
  {
    std::vector<double> in; std::vector<double> X1e;
    uint32_t hh = 2024u;
    auto u01 = [&]() { hh = hh * 1664525u + 1013904223u; return ((hh >> 8) & 0xFFFFFF) / double(0x1000000); };
    for (int n = 0; n < 6000; ++n) {
      const double X1 = f.h.startx1 + (0.01 + 0.98 * u01()) * f.h.n1 * f.h.dx1;
      const double w = u01(), X2 = n % 3 == 0 ? 0.02 * w : n % 3 == 1 ? 1.0 - 0.02 * w : 0.02 + 0.96 * w;
      in.insert(in.end(), {std::exp(X1), std::cos(fm.theta(X1, X2))});
    }
    std::vector<float> gl, ge;
    kcuda::Params pe = p; pe.theta_lut = false;
    kcuda::grmhd_map_batch(p, in, gl);
    kcuda::grmhd_map_batch(pe, in, ge);
    double w2 = 0;
    for (size_t n = 0; n < in.size() / 2; ++n) w2 = std::max(w2, std::abs(double(gl[2 * n + 1]) - ge[2 * n + 1]) / f.h.dx2);
    check(w2 < 2e-2, "LUT + 2 Newton vs exact bisection (X2, with points near the poles; cell fraction)", w2, 2e-2);
  }
  // 1. at the cell centres the texture returns the stored values (direct FMKS map on the host, inverse on the device)
  {
    std::vector<double> in; std::vector<std::array<int, 3>> cells;
    uint32_t h = 31337u;
    auto rnd = [&](uint32_t n) { h = h * 1664525u + 1013904223u; return (h >> 8) % n; };
    for (int n = 0; n < 2000; ++n) {
      const int i = 2 + int(rnd(f.h.n1 - 4)), j = 2 + int(rnd(f.h.n2 - 4)), k = int(rnd(f.h.n3));
      const double X1 = f.h.startx1 + (i + 0.5) * f.h.dx1, X2 = (j + 0.5) * f.h.dx2, r = std::exp(X1), th = fm.theta(X1, X2), ph_ks = (k + 0.5) * f.h.dx3;
      // the sampler takes phi_BL; the dump stores phi_KS = phi_BL + a/(r+ - r-) ln((r - r+)/(r - r-)) (a = 0: identical)
      double ph = ph_ks;
      if (f.h.a != 0.0) { const double sq = std::sqrt(std::max(0.0, 1.0 - f.h.a * f.h.a)), rp = 1.0 + sq, rm = 1.0 - sq; if (r > rp) ph -= f.h.a / (rp - rm) * std::log((r - rp) / (r - rm)); }
      // mu = cos(theta) in float loses precision near the poles (acosf: d(theta) ~ sqrt(2 eps) ~ 4e-4 rad ~ 0.04 cell): outside the strict test |cos theta| > 0.995
      if (std::abs(std::cos(th)) > 0.995) { --n; continue; }
      in.insert(in.end(), {r, std::cos(th), ph}); cells.push_back({i, j, k});
    }
    std::vector<float> g;
    kcuda::grmhd_sample_batch(p, in, g);
    double wr = 0, wb = 0, wu = 0;
    for (size_t n = 0; n < cells.size(); ++n) {
      const auto [i, j, k] = cells[n];
      for (int v = 0; v < 4; ++v) { const double s = f.at(i, j, k, v), t = g[12 * n + v]; wr = std::max(wr, std::abs(t - s) / (std::abs(s) + 1e-30)); }
      for (int v = 4; v < 8; ++v) wu = std::max(wu, double(std::abs(g[12 * n + v] - f.at(i, j, k, v))));
      for (int v = 8; v < 12; ++v) wb = std::max(wb, double(std::abs(g[12 * n + v] - f.at(i, j, k, v))));
    }
    check(wr < 1e-4, "cell centres (hardware filter): rho, theta_i, |b|, beta = stored values (rel.)", wr, 1e-4);
    check(wu < 1e-5 && wb < 1e-5, "cell centres: u^mu and bhat^mu = stored values (abs.)", std::max(wu, wb), 1e-5);
    std::printf("    (2000 cells outside |cos theta| > 0.995; the inversion of theta(X2) needs ~40 iterations: with 14 there was 0.017 cells of error near the pole)\n");
  }
  // 2. invariants at arbitrary (interpolated) points: u.u = -1, b.u = 0, b.b = 1 with the KS metric
  {
    std::vector<double> in;
    uint32_t h = 4242u;
    auto rr = [&]() { h = h * 1664525u + 1013904223u; return double(h >> 8) / 16777216.0; };
    for (int n = 0; n < 3000; ++n) in.insert(in.end(), {2.2 + 40.0 * rr(), 1.8 * rr() - 0.9, 6.2831853 * rr()});
    std::vector<float> g;
    kcuda::grmhd_sample_batch(p, in, g);
    double wuu = 0, wbu = 0, wbb = 0; int used = 0;
    for (size_t n = 0; n < in.size() / 3; ++n) {
      const float* q = &g[12 * n];
      if (!std::isfinite(q[0])) continue;
      const double r = in[3 * n], mu = in[3 * n + 1], a = f.h.a, s2 = 1 - mu * mu, S = r * r + a * a * mu * mu, z = 2 * r / S;
      double G[4][4] = {};
      G[0][0] = -1 + z; G[0][1] = G[1][0] = z; G[0][3] = G[3][0] = -a * s2 * z; G[1][1] = 1 + z; G[1][3] = G[3][1] = -a * s2 * (1 + z); G[2][2] = S; G[3][3] = s2 * (S + a * a * s2 * (1 + z));
      auto dotg = [&](const float* x, const float* y) { double s = 0; for (int i2 = 0; i2 < 4; ++i2) for (int j2 = 0; j2 < 4; ++j2) s += G[i2][j2] * double(x[i2]) * double(y[j2]); return s; };
      wuu = std::max(wuu, std::abs(dotg(q + 4, q + 4) + 1.0)); wbu = std::max(wbu, std::abs(dotg(q + 8, q + 4))); wbb = std::max(wbb, std::abs(dotg(q + 8, q + 8) - 1.0));
      ++used;
    }
    check(used > 1000 && wuu < 1e-4 && wbu < 1e-4 && wbb < 1e-4, "interpolated: u.u = -1, b.u = 0, b.b = 1 (KS metric, max error)", std::max({wuu, wbu, wbb}), 1e-4);
    std::printf("    (%d points inside the grid; u.u %.1e, b.u %.1e, b.b %.1e)\n", used, wuu, wbu, wbb);
  }
  // 3. photon null condition in Kerr-Schild along real rays: g^{mu nu} p_mu p_nu = 0 (validates p_r^KS, p_theta, Mino derivatives and the sign of tau')
  {
    kcuda::Params ip = p; ip.dist = 100.0; ip.theta_deg = 60.0; ip.fov_deg = 10.0; ip.rout = 16.0;
    const double tan_half = std::tan(0.5 * ip.fov_deg * M_PI / 180.0);
    std::vector<double> rays;
    for (int j = 0; j < 16; ++j) for (int i = 0; i < 16; ++i) {
      const double x = (2.0 * (i + 0.5) / 16 - 1.0) * tan_half, y = (1.0 - 2.0 * (j + 0.5) / 16) * tan_half, nrm = std::sqrt(1 + x * x + y * y);
      rays.insert(rays.end(), {1.0 / nrm, y / nrm, -x / nrm});
    }
    std::vector<double> ne;
    kcuda::grmhd_null_batch(ip, rays, ne);
    double worst = 0; int nz = 0;
    for (double v : ne) { worst = std::max(worst, v); nz += v > 0; }
    check(nz > 100 && worst < 5e-3, "photon null condition in KS along 256 rays (max |g^{mn} p_m p_n| / p_t^2)", worst, 5e-3);
  }
  // 4. END-TO-END ORACLE: the analytic torus (--disk-model torus, Boyer-Lindquist, v2.2b) against the SAME torus written by tools/make_torus_dump.py
  //    into a .bgm (FMKS, Kerr-Schild) and read by the GRMHD reader. Apart from the discretisation, it has to give the same specific intensity per ray.
  {
    const char* envs = std::getenv("BHS_GRMHD_SYNTH");
    const std::string spath = envs ? envs : bhs_data("/bgm/torus_a0_synth.bgm");
    grmhd::Field fs; std::string es;
    if (!grmhd::load_bgm(spath, fs, es)) { std::printf("  (torus oracle: skipped, %s is missing: uv run --with numpy python -I tools/make_torus_dump.py %s 7 12 20 3)\n", spath.c_str(), spath.c_str()); return bad; }
    std::string e4;
    if (!kcuda::grmhd_load(spath, e4)) { std::printf("  (skipped: %s)\n", e4.c_str()); return bad; }
    torus::Torus tt;
    if (!torus::make(0.0, 7.0, 12.0, 4.0 / 3.0, tt)) { check(false, "torus::make", 1.0, 0.5); return bad; }
    const double ne0 = 3e4, L = 1.476625e5 * 6.5e9, thI_max = (4.0 / 3.0 - 1.0) / (4.0 / 3.0) * (tt.h_max - 1.0);
    kcuda::Params base2 = c.p;
    base2.a = 0.0; base2.prec = kcuda::Precision::Float; base2.tol = 2e-5; base2.use_sky = false; base2.dist = 150.0; base2.theta_deg = 17.0; base2.fov_deg = 14.0; base2.rout = 16.0;
    base2.mbh = 6.5e9; base2.nu_ghz = 230.0;
    kcuda::Params pt = base2, pg = base2;
    pt.model = 1; pt.torus_rin = 7.0; pt.torus_rmax = 12.0; pt.ne0 = ne0; pt.plasma_beta = 3.0; pt.theta_e_max = 20.0; pt.torus_step = 0.3;
    pg.model = 2; pg.munit = ne0 * (synch::kMp + synch::kMe) * L * L * L; pg.electrons = 2; pg.th_e_ratio = 20.0 / thI_max; pg.grmhd_step = 0.02;
    const double tan_half = std::tan(0.5 * base2.fov_deg * M_PI / 180.0);
    std::vector<double> rays;
    for (int j = 0; j < 32; ++j) for (int i = 0; i < 32; ++i) {
      const double x = (2.0 * (i + 0.5) / 32 - 1.0) * tan_half, y = (1.0 - 2.0 * (j + 0.5) / 32) * tan_half, nrm = std::sqrt(1 + x * x + y * y);
      rays.insert(rays.end(), {1.0 / nrm, y / nrm, -x / nrm});
    }
    std::vector<double> It, Ig;
    kcuda::radio_intensity_batch(pt, rays, It); kcuda::radio_intensity_batch(pg, rays, Ig);
    double st = 0, sg = 0, imax = 0;
    for (size_t i = 0; i < It.size(); ++i) { st += It[i]; sg += Ig[i]; imax = std::max(imax, It[i]); }
    std::vector<double> rel;
    for (size_t i = 0; i < It.size(); ++i) if (It[i] > 1e-2 * imax) rel.push_back(std::abs(Ig[i] - It[i]) / It[i]);
    std::sort(rel.begin(), rel.end());
    const double med = rel.empty() ? 1.0 : rel[rel.size() / 2], p95 = rel.empty() ? 1.0 : rel[size_t(0.95 * (rel.size() - 1))];
    check(st > 0 && std::abs(sg / st - 1.0) < 0.01, "torus: total intensity, GRMHD reader (KS, grid) / analytic (BL), ratio - 1", std::abs(sg / st - 1.0), 0.01);
    check(med < 0.02 && p95 < 0.10, "torus: relative error per ray, median < 2 % and p95 < 10 %", med, 0.02);
    std::printf("    %zu rays with I > 1 %% of the maximum: per-ray error median %.2e, p95 %.2e; ratio of totals %.5f\n", rel.size(), med, p95, sg / st);
  }
  return bad;
}

// ---------------------------------------------------------------- v2.2b3: radio-mode calibration
// Total flux F = sum I_pix dOmega_pix (Jy), with dOmega = |d(alpha,beta)/d(px,py)| (GM/c^2 / D)^2; (alpha,beta) = celestial coordinates
// of the ray of each pixel centre (there is no flat-field approximation: they are the ray's constants L, p_theta).
static double g_ring_win = 8.0;  // maximum radius (M) of the ring search
static RadioStats radio_measure(const kcuda::Params& p, int ss, double D_cm, std::vector<float>* pfm) {
  std::vector<double> I, ab;
  kcuda::radio_image(p, ss, I, ab);
  const int w = p.w, h = p.h;
  const double GM = p.mbh * 1.476625e5;                 // cm
  const double M_rad = GM / D_cm;                       // rad por M
  const double uas_per_M = M_rad * (180.0 / M_PI) * 3600.0 * 1e6;
  auto A = [&](int i, int j, int k) { return ab[2 * (size_t(j) * w + i) + k]; };
  std::vector<double> area(size_t(w) * h);              // em M^2
  for (int j = 0; j < h; ++j) for (int i = 0; i < w; ++i) {
    const int i0 = std::max(0, i - 1), i1 = std::min(w - 1, i + 1), j0 = std::max(0, j - 1), j1 = std::min(h - 1, j + 1);
    const double dax = (A(i1, j, 0) - A(i0, j, 0)) / (i1 - i0), dbx = (A(i1, j, 1) - A(i0, j, 1)) / (i1 - i0);
    const double day = (A(i, j1, 0) - A(i, j0, 0)) / (j1 - j0), dby = (A(i, j1, 1) - A(i, j0, 1)) / (j1 - j0);
    area[size_t(j) * w + i] = std::fabs(dax * dby - day * dbx);
  }
  RadioStats st; st.uas_per_M = uas_per_M;
  const double nu = p.nu_ghz * 1e9, kB = 1.380649e-16, cL = 2.99792458e10;
  double fx = 0, fy = 0;
  for (size_t q = 0; q < I.size(); ++q) {
    const double dom = area[q] * M_rad * M_rad;          // sr
    const double F = I[q] * dom * 1e23;                   // Jy
    st.flux_jy += F;
    fx += F * ab[2 * q]; fy += F * ab[2 * q + 1];
    const double iu = I[q] * 1e23 * std::pow(M_PI / 180.0 / 3600.0 / 1e6, 2);  // Jy/uas^2
    if (iu > st.peak_jy_uas2) { st.peak_jy_uas2 = iu; st.peak_tb = I[q] * cL * cL / (2.0 * kB * nu * nu); }
    if (pfm) (*pfm)[q] = float(iu);
  }
  if (st.flux_jy > 0) { st.cx = fx / st.flux_jy; st.cy = fy / st.flux_jy; }
  // ring diameter in the spirit of REx (EHT Paper IV): for each candidate centre (grid +-3 M, step 0.2 M) the azimuth-averaged radial profile (0.1 M bins);
  // the ring is the peak of that profile (r >= 2.5 M, so as not to catch the base of the jet) and the chosen centre is the one that maximises the peak. The previous version (peak around the flux
  // centroid) gave 1-6 M depending on the snapshot; this one gives 9.70 M = 37.0 uas in 5 of 6 dumps (Kerr critical curve a = 0.9375, i = 17: 9.79 M)
  const int nb = 400; double bestpk = 0, bestr = 0, bcx = 0, bcy = 0;
  std::vector<double> sum(nb), cnt(nb);
  for (double oy = -3.0; oy <= 3.0 + 1e-9; oy += 0.2)
    for (double ox = -3.0; ox <= 3.0 + 1e-9; ox += 0.2) {
      std::fill(sum.begin(), sum.end(), 0.0); std::fill(cnt.begin(), cnt.end(), 0.0);
      for (size_t q = 0; q < I.size(); ++q) {
        const double r = std::hypot(ab[2 * q] - ox, ab[2 * q + 1] - oy);
        const int b = int(r / 0.1);
        if (b < nb) { sum[b] += I[q]; cnt[b] += 1; }
      }
      for (int b = 25; b < std::min(nb - 2, int(g_ring_win / 0.1)); ++b) if (cnt[b] > 3) {
        const double m = (sum[b - 1] + sum[b] + sum[b + 1]) / std::max(1.0, cnt[b - 1] + cnt[b] + cnt[b + 1]);
        if (m > bestpk) { bestpk = m; bestr = (b + 0.5) * 0.1; bcx = ox; bcy = oy; }
      }
    }
  st.cx = bcx; st.cy = bcy;
  st.ring_diam_M = 2.0 * bestr; st.ring_diam_uas = st.ring_diam_M * uas_per_M;
  return st;
}

static int radio_cal(Cli& c) {
  auto& p = c.p;
  if (p.model < 1) { std::fprintf(stderr, "--radio-cal needs --disk-model torus or grmhd\n"); return 1; }
  if (c.d_pc <= 0) { std::fprintf(stderr, "--radio-cal needs --d-pc (distance in pc)\n"); return 1; }
  p.rin = -1; p.nodisk = false; g_ring_win = c.ring_win;
  const double D_cm = c.d_pc * 3.0856775814913673e18;
  const int ss = std::max(1, p.samples);
  if (c.fit_ne0 && c.flux_target > 0) {  // secante em log-log: F ~ ne0^k, k em [1, 2]
    double& knob = p.model == 2 ? p.munit : p.ne0;  // GRMHD: the mass scale M_unit (g); torus: ne0 (cm^-3)
    double x0 = std::log(knob), f0 = std::log(radio_measure(p, ss, D_cm).flux_jy), slope = 1.5;
    const double tgt = std::log(c.flux_target);
    for (int it = 0; it < 12 && std::fabs(f0 - tgt) > 2e-3; ++it) {
      double x1 = x0 + (tgt - f0) / slope;
      x1 = std::max(x0 - 3.0, std::min(x0 + 3.0, x1));
      knob = std::exp(x1);
      const double f1 = std::log(radio_measure(p, ss, D_cm).flux_jy);
      if (std::fabs(x1 - x0) > 1e-9 && std::fabs(f1 - f0) > 1e-12) slope = std::max(0.2, std::min(3.0, (f1 - f0) / (x1 - x0)));
      std::printf("  fit %2d: %s = %.4g  F = %.4g Jy  (target %.4g; slope %.2f)\n", it, p.model == 2 ? "M_unit [g]" : "ne0 [cm^-3]", knob, std::exp(f1), c.flux_target, slope);
      x0 = x1; f0 = f1;
    }
  }
  std::vector<float> pfm(size_t(p.w) * p.h);
  const RadioStats st = radio_measure(p, ss, D_cm, c.radio_out.empty() ? nullptr : &pfm);
  std::printf("radio-cal: a=%g incl=%g deg  M=%.3g Msol  D=%.4g pc  nu=%g GHz  ne0=%.4g cm^-3  beta=%g  theta_e_max=%g\n", p.a, p.theta_deg, p.mbh, c.d_pc, p.nu_ghz, p.ne0, p.plasma_beta, p.theta_e_max);
  if (p.model == 2) std::printf("  M_unit = %.4g g  (rho_unit = %.4g g/cm^3)\n", p.munit, p.munit / std::pow(p.mbh * 1.476625e5, 3.0));
  std::printf("  scale: GM/c^2/D = %.4f uas;  field of view %.1f uas\n", st.uas_per_M, st.uas_per_M * p.dist * 2.0 * std::tan(0.5 * p.fov_deg * M_PI / 180.0));
  std::printf("  total flux    = %.4g Jy%s\n", st.flux_jy, c.flux_target > 0 ? (std::string("   (target ") + std::to_string(c.flux_target) + ")").c_str() : "");
  std::printf("  peak I        = %.4g Jy/uas^2  (peak T_b = %.3g K)\n", st.peak_jy_uas2, st.peak_tb);
  std::printf("  ring (r <= %g M): diameter = %.2f M = %.1f uas%s (ring centre at (%.2f, %.2f) M)\n", c.ring_win, st.ring_diam_M, st.ring_diam_uas, c.ring_ref > 0 ? (std::string("  [EHT: ") + std::to_string(c.ring_ref).substr(0, 4) + " uas]").c_str() : "", st.cx, st.cy);
  if (!c.radio_out.empty()) {
    FILE* f = std::fopen(c.radio_out.c_str(), "wb");
    if (!f) { std::fprintf(stderr, "error writing %s\n", c.radio_out.c_str()); return 1; }
    std::fprintf(f, "Pf\n%d %d\n-1.0\n", p.w, p.h);
    for (int j = p.h - 1; j >= 0; --j) std::fwrite(&pfm[size_t(j) * p.w], 4, p.w, f);
    std::fclose(f);
    std::printf("  wrote %s (Jy/uas^2, PFM)\n", c.radio_out.c_str());
  }
  return 0;
}

static std::vector<std::string> tokenize_batch_line(const std::string& line) {
  std::vector<std::string> out;
  std::string cur;
  bool in_s = false, in_d = false, has = false;
  for (size_t i = 0; i < line.size(); ++i) {
    const char ch = line[i];
    if (!in_s && !in_d && ch == '#') break;
    if (ch == '\'' && !in_d) { in_s = !in_s; has = true; continue; }
    if (ch == '"' && !in_s) { in_d = !in_d; has = true; continue; }
    if (ch == '\\' && !in_s && i + 1 < line.size()) { cur += line[++i]; has = true; continue; }
    if (!in_s && !in_d && (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n')) {
      if (has || !cur.empty()) { out.push_back(cur); cur.clear(); has = false; }
      continue;
    }
    cur += ch;
    has = true;
  }
  if (has || !cur.empty()) out.push_back(cur);
  return out;
}

static int run_batch(Cli& base_c, DebrisSim& dsim) {
  std::ifstream ifs;
  std::istream* in = &std::cin;
  if (base_c.batch_file != "-") {
    ifs.open(base_c.batch_file);
    if (!ifs) { std::fprintf(stderr, "--batch: cannot open '%s'\n", base_c.batch_file.c_str()); return 1; }
    in = &ifs;
  }
  const auto t0 = Clock::now();
  std::string line;
  std::string loaded_grmhd = base_c.grmhd_file;
  int jobs = 0;
  while (std::getline(*in, line)) {
    const auto toks = tokenize_batch_line(line);
    if (toks.empty()) continue;
    std::vector<const char*> argv_vec;
    argv_vec.reserve(toks.size() + 1);
    argv_vec.push_back("v4_0-metric-api");
    for (const auto& tk : toks) argv_vec.push_back(tk.c_str());
    Cli jc = base_c;
    jc.batch_file.clear();
    jc.batch_active = true;
    jc.runs = 1;
    apply_args(int(argv_vec.size()), argv_vec.data(), jc);
    if (jc.nosky) jc.p.use_sky = false;  // the sky is loaded once, from the first command line; a job may still switch it off
    clamp_float_tol(jc.p);               // as a --shot run does: without it a float job ran at the double default, 1e-8
    std::string err, why;
    if (!kcuda::supported(jc.p, why)) { std::fprintf(stderr, "batch job %d skipped (%s)\n", jobs + 1, why.c_str()); return 1; }
    if (!jc.grmhd_file.empty() && jc.grmhd_file != loaded_grmhd) {
      if (!kcuda::grmhd_load(jc.grmhd_file, err)) { std::fprintf(stderr, "batch --grmhd: %s\n", err.c_str()); return 1; }
      jc.p.a = kcuda::grmhd_spin();
      loaded_grmhd = jc.grmhd_file;
    } else if (!jc.grmhd_file.empty() && jc.p.model == 2 && kcuda::grmhd_loaded()) {
      jc.p.a = kcuda::grmhd_spin();
    }
    if (jc.p.model == 6 || (jc.p.model == 0 && jc.p.debris_overlay)) {
      std::string derr;
      if (dsim.sync(jc.p, derr)) {
        if (!dsim.info.empty()) std::printf("  %s\n", dsim.info.c_str());
      } else if (!derr.empty()) {
        std::fprintf(stderr, "batch debris: %s\n", derr.c_str());
        return 1;
      }
    }
    if (jc.shot.empty()) { std::fprintf(stderr, "batch line %d missing --shot\n", jobs + 1); return 1; }
    if (shot(jc) != 0) return 1;
    ++jobs;
  }
  const double wall = std::chrono::duration<double>(Clock::now() - t0).count();
  std::printf("batch complete: %d jobs in %.3f s (%.3f s/job)\n", jobs, wall, jobs ? wall / jobs : 0.0);
  return 0;
}

int main(int argc, char** argv) {
  g_argc = argc;
  Cli c = parse(argc, argv);
  if (c.help) { print_help(); return 0; }
  const bool is_interactive = c.shot.empty() && !c.selftest && c.video.empty() && !c.radio_cal && c.batch_file.empty();
  if (is_interactive && !c.prec_set) { c.p.prec = kcuda::Precision::Float; c.p.tol = 2e-5; }  // real time: float (see the notes)
  if (c.nosky) c.sky.clear();
  else {
    FILE* f = std::fopen(c.sky.c_str(), "rb");
    if (f) std::fclose(f); else { std::printf("sky not found (%s): black background (code/tools/fetch_sky.sh)\n", c.sky.c_str()); c.sky.clear(); }
  }
  c.p.use_sky = !c.sky.empty();
  clamp_float_tol(c.p);
  std::string err;
  if (!kcuda::init(c.sky, err)) { std::fprintf(stderr, "init: %s\n", err.c_str()); return 1; }
  if (!c.sky2.empty() && !kcuda::load_sky2(c.sky2, err)) { std::fprintf(stderr, "--sky2: %s\n", err.c_str()); return 1; }
  DebrisSim dsim;
  if (c.p.model == 6 || (c.p.model == 0 && c.p.debris_overlay)) {  // Level A / C2 SPH overlay
    std::string derr;
    if (!dsim.sync(c.p, derr)) { std::fprintf(stderr, "--disk-model debris: %s\n", derr.empty() ? "no grid" : derr.c_str()); return 1; }
    std::printf("%s\n", dsim.info.c_str());
  }
  if (!c.grmhd_file.empty()) {
    const auto tg0 = Clock::now();
    if (!kcuda::grmhd_load(c.grmhd_file, err)) { std::fprintf(stderr, "--grmhd: %s\n", err.c_str()); return 1; }
    c.p.a = kcuda::grmhd_spin();  // the integrator has to use the dump's spin
    std::printf("GRMHD: %s loaded (3D textures) in %.0f ms, spin a = %g\n", c.grmhd_file.c_str(), 1000.0 * std::chrono::duration<double>(Clock::now() - tg0).count(), c.p.a);
    if (!c.grmhd_next.empty()) {  // v4.0: time interpolation between this snapshot and the next one, c.grmhd_dt M apart, at the fraction --grmhd-tau
      const auto tn0 = Clock::now();
      if (!kcuda::grmhd_load_next(c.grmhd_next, err)) { std::fprintf(stderr, "--grmhd-next: %s\n", err.c_str()); return 1; }
      kcuda::grmhd_set_blend(c.grmhd_tau, c.grmhd_dt, c.grmhd_pat);
      std::printf("GRMHD: next snapshot %s loaded in %.0f ms, blending tau = %g (dt = %g M)\n", c.grmhd_next.c_str(), 1000.0 * std::chrono::duration<double>(Clock::now() - tn0).count(), c.grmhd_tau, c.grmhd_dt);
    }
  }
  if (c.denoise_kernels) {  // which CUDA kernels does the OptiX denoiser launch? (CUPTI); 1080p, 2 invocations
    if (!kcuda::denoise_available() || !denoise::kernel_trace_available()) { std::fprintf(stderr, "--denoise-kernels needs OptiX and CUPTI compiled in\n"); return 1; }
    if (!kcuda::init("", err)) return 1;
    const int w = 1920, h = 1080;
    std::vector<float> img(size_t(w) * h * 4), out;
    for (size_t i = 0; i < img.size(); ++i) img[i] = (i % 4 == 3) ? 1.f : 0.5f + 0.4f * std::sin(0.01f * float(i / 4 % w)) + 0.2f * float((i * 2654435761u) % 1000) / 1000.f;
    if (!kcuda::denoise_image(img, w, h, out, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }  // warm-up (init + setup)
    denoise::kernel_trace_begin();
    for (int i = 0; i < 2; ++i) kcuda::denoise_image(img, w, h, out, err);
    auto ks = denoise::kernel_trace_end();
    std::sort(ks.begin(), ks.end(), [](const denoise::KernelStat& a, const denoise::KernelStat& b) { return a.total_us > b.total_us; });
    double tot = 0;
    for (const auto& k : ks) { tot += k.total_us; std::printf("%8.1f us x%-3u %s\n", k.total_us, k.count, k.name.c_str()); }
    std::printf("distinct kernels: %zu; total kernel time %.1f us (2 invocations, 1080p)\n", ks.size(), tot);
    std::printf("Note: the names (conv_ampere_*, k_tin3_mlp with __half, fused_convolutions_kernel_sm80) are FP16 convolutions/MLP for Ampere+;\n"
                "consistent with tensor cores, but this does NOT prove it (no hardware counters: no ncu/nsys on this system).\n");
    return 0;
  }
  if (!c.bench_playback.empty()) { c.p.use_sky = false; if (!kcuda::init("", err)) return 1; return bench_playback(c); }
  if (!c.selftest_blend.empty()) { c.p.use_sky = false; if (!kcuda::init("", err)) return 1; const int b = selftest_blend(c, c.selftest_blend); std::printf(b ? "selftest blend FAILED\n" : "selftest blend OK\n"); return b ? 1 : 0; }
  if (c.selftest_denoise) { c.p.use_sky = false; if (!kcuda::init("", err)) return 1; const int b = selftest_denoise(c); std::printf(b ? "selftest do denoiser FAILED\n" : "selftest do denoiser OK\n"); return b ? 1 : 0; }
  if (c.audit_n > 0) return audit_float(c, c.audit_n, c.audit_seed) ? 1 : 0;
#ifdef BHS_IMGUI
  if (!c.ui_sheet.empty()) return ui_scenarios(c, c.ui_sheet);
#endif
  if (c.selftest) return selftest(c);
  {  // a backend that does not implement the requested physics must say so instead of drawing something else (Metal: see combos.hpp / notes/physics/42-metal-port.md)
    std::string why;
    if ((!c.shot.empty() || !c.video.empty() || !c.route_file.empty() || c.radio_cal) && !kcuda::supported(c.p, why)) { std::fprintf(stderr, "not available in this renderer: %s\n", why.c_str()); return 1; }
  }
  if (c.radio_cal) return radio_cal(c);
  if (!c.batch_file.empty()) return run_batch(c, dsim);
  if (!c.route_file.empty()) return route_main(c);
  if (!c.video.empty()) { if (!c.prec_set) { c.p.prec = kcuda::Precision::Float; c.p.tol = 2e-5; } if (c.p.rin < 0) c.p.rin = -1; return video(c); }
  if (!c.shot.empty()) return shot(c);
  return interactive(c);
}
