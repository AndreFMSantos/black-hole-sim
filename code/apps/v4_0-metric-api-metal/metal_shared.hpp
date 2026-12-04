#pragma once
// Structures shared between the Objective-C++ host (render_metal.mm) and the Metal shader (kerr_metal.metal).
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using i32 = int;
using u32 = uint;
using f32 = float;
using f32_2 = float2;
#else
#include <cstdint>
using i32 = int32_t;
using u32 = uint32_t;
using f32 = float;
struct f32_2 { float x, y; };
#endif

struct MetalKP {
  i32 w, h, use_sky, sky_raw, nodisk, nodoppler, max_steps, prec;
  f32 phi_atol, l_min;
  f32 a, dist, theta, phi, tan_half, aspect, rin, rout, exposure, sky_exposure, tol, r_far;
  f32 tpeak, fnorm;
  i32 nt, nt_n, ldr, sample_k, limb;
  u32 seed;
  f32 nt_rin, nt_rout, bx, by, bz, clamp_lum, beaming;
  f32 turb_amp, turb_scale, disk_time, spot_r, spot_ph, spot_size, spot_amp, spot_om, fl_t, fl_w, fl_boost;
  i32 slow, rcheck, has_theta_lut, has_grmhd;
  i32 g_n1, g_n2, g_n3, el_model;
  f32 g_startx1, g_dx1, g_hslope, g_ms, g_palpha, g_pxt, g_pnorm, g_rho_unit, g_b_unit, g_rhigh, g_ce, g_rcap, g_gam;
  i32 model;
  f32 t_ell, t_utin, t_hmax, t_gamma, t_rin, t_rmax, ne0, pbeta, ti_te, nu_obs, mcm, tb_lo, tb_hi, th_e_max, t_step, g_step, the_min;
  i32 emis, vol, v_sub;
  f32 v_hr, v_flare, v_tau, edge_soft, edge_noise;
  f32 fwd[3], right[3], up[3];
  i32 has_stats, has_alb;
  // Double-float pairs (hi, lo) to keep input precision in mixed/double mode without hardware FP64
  f32_2 a_df, dist_df, theta_df, theta_sin_df, theta_cos_df, rin_df, rout_df, r_far_df, tol_df, phi_atol_df, l_min_df;
  f32_2 fwd_df[3], right_df[3], up_df[3], beta_df[3];
  // v4.0 port (notes/physics/42-metal-port.md): O1 analytic escape tail beyond r_tail (0 = off), legacy = 1 restores the pre-port integrator (A/B and bisection)
  f32 r_tail;
  i32 legacy;
  // thin-disk look (v2.4 filaments, v2.6 arms/rings, v4.0 Interstellar options)
  f32 tex_amp, tex_fr, tex_fphi, arm_amp, arm_cot, arm_om, ring_amp, ring_freq, ring_gap;
  i32 tex_oct, arm_m, noshift, uniform_disk, smooth_disk, _pad_look;
  f32 g_scut, g_te_c;  // GRMHD: sigma cut (0 = off), EHT R_high coefficient
  i32 g_blend;
  f32 g_tau, g_dtM, g_pat;  // GRMHD O5 time interpolation (rotation-following blend between 2 snapshots)
  // parametric RIAF (model 3), spherical inflow (model 4), dual-cone jet walls (model 5)
  f32 r_pn, r_pt, r_hr, r_xi, r_rout, s_alpha, s_rin, s_rout, s_lo, s_hi, c_th, c_mu, c_w, c_wmu, c_alpha, c_rout, c_lo, c_hi;
  i32 s_flow, s_nar;
  f32 hv_amp, hv_scale;  // variable thickness of the layer
  // Kerr-Newman / Schwarzschild-de Sitter (metric tag chosen per ray): charge^2, Lambda, capture radius, escape radius (SdS: 0.9999 r_c), cosmological horizon
  f32 q2, lam, r_cap_h, r_far_eff, r_c;
  f32_2 q2_df, lam_df;
  // wormhole (Ellis or the 3-parameter Interstellar one): camera at rest at l = wh_lc, side l < 0 = 2nd sky
  i32 wormhole, wh_ellis, has_sky2, has_wh_lut;
  f32 wh_rho, wh_a, wh_M, wh_lc, wh_lmax;
  // E4 X-ray lamppost: log10 eps_E on a uniform ln r grid (table in a separate buffer), display range, photon index, reflection scale, plunging-region constants
  i32 lp_n, lp_plunge;
  f32 lp_lmin, lp_lmax, lp_slope, lp_lo, lp_hi, lp_risco, lp_E, lp_L, lp_gamma, lp_lscale;
  // Level A debris (model 6)
  i32 d_nr, d_nth, d_nph, has_debris;
  f32 d_l0, d_dl, d_mumax, d_gain;
  i32 sky_hw_aniso;
  f32 disk_filaments;  // 3D filaments + dust lanes on the volume thin disk (interstellar3d); 0 = off
  i32 n_active_quads, write_aux;  // adaptive sampling: trace only the listed 2x2 quads (0 = every pixel); write_aux = 1 on the base sample that stores fate/steps
  i32 d_gridless, d_overlay;  // debris as particles in a spatial hash (CSR buffers), optionally added on the 3D thin disk
  i32 grmhd_optical;  // GRMHD as visible-light black body, translucent over the lensed sky, instead of 230 GHz false colour
};

struct MetalTrace {
  i32 fate, disk_hit, steps, _pad;
  f32 mu_end, phi_end, disk_r, disk_phi, L, Q;
  f32 vr;  // dr/dtau' (reversed time) at the disk crossing: p_r has the sign of -vr (the plunging gas of the lamppost view)
};

struct MetalTorusPoint {
  f32 rho, thE, B, sinB, j, alpha, g, e_emit;
};

struct MetalAdapt {
  i32 w, h, base_spp, total_spp;
  f32 tol;
};

struct MetalPolish {
  f32 glare, grain, vignette, chroma;
  i32 frame;
  u32 seed;
  i32 has_g1, gw, gh;
  f32 bloom;
  i32 levels, ldr, tonemap, w, h;
  i32 lw[6], lh[6];
};
