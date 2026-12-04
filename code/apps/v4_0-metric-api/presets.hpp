#pragma once
// v4.0: named presets. "interstellar" copies the documented choices of James, von Tunzelmann, Franklin & Thorne (2015, DNGR) for the film's black hole Gargantua:
//  spin a = 0.6, NO frequency shift (neither Doppler nor gravitational). The paper (and our --disk-temp uniform --smooth-disk) uses a flat 4500 K disk; the PRESET is the film LOOK instead (2026-11-18: a flat disk looked like a drawing): Novikov-Thorne falloff, filaments, soft rim.
// It is an ARTISTIC rendering, not physics: the paper itself says the film's disk is not Novikov-Thorne and the colour shift was switched off for the audience. The realistic counterpart
// (a = 0.9, Novikov-Thorne, everything physical) is the default of this app. Camera: the caller sets inclination and distance.
#include "render.hpp"

namespace bhs::kcuda {

inline void apply_preset_interstellar(Params& p) {
  p.a = 0.6; p.rin = -1.0; p.rout = 24.0;      // ISCO of a = 0.6 (3.83 M) outwards
  p.noshift = true; p.nodoppler = false;        // no Doppler and no gravitational redshift (the film's choice)
  // Film look (our approximation, not the paper's disk): a thin disk whose brightness and colour fall off with radius (Novikov-Thorne profile, gold near the ISCO,
  // orange-red further out) with fine azimuthal filaments, a soft irregular rim and no limb darkening; lensing is exact.
  p.nt = true; p.uniform_disk = false; p.tpeak = 4800.0; p.limb = false;
  p.smooth_disk = false; p.tex_amp = 0.55; p.tex_fr = 70.0; p.tex_fphi = 5.0; p.tex_oct = 5;
  p.edge_soft = 0.2; p.edge_noise = 0.15;
  p.hr = 0.0; p.model = 0; p.nodisk = false; p.charge = 0.0; p.lambda = 0.0; p.wormhole = false;
  p.exposure = 1.6;
}

// "cinematic2" (disk 2.0, 2026-11-20): the Interstellar look with a crisper rim, rings with dark gaps (the dust lanes) and a two-arm spiral. ARTISTIC like its parent: the lensing is exact,
// the structure is not physics. Crisper rim: edge_soft 0.2 -> 0.05 also sharpens the lensed image of the disk's far side below the hole (the "ghost"), which the soft rim used to smear.
// The thin bright arc inside the shadow is the exactly lensed secondary image of the disk (the photon-ring family); it is not boosted.
inline void apply_preset_cinematic2(Params& p) {
  apply_preset_interstellar(p);
  p.edge_soft = 0.05; p.edge_noise = 0.08;
  p.tex_amp = 0.5;
  p.ring_amp = 0.35; p.ring_freq = 6.0; p.ring_gap = 0.25;
  p.arm_m = 2; p.arm_pitch_deg = 20.0; p.arm_amp = 0.3; p.arm_rpat = 14.0;
}

// "interstellar3d" (approved by the author on 2026-11-28): cinematic2 as a thin 3D volume with domain-warped filaments and dark dust lanes. ARTISTIC.
// THE ONE DEFINITION of this look: the app scenario and the video (tools/timelapse/render.py) both use it; tests/look_interstellar3d.py compares it with
// the approved images, so any change of these numbers or of the filament shading fails there. a = 0.6 (the film's Gargantua): the Novikov-Thorne profile
// is normalised to its peak, and at a = 0.9 the outer disk is too cool to be seen. Camera position and disk time are the caller's.
inline void apply_preset_interstellar3d(Params& p) {
  apply_preset_cinematic2(p);
  p.a = 0.6; p.rout = 19.0; p.edge_soft = 0.06; p.exposure = 1.75; p.fov_deg = 32.0;
  p.hr = 0.016; p.tau = 2.3; p.flare = 0.10; p.vol_sub = 6; p.disk_filaments = 1.25;
  p.ring_amp = 0.40; p.ring_freq = 10.0; p.ring_gap = 0.22;
  p.arm_m = 2; p.arm_pitch_deg = 18.0; p.arm_amp = 0.28; p.arm_rpat = 14.0;
  p.cine_glare = 0.04;
}

}  // namespace bhs::kcuda
