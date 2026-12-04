#pragma once
// Free-fly camera: moves through the scene like a player in a game without gravity: x, y, z coordinates, no geodesics, no orbits.
//
// Wormhole (changed 2026-11-20): the position is (l, n): the signed proper distance l and the angular direction n. A step moves l by the radial component of the
// displacement and turns n by (tangential component) / r(l), and the camera basis is carried along (rotated with n), so the path is straight in the local frame:
// whenever the camera has a component towards the throat it crosses it, wherever it looks. (The earlier pseudo-Cartesian rule X = l n only crossed when the straight
// line passed exactly through the origin: anything else was reflected.) For the Kerr family:
// Position X is a 3-vector (pseudo-Cartesian: |X| is the Boyer-Lindquist radius r for the Kerr family, or |l| for the wormhole, with side = +-1 telling
// which side of the throat; the angular direction is n = side X/|X|, so the straight line through X = 0 is the radial line through the throat and l changes sign).
// The camera basis lives in the same world frame and does not turn when the camera moves ("inertial" view), so the renderer gets its components in the local
// frame (e_r, e_theta, e_phi) of the observer at the current position. The observer is a ZAMO (beta = 0). The caller clamps the radius (horizon, cosmological horizon).
#include <algorithm>
#include <cmath>

#include "vec3.hpp"
#include "wormhole.hpp"

namespace bhs::freefly {

struct Basis { Vec3 fwd{-1, 0, 0}, right{0, 1, 0}, up{0, 0, 1}; };
struct Controls { double fwd = 0, right = 0, up = 0; };  // -1..1 (W/S, D/A, Space/Shift)

inline Vec3 rotate(Vec3 v, Vec3 axis, double ang) {  // Rodrigues, unit axis
  const double c = std::cos(ang), s = std::sin(ang);
  return c * v + s * cross(axis, v) + (1.0 - c) * dot(axis, v) * axis;
}

class FreeFly {
 public:
  Vec3 X{10, 0, 0};
  int side = 1;                   // wormhole: +1 / -1 (the sign of l); always +1 for the Kerr family
  Basis basis;
  double speed = 5.0;             // M per second (coordinate displacement)
  bool scale_with_distance = true;  // speed x max(0.3, |q| / 10): fast far away, slow near the hole
  bool wormhole = false;
  wh::Params whp = [] { wh::Params w; w.rho = 1.0; w.ellis = true; return w; }();  // the throat profile r(l) (set by the caller from the scene)
  double lw = 0.0; Vec3 nw{1, 0, 0};  // wormhole state: signed l and the angular direction

  FreeFly(bool wh, double q, double theta, double phi) : wormhole(wh) {
    const Vec3 n{std::sin(theta) * std::cos(phi), std::sin(theta) * std::sin(phi), std::cos(theta)};
    side = (wh && q < 0.0) ? -1 : 1;
    X = std::abs(q) * n;
    lw = q; nw = n;
    basis.right = Vec3{-std::sin(phi), std::cos(phi), 0.0};  // e_phi: the flight-mode default (right = e_phi, up = -e_theta)
    face_hole();
  }

  double q() const { return wormhole ? lw : norm(X); }  // r (Kerr family) or the signed l (wormhole)
  Vec3 n() const { if (wormhole) return nw; return (1.0 / std::max(1e-12, norm(X))) * X; }
  double theta() const { return std::acos(std::clamp(n().z, -1.0, 1.0)); }
  double phi() const { const Vec3 v = n(); return std::atan2(v.y, v.x); }

  void step(double dt, const Controls& c) {
    const Vec3 v = c.fwd * basis.fwd + c.right * basis.right + c.up * basis.up;
    const double qq = std::abs(q());
    const double sp = speed * (scale_with_distance ? std::max(0.3, qq / 10.0) : 1.0);
    if (wormhole) {
      const double a = dot(v, nw), dl = sp * dt * a;
      const Vec3 tang = v - a * nw;
      const double tn = norm(tang);
      const double r = wh::r_of_l(whp, lw + 0.5 * dl);
      if (tn > 1e-12) {
        const double ang = sp * dt * tn / std::max(r, 1e-6);
        const Vec3 axis = normalize(cross(nw, tang));
        nw = normalize(rotate(nw, axis, ang));
        basis.fwd = rotate(basis.fwd, axis, ang); basis.right = rotate(basis.right, axis, ang); basis.up = rotate(basis.up, axis, ang);  // carried along: the local components do not change
      }
      lw += dl; side = lw < 0.0 ? -1 : 1;
      return;
    }
    X = X + (sp * dt) * v;
  }

  void look(double dyaw, double dpitch, double droll) {  // positive: yaw to the right, pitch up, roll right -> up (as in the flight mode)
    const Vec3 f = basis.fwd, r = basis.right, u = basis.up;
    const double cy = std::cos(dyaw), sy = std::sin(dyaw);
    basis.fwd = cy * f + sy * r; basis.right = cy * r - sy * f;
    const Vec3 f2 = basis.fwd, u2 = u;
    const double cp = std::cos(dpitch), sp = std::sin(dpitch);
    basis.fwd = cp * f2 + sp * u2; basis.up = cp * u2 - sp * f2;
    const Vec3 r3 = basis.right, u3 = basis.up;
    const double cr = std::cos(droll), sr = std::sin(droll);
    basis.right = cr * r3 + sr * u3; basis.up = cr * u3 - sr * r3;
    orthonormalize();
  }

  void orthonormalize() {
    basis.fwd = normalize(basis.fwd);
    basis.right = normalize(basis.right - dot(basis.right, basis.fwd) * basis.fwd);
    basis.up = cross(basis.right, basis.fwd);  // up = right x fwd: the handedness of the flight-mode default (right = e_phi, up = -e_theta)
  }

  // look at the centre: fwd = -n; the previous 'right' is kept as far as it is perpendicular
  void face_hole() {
    const Vec3 nn = n();
    basis.fwd = (wormhole && lw < 0.0 ? 1.0 : -1.0) * nn;  // towards the centre / the throat (on the far side of a wormhole: towards increasing l)
    Vec3 r = basis.right - dot(basis.right, basis.fwd) * basis.fwd;
    if (norm(r) < 1e-6) { r = Vec3{-nn.y, nn.x, 0.0}; if (norm(r) < 1e-6) r = Vec3{0, 1, 0}; }  // e_phi (at the poles: any)
    basis.right = normalize(r);
    basis.up = cross(basis.right, basis.fwd);
  }

  // puts the camera at q along its current direction (the horizon clamp of the caller)
  void set_q(double qn) { const Vec3 nn = n(); if (wormhole) { lw = qn; side = qn < 0.0 ? -1 : 1; } X = std::abs(qn) * nn; }

  // basis components in (e_r, e_theta, e_phi) at the current position
  Basis local_basis() const {
    const Vec3 nn = n();
    const double th = theta(), ph = phi();
    const Vec3 et{std::cos(th) * std::cos(ph), std::cos(th) * std::sin(ph), -std::sin(th)}, ep{-std::sin(ph), std::cos(ph), 0.0};
    auto comp = [&](Vec3 w) { return Vec3{dot(w, nn), dot(w, et), dot(w, ep)}; };
    Basis b; b.fwd = comp(basis.fwd); b.right = comp(basis.right); b.up = comp(basis.up);
    return b;
  }
};

}  // namespace bhs::freefly
