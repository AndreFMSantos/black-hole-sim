#pragma once
// Timelike geodesics of the wormhole metric ds^2 = -dt^2 + dl^2 + r(l)^2 dOmega^2 (wormhole.hpp: Ellis or the Interstellar profile).
// A traveller in free fall (no thrust). Spherical symmetry makes every orbit planar. With proper time tau:
//   E = dt/dtau (g_tt = -1), L = r^2 dpsi/dtau, both constant, and the normalisation -E^2 + (dl/dtau)^2 + L^2/r^2 = -1 gives
//   (dl/dtau)^2 = E^2 - 1 - L^2 / r(l)^2,   i.e. 1-D motion in the potential V(l) = L^2 / r(l)^2.
// Second-order form (regular at turning points, like the null case in wormhole.hpp):  d2l/dtau2 = L^2 r'(l) / r^3,  dpsi/dtau = L / r^2.
// Ellis: V = L^2/(rho^2 + l^2) peaks at the throat (l = 0) with V = L^2/rho^2, so the traveller crosses it if E^2 - 1 > L^2/rho^2
// and otherwise bounces at l_t = +-sqrt(L^2/(E^2-1) - rho^2) (there is no capture: the throat has no horizon).
// Camera data: the velocity measured by the static observer at the same place has local components (dl/dtau, L/r)/E in the frame
// (e_l, e_psi) and Lorentz factor E, which is what the renderer's `--beta` takes (in the local frame (e_l, e_theta, e_phi)).
#include <bhs/vec3.hpp>
#include <bhs/wormhole.hpp>
#include <algorithm>
#include <cmath>

namespace bhs::whorbit {

struct State {
  double l = 0, psi = 0, pl = 0;  // position, angle swept in the plane, dl/dtau
  double tau = 0, t = 0;
  double E = 1, L = 0;            // constants of the motion
};

// Start at l0 with the velocity (beta_l, beta_perp) measured by the static observer there (|beta| < 1).
inline State from_local(const wh::Params& p, double l0, double beta_l, double beta_perp) {
  const double b2 = beta_l * beta_l + beta_perp * beta_perp;
  const double g = 1.0 / std::sqrt(1.0 - b2);
  State s;
  s.l = l0; s.E = g; s.pl = g * beta_l; s.L = wh::r_of_l(p, l0) * g * beta_perp;
  return s;
}

// RK4 on (l, p_l, psi, t) with a step tied to the local scale. dtau_max caps the step.
inline void step(const wh::Params& p, State& s, double dtau) {
  auto f = [&](double l, double pl, double* d) {
    const double r = wh::r_of_l(p, l);
    d[0] = pl; d[1] = s.L * s.L * wh::drdl(p, l) / (r * r * r); d[2] = s.L / (r * r);
  };
  double k1[3], k2[3], k3[3], k4[3];
  f(s.l, s.pl, k1);
  f(s.l + 0.5 * dtau * k1[0], s.pl + 0.5 * dtau * k1[1], k2);
  f(s.l + 0.5 * dtau * k2[0], s.pl + 0.5 * dtau * k2[1], k3);
  f(s.l + dtau * k3[0], s.pl + dtau * k3[1], k4);
  s.l += dtau / 6.0 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]);
  s.pl += dtau / 6.0 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]);
  s.psi += dtau / 6.0 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]);
  s.tau += dtau; s.t += s.E * dtau;
}

// Advance by `dtau` in sub-steps of at most 1% of the local scale / speed.
inline void advance(const wh::Params& p, State& s, double dtau, double max_sub = 0.01) {
  double left = dtau;
  while (left > 0.0) {
    const double r = wh::r_of_l(p, s.l);
    const double speed = std::max(std::sqrt(s.pl * s.pl + s.L * s.L / (r * r)), 1e-3);
    const double h = std::min(left, max_sub * std::min(r, 5.0 * p.rho + 0.2 * std::fabs(s.l)) / speed);
    step(p, s, h);
    left -= h;
  }
}

// |p_l^2 + L^2/r^2 - (E^2 - 1)|: the normalisation (should stay ~1e-10).
inline double h_error(const wh::Params& p, const State& s) {
  const double r = wh::r_of_l(p, s.l);
  return std::fabs(s.pl * s.pl + s.L * s.L / (r * r) - (s.E * s.E - 1.0));
}

// Velocity relative to the static observer: components along e_l and along the orbit tangent (e_psi), in units of c.
struct LocalVelocity { double along_l, tangent, gamma; };
inline LocalVelocity local_velocity(const wh::Params& p, const State& s) {
  const double r = wh::r_of_l(p, s.l);
  return {s.pl / s.E, s.L / (r * s.E), s.E};
}

// Orbit plane in space: the angular position is n(psi) = cos(psi) e1 + sin(psi) e2 (unit, orthogonal), the same on both sides of the throat.
struct Plane { Vec3 e1, e2; };
inline Plane plane_from(double theta0, double phi0, double incl) {
  // e1 = the initial direction; e2 = tangent direction in the orbit plane, tilted by `incl` from e_phi towards e_theta (incl = 0: along e_phi).
  const Vec3 e1{std::sin(theta0) * std::cos(phi0), std::sin(theta0) * std::sin(phi0), std::cos(theta0)};
  const Vec3 eth{std::cos(theta0) * std::cos(phi0), std::cos(theta0) * std::sin(phi0), -std::sin(theta0)};
  const Vec3 eph{-std::sin(phi0), std::cos(phi0), 0.0};
  return {e1, std::cos(incl) * eph + std::sin(incl) * eth};
}

struct Pose {
  double l, theta, phi;     // camera position (l signed)
  double beta[3];           // velocity in the local frame (e_l, e_theta, e_phi), in c
  double gamma;
};
inline Pose pose(const wh::Params& p, const Plane& pl, const State& s) {
  const double c = std::cos(s.psi), sn = std::sin(s.psi);
  const Vec3 n = c * pl.e1 + sn * pl.e2, tg = (-sn) * pl.e1 + c * pl.e2;  // position direction and the direction of increasing psi
  const double theta = std::acos(std::clamp(n.z, -1.0, 1.0)), phi = std::atan2(n.y, n.x);
  const Vec3 eth{std::cos(theta) * std::cos(phi), std::cos(theta) * std::sin(phi), -std::sin(theta)};
  const Vec3 eph{-std::sin(phi), std::cos(phi), 0.0};
  const LocalVelocity v = local_velocity(p, s);
  Pose o;
  o.l = s.l; o.theta = theta; o.phi = phi; o.gamma = v.gamma;
  o.beta[0] = v.along_l; o.beta[1] = v.tangent * dot(tg, eth); o.beta[2] = v.tangent * dot(tg, eph);
  return o;
}

// Orientation of the camera that looks along its velocity, as components in the local frame (e_l, e_theta, e_phi). up = right x fwd.
// "up" is the normal of the orbit plane, which the velocity never leaves, so the basis is continuous along the whole path. (Until 2026-11-28 "right" was
// e_phi made orthogonal to the velocity: at a turning point the velocity IS +-e_phi, and the view rolled by 180 degrees from one frame to the next.)
// `sense` is the sign of the initial sideways speed beta_perp: with it, "right" starts as e_phi on an orbit that is not inclined, for either sense.
// A radial path has no orbit plane: there the old rule is used. Needs a non-zero velocity.
struct CameraBasis { Vec3 fwd, right, up; };
inline CameraBasis camera_basis(const Pose& o, double sense) {
  const Vec3 f = normalize(Vec3{o.beta[0], o.beta[1], o.beta[2]});
  const Vec3 tangent{0.0, o.beta[1], o.beta[2]};  // along the orbit, orthogonal to the radial direction e_l
  if (norm(tangent) > 1e-9) {
    const Vec3 up = (sense < 0.0 ? -1.0 : 1.0) * normalize(cross(Vec3{1.0, 0.0, 0.0}, tangent));
    return {f, normalize(cross(f, up)), up};
  }
  Vec3 r{0.0, 0.0, 1.0};
  r = r - dot(r, f) * f;
  if (norm(r) < 1e-6) r = Vec3{0.0, 1.0, 0.0} - f.y * f;
  r = normalize(r);
  return {f, r, cross(r, f)};
}

// Analytic turning point (Ellis): the |l| where a traveller that does not reach the throat bounces; returns -1 if it crosses.
inline double ellis_turning_point(double rho, double E, double L) {
  const double k = E * E - 1.0;
  if (k <= 0.0) return -1.0;  // bound in l? (E <= 1 cannot reach infinity; not used for these tests)
  const double v0 = L * L / (rho * rho);
  if (k > v0) return -1.0;
  return std::sqrt(L * L / k - rho * rho);
}

}  // namespace bhs::whorbit
