#include <doctest/doctest.h>

#include <array>
#include <bhs/grmhd.hpp>
#include <bhs/kerr.hpp>
#include <bhs/polarized_rt.hpp>
#include <bhs/synchrotron.hpp>
#include <cmath>

using namespace bhs;

namespace {

// Exact BL metric derivatives for Christoffel parallel transport oracle (no finite-difference truncation error).
void bl_christoffel(double a, double r, double th, double G[4][4][4]) {
  const double s = std::sin(th), s2 = s * s, mu = std::cos(th);
  const double Sig = r * r + a * a * mu * mu;
  const double Del = kerr::delta(r, a);
  double g[4][4];
  pol::bl_metric(a, r, mu, g);

  double ginv[4][4] = {};
  const double det = g[0][0] * g[3][3] - g[0][3] * g[3][0];
  ginv[0][0] = g[3][3] / det;
  ginv[3][3] = g[0][0] / det;
  ginv[0][3] = ginv[3][0] = -g[0][3] / det;
  ginv[1][1] = 1.0 / g[1][1];
  ginv[2][2] = 1.0 / g[2][2];

  double dg[4][4][4] = {};  // dg[lam][mu][nu] = d_lam g_{mu nu}
  dg[1][0][0] = 2.0 * (a * a * mu * mu - r * r) / (Sig * Sig);
  dg[2][0][0] = 4.0 * a * a * r * mu * s / (Sig * Sig);
  dg[1][0][3] = dg[1][3][0] = 2.0 * a * s2 * (r * r - a * a * mu * mu) / (Sig * Sig);
  dg[2][0][3] = dg[2][3][0] = -4.0 * a * r * s * mu * (r * r + a * a) / (Sig * Sig);
  dg[1][1][1] = (2.0 * r * Del - Sig * (2.0 * r - 2.0)) / (Del * Del);
  dg[2][1][1] = -2.0 * a * a * mu * s / Del;
  dg[1][2][2] = 2.0 * r;
  dg[2][2][2] = -2.0 * a * a * mu * s;
  dg[1][3][3] = 2.0 * r * s2 - 2.0 * a * a * s2 * s2 * (r * r - a * a * mu * mu) / (Sig * Sig);
  dg[2][3][3] = 2.0 * s * mu * (r * r + a * a + 2.0 * a * a * r * s2 * (2.0 * Sig + a * a * s2) / (Sig * Sig));

  for (int sig = 0; sig < 4; ++sig) {
    for (int m = 0; m < 4; ++m) {
      for (int n = 0; n < 4; ++n) {
        double sum = 0.0;
        for (int rho = 0; rho < 4; ++rho) {
          sum += 0.5 * ginv[sig][rho] * (dg[m][n][rho] + dg[n][m][rho] - dg[rho][m][n]);
        }
        G[sig][m][n] = sum;
      }
    }
  }
}

double bl_dot(double a, double r, double mu, const double u[4], const double v[4]) {
  double g[4][4];
  pol::bl_metric(a, r, mu, g);
  double s = 0.0;
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) s += g[i][j] * u[i] * v[j];
  return s;
}

// RK4 integrator for dS/ds = J - K S with constant rotated PolCoeffs.
void rk4_radiative_transfer(const pol::PolCoeffs& c, double ds, int n_steps, double S[4]) {
  const double h = ds / double(n_steps);
  auto rhs = [&](const std::array<double, 4>& y) -> std::array<double, 4> {
    return {
      c.jI - (c.aI * y[0] + c.aQ * y[1] + c.aU * y[2] + c.aV * y[3]),
      c.jQ - (c.aQ * y[0] + c.aI * y[1] + c.rV * y[2] - c.rU * y[3]),
      c.jU - (c.aU * y[0] - c.rV * y[1] + c.aI * y[2] + c.rQ * y[3]),
      c.jV - (c.aV * y[0] + c.rU * y[1] - c.rQ * y[2] + c.aI * y[3])
    };
  };
  std::array<double, 4> y{S[0], S[1], S[2], S[3]};
  for (int step = 0; step < n_steps; ++step) {
    const auto k1 = rhs(y);
    std::array<double, 4> y2, y3, y4;
    for (int i = 0; i < 4; ++i) y2[i] = y[i] + 0.5 * h * k1[i];
    const auto k2 = rhs(y2);
    for (int i = 0; i < 4; ++i) y3[i] = y[i] + 0.5 * h * k2[i];
    const auto k3 = rhs(y3);
    for (int i = 0; i < 4; ++i) y4[i] = y[i] + h * k3[i];
    const auto k4 = rhs(y4);
    for (int i = 0; i < 4; ++i) y[i] += (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
  }
  for (int i = 0; i < 4; ++i) S[i] = y[i];
}

}  // namespace

TEST_CASE("polarized_rt: Test 1 - Walker-Penrose conservation along curved Kerr geodesics vs Christoffel PT") {
  for (double a : {0.0, 0.94}) {
    const double r0 = 7.5;
    const double th0 = 1.05;
    double g[4][4];
    pol::bl_metric(a, r0, std::cos(th0), g);

    // Build future-directed null k^mu (inward, inclined, non-zero azimuthal motion).
    const double kr = -0.32, kth = 0.17, kph = 0.08;
    const double qa = g[0][0];
    const double qb = 2.0 * g[0][3] * kph;
    const double qc = g[1][1] * kr * kr + g[2][2] * kth * kth + g[3][3] * kph * kph;
    const double kt = (-qb - std::sqrt(qb * qb - 4.0 * qa * qc)) / (2.0 * qa);
    const double k0[4] = {kt, kr, kth, kph};
    REQUIRE(std::abs(bl_dot(a, r0, std::cos(th0), k0, k0)) < 1e-14);

    // Build initial unit spacelike polarization vector f^mu orthogonal to k^mu (with non-zero f^t).
    const double ft = 0.18, fr = 0.25, fth = -0.35;
    const double k_cov[4] = {
      g[0][0] * k0[0] + g[0][3] * k0[3],
      g[1][1] * k0[1],
      g[2][2] * k0[2],
      g[3][0] * k0[0] + g[3][3] * k0[3]
    };
    const double fph = -(k_cov[0] * ft + k_cov[1] * fr + k_cov[2] * fth) / k_cov[3];
    double f0[4] = {ft, fr, fth, fph};
    const double fn = std::sqrt(bl_dot(a, r0, std::cos(th0), f0, f0));
    for (int i = 0; i < 4; ++i) f0[i] /= fn;

    const pol::WPConst wp0 = pol::wp_const(a, r0, std::cos(th0), k0, f0);

    // State: x[4], k[4], f[4] integrated with RK4 along curved geodesic + Christoffel parallel transport.
    using State = std::array<double, 12>;
    State st{0.0, r0, th0, 0.0, k0[0], k0[1], k0[2], k0[3], f0[0], f0[1], f0[2], f0[3]};
    auto deriv = [a](const State& s) -> State {
      double G[4][4][4];
      bl_christoffel(a, s[1], s[2], G);
      State d{};
      for (int i = 0; i < 4; ++i) {
        d[i] = s[4 + i];
        double dk = 0.0, df = 0.0;
        for (int m = 0; m < 4; ++m) {
          for (int n = 0; n < 4; ++n) {
            dk -= G[i][m][n] * s[4 + m] * s[4 + n];
            df -= G[i][m][n] * s[4 + m] * s[8 + n];
          }
        }
        d[4 + i] = dk;
        d[8 + i] = df;
      }
      return d;
    };

    const double h = 0.005;
    const int n_steps = 800;  // lambda = 4.0, passes close to pericenter
    for (int step = 0; step < n_steps; ++step) {
      const State k1 = deriv(st);
      State s2, s3, s4;
      for (int i = 0; i < 12; ++i) s2[i] = st[i] + 0.5 * h * k1[i];
      const State k2 = deriv(s2);
      for (int i = 0; i < 12; ++i) s3[i] = st[i] + 0.5 * h * k2[i];
      const State k3 = deriv(s3);
      for (int i = 0; i < 12; ++i) s4[i] = st[i] + h * k3[i];
      const State k4 = deriv(s4);
      for (int i = 0; i < 12; ++i) {
        st[i] += (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
      }

      if (step % 200 == 199) {
        const double r = st[1], mu = std::cos(st[2]);
        const double k_cur[4] = {st[4], st[5], st[6], st[7]};
        const double f_cur[4] = {st[8], st[9], st[10], st[11]};
        const pol::WPConst wp_cur = pol::wp_const(a, r, mu, k_cur, f_cur);
        CHECK(std::abs(wp_cur.k1 - wp0.k1) < 1e-11);
        CHECK(std::abs(wp_cur.k2 - wp0.k2) < 1e-11);

        double f_rec[4];
        pol::wp_reconstruct(a, r, mu, k_cur, wp0, f_rec);
        CHECK(f_rec[0] == 0.0);
        CHECK(std::abs(bl_dot(a, r, mu, f_rec, k_cur)) < 1e-12);
        CHECK(bl_dot(a, r, mu, f_rec, f_rec) == doctest::Approx(1.0).epsilon(1e-12));

        // Compare against numerically transported f_cur projected into f^t = 0 gauge.
        const double alpha = f_cur[0] / k_cur[0];
        for (int i = 0; i < 4; ++i) {
          CHECK(std::abs(f_rec[i] - (f_cur[i] - alpha * k_cur[i])) < 1e-10);
        }
      }
    }
  }
}

TEST_CASE("polarized_rt: wp_reconstruct special kinematics, bl_to_ks_vec, and fluid_frame_chi") {
  // Test special kinematic points: k^theta = 0 (equatorial), k^r = 0 (turning point), k^phi = 0 (meridional)
  for (double a : {0.0, 0.94}) {
    const double r = 5.0;
    const double cases[3][4] = {
      {M_PI / 2.0, 0.3, 0.0, 0.2},
      {M_PI / 2.0, 0.0, 0.2, 0.1},
      {1.0,        0.3, 0.2, 0.0}
    };
    for (const auto& c : cases) {
      const double th = c[0], mu = std::cos(th), kr = c[1], kth = c[2], kph = c[3];
      double g[4][4];
      pol::bl_metric(a, r, mu, g);
      const double qa = g[0][0], qb = 2.0 * g[0][3] * kph;
      const double qc = g[1][1] * kr * kr + g[2][2] * kth * kth + g[3][3] * kph * kph;
      const double kt = (-qb - std::sqrt(qb * qb - 4.0 * qa * qc)) / (2.0 * qa);
      const double k_bl[4] = {kt, kr, kth, kph};

      const double k_cov[4] = {
        g[0][0] * kt + g[0][3] * kph,
        g[1][1] * kr,
        g[2][2] * kth,
        g[3][0] * kt + g[3][3] * kph
      };
      double f_bl[4] = {0.22, 0.31, -0.42, 0.0};
      if (std::abs(k_cov[3]) > 1e-12) {
        f_bl[3] = -(k_cov[0] * f_bl[0] + k_cov[1] * f_bl[1] + k_cov[2] * f_bl[2]) / k_cov[3];
      } else {
        f_bl[3] = 0.5;
        f_bl[2] = -(k_cov[0] * f_bl[0] + k_cov[1] * f_bl[1] + k_cov[3] * f_bl[3]) / k_cov[2];
      }
      const double fn = std::sqrt(bl_dot(a, r, mu, f_bl, f_bl));
      for (int i = 0; i < 4; ++i) f_bl[i] /= fn;

      const pol::WPConst wp = pol::wp_const(a, r, mu, k_bl, f_bl);
      double f_rec[4];
      pol::wp_reconstruct(a, r, mu, k_bl, wp, f_rec);
      const double alpha = f_bl[0] / k_bl[0];
      for (int i = 0; i < 4; ++i) {
        CHECK(std::abs(f_rec[i] - (f_bl[i] - alpha * k_bl[i])) < 1e-12);
      }

      // Check BL -> KS transformation preserves inner products and ks_metric is the inverse of grmhd::ks_inverse.
      double gks[7];
      pol::ks_metric(a, r, mu, gks);
      double g_mat[4][4] = {};
      g_mat[0][0] = gks[0];
      g_mat[0][1] = g_mat[1][0] = gks[1];
      g_mat[0][3] = g_mat[3][0] = gks[2];
      g_mat[1][1] = gks[3];
      g_mat[1][3] = g_mat[3][1] = gks[4];
      g_mat[2][2] = gks[5];
      g_mat[3][3] = gks[6];
      double gi[4][4];
      grmhd::ks_inverse(a, r, th, gi);
      for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
          double prod = 0.0;
          for (int k = 0; k < 4; ++k) prod += g_mat[i][k] * gi[k][j];
          CHECK(prod == doctest::Approx(i == j ? 1.0 : 0.0).epsilon(1e-12).scale(1.0));
        }
      }
      double k_ks[4], f_ks[4];
      pol::bl_to_ks_vec(a, r, k_bl, k_ks);
      pol::bl_to_ks_vec(a, r, f_rec, f_ks);
      CHECK(std::abs(pol::ks_dot(gks, k_ks, k_ks)) < 1e-12);
      CHECK(std::abs(pol::ks_dot(gks, f_ks, k_ks)) < 1e-12);
      CHECK(pol::ks_dot(gks, f_ks, f_ks) == doctest::Approx(1.0).epsilon(1e-12));
    }
  }

  // Test fluid_frame_chi in boosted Kerr-Schild frame:
  // Construct orthonormal fluid tetrad (u, n_hat, e1, e2), rotate b_hat by known angle chi0, check recovery.
  const double a = 0.94, r = 6.0, th = 1.2, mu = std::cos(th);
  double gks[7];
  pol::ks_metric(a, r, mu, gks);
  // Fluid 4-velocity u^mu = u^t (1, 0, 0, Omega) normalized to u . u = -1.
  const double Omega = 1.0 / (std::pow(r, 1.5) + a);
  double u_ks[4] = {1.0, -0.05, 0.02, Omega};
  const double u_norm = std::sqrt(-pol::ks_dot(gks, u_ks, u_ks));
  for (int i = 0; i < 4; ++i) u_ks[i] /= u_norm;

  // Build spatial triad orthogonal to u_ks via Gram-Schmidt.
  double n_hat[4] = {0.0, 1.0, 0.3, 0.2};
  double e1[4] = {0.0, 0.1, 1.0, -0.2};
  double e2[4] = {0.0, -0.2, 0.1, 1.0};
  auto ortho_u = [&](double v[4]) {
    const double vu = pol::ks_dot(gks, v, u_ks);  // since u.u = -1
    for (int i = 0; i < 4; ++i) v[i] += vu * u_ks[i];
  };
  auto normalize_s = [&](double v[4]) {
    const double inv = 1.0 / std::sqrt(pol::ks_dot(gks, v, v));
    for (int i = 0; i < 4; ++i) v[i] *= inv;
  };
  ortho_u(n_hat); normalize_s(n_hat);
  ortho_u(e1);
  {
    const double d = pol::ks_dot(gks, e1, n_hat);
    for (int i = 0; i < 4; ++i) e1[i] -= d * n_hat[i];
  }
  normalize_s(e1);
  ortho_u(e2);
  {
    const double d1 = pol::ks_dot(gks, e2, n_hat);
    const double d2 = pol::ks_dot(gks, e2, e1);
    for (int i = 0; i < 4; ++i) e2[i] -= d1 * n_hat[i] + d2 * e1[i];
  }
  normalize_s(e2);

  // Photon k = omega * (u + n_hat) (null, k . e1 = k . e2 = 0), plus arbitrary gauge shift + 0.4 * k on e1, e2.
  const double k_ks[4] = {
    1.7 * (u_ks[0] + n_hat[0]),
    1.7 * (u_ks[1] + n_hat[1]),
    1.7 * (u_ks[2] + n_hat[2]),
    1.7 * (u_ks[3] + n_hat[3])
  };
  const double e1_gauge[4] = {e1[0] + 0.4 * k_ks[0], e1[1] + 0.4 * k_ks[1], e1[2] + 0.4 * k_ks[2], e1[3] + 0.4 * k_ks[3]};
  const double e2_gauge[4] = {e2[0] - 0.3 * k_ks[0], e2[1] - 0.3 * k_ks[1], e2[2] - 0.3 * k_ks[2], e2[3] - 0.3 * k_ks[3]};

  const double thB_true = 1.1;
  const double chi_true = -0.73;
  const double cb = std::cos(thB_true), sb = std::sin(thB_true);
  double b_ks[4];
  for (int i = 0; i < 4; ++i) {
    b_ks[i] = 5.0 * (cb * n_hat[i] + sb * (std::cos(chi_true) * e1[i] + std::sin(chi_true) * e2[i]));
  }
  double cos_thB = 0.0;
  const double chi = pol::fluid_frame_chi(gks, k_ks, u_ks, b_ks, e1_gauge, e2_gauge, cos_thB);
  CHECK(cos_thB == doctest::Approx(cb).epsilon(1e-12));
  CHECK(chi == doctest::Approx(chi_true).epsilon(1e-12));
}

TEST_CASE("polarized_rt: Test 2 - step_mueller vs RK4 across thin, thick (tau=10), and stiff Faraday (rho_V*ds=100)") {
  // Case A: Optically thin with full emission, absorption, and rotated Faraday terms.
  {
    const pol::PolCoeffs c_al{1.2, -0.84, 0.0, 0.15, 0.04, -0.025, 0.0, 0.004, -0.06, 0.09, 0.0};
    const pol::PolCoeffs c = pol::rotate_coeffs(c_al, 0.47);
    const double ds = 1.0;

    double S_mueller[4] = {2.0, 0.5, -0.3, 0.2};
    const int n_sub = 2000;
    const double h = ds / double(n_sub);
    double M[16], E[4];
    pol::step_mueller(c, h, M, E);
    for (int i = 0; i < n_sub; ++i) pol::apply_step(M, E, S_mueller);

    double S_rk4[4] = {2.0, 0.5, -0.3, 0.2};
    rk4_radiative_transfer(c, ds, 2000, S_rk4);
    for (int i = 0; i < 4; ++i) {
      CHECK(std::abs(S_mueller[i] - S_rk4[i]) < 1e-10);
    }
  }

  // Case B: Optically thick (tau = 10) pure absorption + emission in a single step_mueller call.
  {
    const pol::PolCoeffs c_al{25.0, -17.5, 0.0, 3.2, 10.0, -6.5, 0.0, 1.1, 0.0, 0.0, 0.0};
    const pol::PolCoeffs c = pol::rotate_coeffs(c_al, -0.61);
    const double ds = 1.0;  // tauI = 10

    double S_mueller[4] = {4.0, 1.2, -0.9, 0.5};
    double M[16], E[4];
    pol::step_mueller(c, ds, M, E);
    pol::apply_step(M, E, S_mueller);

    double S_rk4[4] = {4.0, 1.2, -0.9, 0.5};
    rk4_radiative_transfer(c, ds, 2000, S_rk4);
    for (int i = 0; i < 4; ++i) {
      CHECK(std::abs(S_mueller[i] - S_rk4[i]) < 1e-10);
    }
  }

  // Case C1: Stiff pure Faraday rotation/conversion (rho_V * ds = 100) in a SINGLE step_mueller call.
  {
    const pol::PolCoeffs c{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0, 0.0};
    const double ds = 1.0;
    double S_mueller[4] = {3.0, 1.2, -0.8, 0.4};
    double M[16], E[4];
    pol::step_mueller(c, ds, M, E);
    pol::apply_step(M, E, S_mueller);

    // Exact rotation by 100 rad around V-axis: Q' = cos(100)Q - sin(100)U, U' = sin(100)Q + cos(100)U.
    CHECK(S_mueller[0] == doctest::Approx(3.0).epsilon(1e-14));
    CHECK(S_mueller[1] == doctest::Approx(std::cos(100.0) * 1.2 - std::sin(100.0) * (-0.8)).epsilon(1e-12));
    CHECK(S_mueller[2] == doctest::Approx(std::sin(100.0) * 1.2 + std::cos(100.0) * (-0.8)).epsilon(1e-12));
    CHECK(S_mueller[3] == doctest::Approx(0.4).epsilon(1e-14));

    // Also verify against high-resolution RK4 (at rho_V*ds = 100, 2000 RK4 substeps have ~5e-6 phase error; 40000 gives < 1e-10).
    double S_rk4[4] = {3.0, 1.2, -0.8, 0.4};
    rk4_radiative_transfer(c, ds, 40000, S_rk4);
    for (int i = 0; i < 4; ++i) {
      CHECK(std::abs(S_mueller[i] - S_rk4[i]) < 1e-10);
    }
  }

  // Case C2: Coupled stiff Faraday (rho_V * ds = 100, rho_Q * ds = 20) with optically thick absorption/emission (tau = 10).
  {
    const pol::PolCoeffs c_al{25.0, -18.0, 0.0, 2.5, 10.0, -6.5, 0.0, 0.9, -20.0, 100.0, 0.0};
    const pol::PolCoeffs c = pol::rotate_coeffs(c_al, 0.35);
    const double ds = 1.0;

    double S_mueller[4] = {3.0, 1.0, -0.5, 0.2};
    const int n_sub = 20000;
    const double h = ds / double(n_sub);
    double M[16], E[4];
    pol::step_mueller(c, h, M, E);
    for (int i = 0; i < n_sub; ++i) pol::apply_step(M, E, S_mueller);

    double S_rk4[4] = {3.0, 1.0, -0.5, 0.2};
    rk4_radiative_transfer(c, ds, 40000, S_rk4);
    for (int i = 0; i < 4; ++i) {
      CHECK(std::abs(S_mueller[i] - S_rk4[i]) < 5e-8);
    }
  }

  // Case D: Small-angle Faraday + small-tauP Taylor branches (< 1e-4) vs RK4.
  {
    const pol::PolCoeffs c{1.5, -0.4, 0.3, 0.1, 0.5, 1e-7, -1e-7, 1e-7, 2e-6, -3e-6, 1e-6};
    const double ds = 1.0;
    double S_mueller[4] = {1.0, 0.2, -0.1, 0.05};
    const int n_sub = 100;
    double M[16], E[4];
    pol::step_mueller(c, ds / n_sub, M, E);
    for (int i = 0; i < n_sub; ++i) pol::apply_step(M, E, S_mueller);

    double S_rk4[4] = {1.0, 0.2, -0.1, 0.05};
    rk4_radiative_transfer(c, ds, 2000, S_rk4);
    for (int i = 0; i < 4; ++i) {
      CHECK(std::abs(S_mueller[i] - S_rk4[i]) < 1e-11);
    }
  }
}

TEST_CASE("polarized_rt: Test 3 - physicality I >= sqrt(Q^2+U^2+V^2), LTE saturation, and thermal coefficients") {
  const double ne = 1e6, B = 20.0, nu = 2.3e11;

  for (int model : {0, 1}) {
    for (double Theta_e : {0.3, 1.0, 10.0, 50.0}) {
      const double Te = Theta_e * synch::kMe * synch::kC * synch::kC / synch::kKb;
      const double Bnu = synch::planck(nu, Te);
      const double cos_thB = 0.6;
      const pol::PolCoeffs c_al = pol::coeffs_aligned(ne, Theta_e, B, cos_thB, nu, model);
      REQUIRE(c_al.jI > 0.0);
      CHECK(c_al.jQ < 0.0);
      CHECK(c_al.jV > 0.0);
      CHECK(c_al.rV > 0.0);
      // conversion changes sign near nu / nu_c ~ 1.5 (Dexter 2016, B2), where X ~ 24: negative below, positive above in this basis
      const double Xf = Theta_e * std::sqrt(std::sqrt(2.0) * 0.8 * 1000.0 * synch::nu_B(B) / nu);  // sin(theta_B) = 0.8
      if (Xf < 20.0) CHECK(c_al.rQ < 0.0);
      if (Xf > 30.0) CHECK(c_al.rQ > 0.0);
      CHECK(c_al.jU == 0.0);
      CHECK(c_al.aU == 0.0);
      CHECK(c_al.rU == 0.0);

      // Polarization ceiling: sqrt(jQ^2 + jV^2) <= 0.99 * jI
      CHECK(std::hypot(c_al.jQ, c_al.jV) <= 0.99 * c_al.jI * (1.0 + 1e-12));

      // Sign flip on cos_thB -> -cos_thB: jV and rV reverse sign, jI, jQ, rQ stay invariant.
      const pol::PolCoeffs c_neg = pol::coeffs_aligned(ne, Theta_e, B, -cos_thB, nu, model);
      CHECK(c_neg.jI == doctest::Approx(c_al.jI).epsilon(1e-14).scale(0));
      CHECK(c_neg.jQ == doctest::Approx(c_al.jQ).epsilon(1e-14).scale(0));
      CHECK(c_neg.rQ == doctest::Approx(c_al.rQ).epsilon(1e-14).scale(0));
      CHECK(c_neg.jV == doctest::Approx(-c_al.jV).epsilon(1e-14).scale(0));
      CHECK(std::abs(c_neg.rV + c_al.rV) <= 1e-14 * std::abs(c_al.rV));  // relative, and exact where rV = 0

      // Rotate into arbitrary screen basis and step across optical depths.
      const pol::PolCoeffs c = pol::rotate_coeffs(c_al, 0.85);
      const double ds_tau1 = 1.0 / c.aI;

      // Start from maximally polarized initial state: I0 = sqrt(Q0^2 + U0^2 + V0^2)
      double S[4] = {1.5 * Bnu, 0.9 * Bnu, -0.8 * Bnu, std::sqrt(1.5 * 1.5 - 0.9 * 0.9 - 0.8 * 0.8) * Bnu};
      double M[16], E[4];
      pol::step_mueller(c, 0.1 * ds_tau1, M, E);
      for (int k = 0; k < 20; ++k) {
        pol::apply_step(M, E, S);
        const double pol_mag = std::sqrt(S[1] * S[1] + S[2] * S[2] + S[3] * S[3]);
        CHECK(S[0] > 0.0);
        CHECK(S[0] >= pol_mag * (1.0 - 1e-12));
      }

      // Exact LTE saturation S -> (B_nu, 0, 0, 0) as tau -> inf (tau_m >= 100 guarantees exp(-tau_m) < 1e-43).
      double S_lte[4] = {0.5 * Bnu, 0.3 * Bnu, -0.2 * Bnu, 0.1 * Bnu};
      pol::step_mueller(c, 10000.0 * ds_tau1, M, E);
      pol::apply_step(M, E, S_lte);
      CHECK(S_lte[0] == doctest::Approx(Bnu).epsilon(1e-12).scale(0));
      CHECK(std::abs(S_lte[1]) < 1e-12 * Bnu);
      CHECK(std::abs(S_lte[2]) < 1e-12 * Bnu);
      CHECK(std::abs(S_lte[3]) < 1e-12 * Bnu);
    }
  }

  // Test polarization ceiling clamp in extreme low-frequency / low-Theta_e regime & xp > 80 cutoff.
  const pol::PolCoeffs c_ceil = pol::coeffs_aligned(1e5, 0.25, 1.0, 0.99, 1e7, 0);
  CHECK(std::hypot(c_ceil.jQ, c_ceil.jV) <= 0.99 * c_ceil.jI * (1.0 + 1e-12));

  const pol::PolCoeffs c_wien = pol::coeffs_aligned(1e5, 0.5, 10.0, 0.5, 1e22, 1);
  CHECK(c_wien.aI == 0.0);
  CHECK(c_wien.aQ == 0.0);
  CHECK(c_wien.aV == 0.0);

  // Check underflow-safe Bessel ratios down to very cold Theta_e = 1e-4 (z = 1e4).
  CHECK(pol::K0_over_K2(1e4) == doctest::Approx(1.0).epsilon(1e-3));
  CHECK(pol::K1_over_K2(1e4) == doctest::Approx(1.0).epsilon(1e-3));
  const pol::PolCoeffs c_cold = pol::coeffs_aligned(1e4, 1e-4, 5.0, 0.7, 1e10, 0);
  CHECK(std::isfinite(c_cold.rV));
  CHECK(std::isfinite(c_cold.rQ));
  CHECK(c_cold.rV > 0.0);
}

TEST_CASE("polarized_rt: Faraday rotation and conversion match reference values (Shcherbakov 2008 eqs. 33-38, Dexter 2016 eq. B13)") {
  // Reference: maxwell_juettner_rho_V and maxwell_juettner_rho_Q of ipole (src/symphony/maxwell_juettner_fits.c, commit 7f7a482), the two functions
  // compiled unchanged with this project's physical constants, dexter_fit = 0 as ipole's transport sets it: g(X) (Shcherbakov eq. 38) multiplies
  // the rotation, f(X) (eq. 37, with Dexter's low-frequency term B13) the conversion. Dexter's arXiv preprint prints X^(1/2) in B6; the original
  // has X^1.2. ipole's Q, U basis is ours turned by 180 degrees, so r_Q = -rho_Q; r_V = rho_V. n_e = 1e5 cm^-3, B = 30 G.
  struct Ref { double Th, cth, X, nu, rho_V, rho_Q; };
  const Ref refs[] = {
      {   10,  0.50,  0.5, 41140390068330.258, 5.089551199276e-19, 3.759628796564e-21},
      {   10,  0.50,    3, 1142788613009.1738, 6.536087075304e-16, 1.811548971050e-16},
      {   10,  0.50,    5, 411403900683.30255, 5.008823714758e-15, 2.723122987765e-15},
      {   10,  0.50,   10, 102850975170.82564, 7.889515885030e-14, 4.700884395534e-14},
      {   10, -0.50,   20, 25712743792.706409, -1.229220314079e-12, 1.677288803640e-13},
      {   10,  0.50,   40, 6428185948.1766024, 1.887524273679e-11, -4.634782685400e-12},
      {   30,  0.20,   80, 16363489948.861511, 1.767827761160e-13, -4.746833331293e-13},
      {   10,  0.50,  115, 777701135.5071882, 1.173574006505e-09, -5.863985571366e-10},
      {   30,  0.50,  200, 2314146941.3435769, 1.997681467690e-11, -1.754019305015e-11},
      {   50, -0.70,  500, 848130868.65418708, -7.554895204781e-11, -3.507387371682e-11},
      {    1,  0.50,    2, 25712743792.706413, 2.759758806336e-11, 1.769745698340e-12},
      {  100,  0.90,   30, 575190988182.13062, 8.392249397744e-17, -1.537967856403e-17},
  };
  for (const Ref& r : refs) {
    const pol::PolCoeffs c = pol::coeffs_aligned(1e5, r.Th, 30.0, r.cth, r.nu, 0);
    INFO("Theta_e = " << r.Th << " cos = " << r.cth << " X = " << r.X);
    CHECK(c.rV == doctest::Approx(r.rho_V).epsilon(1e-6).scale(0));
    CHECK(c.rQ == doctest::Approx(-r.rho_Q).epsilon(1e-6).scale(0));
  }
  // along the field there is no conversion, and nothing may turn into NaN (X = 0 in the fits)
  const pol::PolCoeffs along = pol::coeffs_aligned(1e5, 10.0, 30.0, 1.0, 230e9, 0);
  CHECK(along.rQ == 0.0);
  CHECK(std::isfinite(along.rV));
  CHECK(along.rV > 0.0);
}

TEST_CASE("polarized_rt: the Faraday fits shared with the GPU kernel agree in float and double, and keep their limits") {
  CHECK(pol::faraday_fits(0.0).f == doctest::Approx(1.0).epsilon(1e-12));
  CHECK(pol::faraday_fits(0.0).g == 1.0);
  for (double X = 1e-3; X < 3e3; X *= 1.07) {
    const auto d = pol::faraday_fits(X);
    const auto f = pol::faraday_fits(float(X));
    INFO("X = " << X);
    CHECK(std::abs(f.f - d.f) < 2e-6);  // f crosses zero: absolute bound (f is of order 1 at small X)
    CHECK(std::abs(f.g - d.g) < 2e-6);
    if (X > 300.0) CHECK(d.f == doctest::Approx(-std::pow(2.0, -1.0 / 3.0) / std::pow(3.0, 23.0 / 6.0) * M_PI * 1e4 * std::pow(X, -8.0 / 3.0)).epsilon(1e-3).scale(0));
  }
}

TEST_CASE("polarized_rt: Test 4 - unpolarized limit matches scalar bhs::synch to < 1e-12") {
  const double ne = 5e5, Theta_e = 12.0, B = 15.0, cos_thB = 0.5, nu = 2.3e11;
  const double sin_thB = std::sqrt(1.0 - cos_thB * cos_thB);

  for (int model : {0, 1}) {
    const pol::PolCoeffs c_full = pol::coeffs_aligned(ne, Theta_e, B, cos_thB, nu, model);
    const double j_scalar = (model == 1) ? synch::j_I_leung(ne, Theta_e, B, sin_thB, nu)
                                         : synch::j_I(ne, Theta_e, B, sin_thB, nu);
    const double a_scalar = synch::alpha_nu(ne, Theta_e, B, sin_thB, nu, model);

    CHECK(c_full.jI == doctest::Approx(j_scalar).epsilon(1e-12).scale(0));
    CHECK(c_full.aI == doctest::Approx(a_scalar).epsilon(1e-12).scale(0));

    // Unpolarized radiative transfer: Q=U=V=0, jQ=jV=aQ=aV=rQ=rV=0.
    const pol::PolCoeffs c_unpol{c_full.jI, 0.0, 0.0, 0.0, c_full.aI, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (double tau : {0.0, 1e-3, 1.0, 10.0}) {
      const double ds = (tau == 0.0) ? 1e8 : (tau / c_full.aI);
      const pol::PolCoeffs c_use = (tau == 0.0)
          ? pol::PolCoeffs{c_full.jI, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}
          : c_unpol;

      const double I0 = 1e-12;
      double S[4] = {I0, 0.0, 0.0, 0.0};
      double M[16], E[4];
      pol::step_mueller(c_use, ds, M, E);
      pol::apply_step(M, E, S);

      const double I_exact = (tau == 0.0)
          ? (I0 + c_use.jI * ds)
          : (I0 * std::exp(-tau) + (c_use.jI / c_use.aI) * (-std::expm1(-tau)));
      CHECK(S[0] == doctest::Approx(I_exact).epsilon(1e-12).scale(0));
      CHECK(S[1] == 0.0);
      CHECK(S[2] == 0.0);
      CHECK(S[3] == 0.0);
    }
  }
}
