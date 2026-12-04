#pragma once
// Polarized general-relativistic radiative transfer (GRRT) core:
//   1. Thermal synchrotron polarized emission, Kirchhoff absorption, and Shcherbakov Faraday rotation/conversion (CGS).
//   2. Unconditionally-stable 4x4 Strang-split Mueller step (exact 3-eigenvalue absorption/emission + Rodrigues Faraday rotation).
//   3. Exact Kerr Walker-Penrose parallel transport in Boyer-Lindquist coordinates, BL->KS transform, and fluid-frame pitch angle.
//
// References:
//   - Walker & Penrose (1970), Commun. Math. Phys. 18, 265
//   - Shcherbakov (2008), ApJ 688, 695
//   - Leung, Gammie & Noble (2011), ApJ 737, 21
//   - Dexter (2016), MNRAS 462, 115 (Appendix A)
//   - Pandya, Zhang, Chandra & Gammie (2016), ApJ 822, 34
//   - Moscibrodzka & Gammie (2018), MNRAS 475, 43 (Appendix A2)
//
// Basis & sign conventions (IAU/IEEE):
//   - Radiative transfer ODE in plasma frame: dS/ds = J - K S, where S = (I, Q, U, V)^T,
//     J = (jI, jQ, jU, jV)^T, and K = K_abs + K_far with
//       K_abs = [[aI, aQ, aU, aV], [aQ, aI, 0, 0], [aU, 0, aI, 0], [aV, 0, 0, aI]],
//       K_far = [[0, 0, 0, 0], [0, 0, rV, -rU], [0, -rV, 0, rQ], [0, rU, -rQ, 0]],
//     so d(Q, U, V)/ds = (rQ, rU, rV) x (Q, U, V) under pure Faraday effects.
//   - Aligned frame (e1 || B_perp, e2 = k_hat x e1):
//     * Synchrotron electric field E is perpendicular to B_perp (along e2), so jQ < 0 and jU = aU = rU = 0.
//     * For cos_thB > 0 (B pointing toward the observer along +k), IAU circular polarization has jV > 0 and rV > 0,
//       while linear-to-circular Faraday conversion has rQ < 0 (O-mode phase lag relative to X-mode).
//   - Rotating from the aligned frame to a transported screen basis (e1', e2') where B_perp sits at angle chi
//     from e1' toward e2' (chi = atan2(b_proj . e2', b_proj . e1')):
//       Q_rot =  cos(2*chi) * Q_al - sin(2*chi) * U_al
//       U_rot =  sin(2*chi) * Q_al + cos(2*chi) * U_al
//   - Metric signature (-, +, +, +), geometric units G = c = M = 1 for spacetime coordinates.
#include <algorithm>
#include <cmath>

#include <bhs/kerr.hpp>
#include <bhs/faraday_fits.hpp>
#include <bhs/synchrotron.hpp>

namespace bhs::pol {

// ============================================================================
// 1. Modified Bessel functions & Thermal Synchrotron Polarized Coefficients
// ============================================================================

namespace detail {

// Polynomial approximations of K0(z), K1(z) from Abramowitz & Stegun 9.8.5-9.8.8.
// For z > 2, factors out exp(-z)/sqrt(z) so ratios K0/K2 and K1/K2 never suffer underflow.
inline void bessel_poly_large(double z, double& p0, double& p1) {
  const double u = 2.0 / z;
  p0 = 1.25331414 + u * (-0.07832358 + u * (0.02189568 + u * (-0.01062446 +
       u * (0.00587872 + u * (-0.00251540 + u * 0.00053208)))));
  p1 = 1.25331414 + u * (0.23498619 + u * (-0.03655620 + u * (0.01504268 +
       u * (-0.00780353 + u * (0.00325614 + u * -0.00068245)))));
}

inline void bessel_k01_small(double z, double& k0, double& k1) {
  const double lz = std::log(0.5 * z);
  const double y = (z / 3.75) * (z / 3.75);
  const double w = 0.25 * z * z;
  const double i0 = 1.0 + y * (3.5156229 + y * (3.0899424 + y * (1.2067492 +
                    y * (0.2659732 + y * (0.0360768 + y * 0.0045813)))));
  const double i1 = z * (0.5 + y * (0.87890594 + y * (0.51498869 + y * (0.15084934 +
                    y * (0.02658733 + y * (0.00301532 + y * 0.00032411))))));
  k0 = -lz * i0 + (-0.57721566 + w * (0.42278420 + w * (0.23069756 + w * (0.03488590 +
       w * (0.00262698 + w * (0.00010750 + w * 0.0000074))))));
  k1 = lz * i1 + (1.0 / z) * (1.0 + w * (0.15443144 + w * (-0.67278579 + w * (-0.18156897 +
       w * (-0.01919402 + w * (-0.00110404 + w * -0.00004686))))));
}

// Large-z asymptotic ratio K_nu(z) / (sqrt(pi/(2z)) exp(-z)), accurate to < 1e-14 for z > 500.
inline double bessel_asymp_scaled(double nu, double z) {
  const double a = 4.0 * nu * nu;
  const double inv8z = 1.0 / (8.0 * z);
  return 1.0 + (a - 1.0) * inv8z * (1.0 + (a - 9.0) * (0.5 * inv8z) * (1.0 + (a - 25.0) * (inv8z / 3.0)));
}

}  // namespace detail

inline double K0(double z) {
  if (!(z > 0.0)) return 0.0;
#if defined(__cpp_lib_math_special_functions)
  if (z <= 700.0) return std::cyl_bessel_k(0.0, z);
  return 0.0;
#else
  if (z <= 2.0) {
    double k0 = 0.0, k1 = 0.0;
    detail::bessel_k01_small(z, k0, k1);
    return k0;
  }
  if (z > 700.0) return 0.0;
  double p0 = 0.0, p1 = 0.0;
  detail::bessel_poly_large(z, p0, p1);
  return (std::exp(-z) / std::sqrt(z)) * p0;
#endif
}

inline double K1(double z) {
  if (!(z > 0.0)) return 0.0;
#if defined(__cpp_lib_math_special_functions)
  if (z <= 700.0) return std::cyl_bessel_k(1.0, z);
  return 0.0;
#else
  if (z <= 2.0) {
    double k0 = 0.0, k1 = 0.0;
    detail::bessel_k01_small(z, k0, k1);
    return k1;
  }
  if (z > 700.0) return 0.0;
  double p0 = 0.0, p1 = 0.0;
  detail::bessel_poly_large(z, p0, p1);
  return (std::exp(-z) / std::sqrt(z)) * p1;
#endif
}

inline double K2(double z) {
  if (!(z > 0.0)) return 0.0;
#if defined(__cpp_lib_math_special_functions)
  if (z <= 700.0) return std::cyl_bessel_k(2.0, z);
  return 0.0;
#else
  return synch::K2(z);
#endif
}

// Underflow-safe ratios K0(z)/K2(z) and K1(z)/K2(z) for all z > 0.
inline double K0_over_K2(double z) {
  if (!(z > 0.0)) return 0.0;
#if defined(__cpp_lib_math_special_functions)
  if (z <= 500.0) return std::cyl_bessel_k(0.0, z) / std::cyl_bessel_k(2.0, z);
  return detail::bessel_asymp_scaled(0.0, z) / detail::bessel_asymp_scaled(2.0, z);
#else
  if (z <= 2.0) {
    double k0 = 0.0, k1 = 0.0;
    detail::bessel_k01_small(z, k0, k1);
    return k0 / (k0 + 2.0 * k1 / z);
  }
  double p0 = 0.0, p1 = 0.0;
  detail::bessel_poly_large(z, p0, p1);
  return p0 / (p0 + 2.0 * p1 / z);
#endif
}

inline double K1_over_K2(double z) {
  if (!(z > 0.0)) return 0.0;
#if defined(__cpp_lib_math_special_functions)
  if (z <= 500.0) return std::cyl_bessel_k(1.0, z) / std::cyl_bessel_k(2.0, z);
  return detail::bessel_asymp_scaled(1.0, z) / detail::bessel_asymp_scaled(2.0, z);
#else
  if (z <= 2.0) {
    double k0 = 0.0, k1 = 0.0;
    detail::bessel_k01_small(z, k0, k1);
    return k1 / (k0 + 2.0 * k1 / z);
  }
  double p0 = 0.0, p1 = 0.0;
  detail::bessel_poly_large(z, p0, p1);
  return p1 / (p0 + 2.0 * p1 / z);
#endif
}

// Polarized radiative transfer coefficients in CGS:
//   jI, jQ, jU, jV [erg s^-1 cm^-3 Hz^-1 sr^-1]
//   aI, aQ, aU, aV [cm^-1]
//   rQ, rV, rU     [rad cm^-1]
// Note: rU is placed last with default 0.0 so both 10-field aligned aggregate initializers
//       and rotated coefficient structs (with non-zero rU) are supported seamlessly.
struct PolCoeffs {
  double jI = 0.0, jQ = 0.0, jU = 0.0, jV = 0.0;
  double aI = 0.0, aQ = 0.0, aU = 0.0, aV = 0.0;
  double rQ = 0.0, rV = 0.0, rU = 0.0;
};

// Dexter (2016) eq. A13 linear polarization kernel I_Q(x), x = nu / nu_c.
inline double I_Q(double x) {
  const double c = std::cbrt(x);
  return 2.5651 * (1.0 + 0.932 / c + 0.4998 / (c * c)) * std::exp(-1.8899 * c);
}

// Circular polarization kernel I_V(x) fitted to the Maxwell-Juttner Legg & Westfold (1968) / Melrose (1971) integral
// (4/3) * (1/x) int dz z e^-z [y K_{1/3}(y) + int_y^inf K_{1/3}(t) dt], y = x / z^2:
//   I_V(x) = 2.5651 * (x^(-1/3) + 1.855 x^(-2/3) + 0.9428 x^(-1)) * exp(-1.8899 x^(1/3))
// Matches the exact integral to < 0.9 % for x <= 3 and < 3 % up to x = 100, with exact x -> 0 and x -> inf limits.
inline double I_V(double x) {
  const double c = std::cbrt(x);
  const double inv_c = 1.0 / c;
  return 2.5651 * (inv_c + 1.855 * inv_c * inv_c + 0.9428 * inv_c * inv_c * inv_c) * std::exp(-1.8899 * c);
}

// Compute thermal synchrotron polarized coefficients in the aligned frame (e1 || B_perp, jU = aU = rU = 0).
// Parameters:
//   ne         electron number density [cm^-3]
//   Theta_e    dimensionless electron temperature k_B T_e / (m_e c^2)
//   B          magnetic field strength [G]
//   cos_thB    cos(theta_B) between photon k and magnetic field B in fluid frame, in [-1, 1]
//   nu         photon frequency in fluid frame [Hz]
//   emis_model 0 = Dexter (2016) / Mahadevan+1996 (matches bhs::synch::j_I)
//              1 = Leung, Gammie & Noble (2011) / Pandya+2016 (matches bhs::synch::j_I_leung)
inline PolCoeffs coeffs_aligned(double ne, double Theta_e, double B, double cos_thB, double nu, int emis_model = 0) {
  PolCoeffs out;
  if (!(ne > 0.0) || !(Theta_e > 0.0) || !(B > 0.0) || !(nu > 0.0)) return out;

  const double cth = std::clamp(cos_thB, -1.0, 1.0);
  const double sth = std::sqrt(std::max(0.0, 1.0 - cth * cth));
  const double nuB = synch::nu_B(B);
  const double z = 1.0 / Theta_e;

  // Emissivity & Kirchhoff absorptivity (vanish when sin(theta_B) == 0).
  if (sth > 0.0) {
    const double jI = (emis_model == 1) ? synch::j_I_leung(ne, Theta_e, B, sth, nu)
                                        : synch::j_I(ne, Theta_e, B, sth, nu);
    if (jI > 0.0) {
      const double nu_c = 1.5 * nuB * sth * Theta_e * Theta_e;
      const double x = nu / nu_c;
      const double ii = synch::I_I(x);
      const double iq = I_Q(x);
      const double iv = I_V(x);

      out.jI = jI;
      // e1 || B_perp => E_synch perp e1 => jQ < 0.
      out.jQ = (ii > 0.0) ? -jI * (iq / ii) : 0.0;
      // IAU sign: cos_thB > 0 => jV > 0.
      out.jV = (ii > 0.0) ? jI * (cth / (Theta_e * sth)) * (iv / ii) : 0.0;

      // Enforce physical polarization ceiling sqrt(jQ^2 + jV^2) <= 0.99 * jI.
      const double jp = std::hypot(out.jQ, out.jV);
      const double jmax = 0.99 * jI;
      if (jp > jmax && jp > 0.0) {
        const double scale = jmax / jp;
        out.jQ *= scale;
        out.jV *= scale;
      }

      // Kirchhoff's law: alpha_S = j_S / B_nu(T_e), zeroed for xp = h nu / (k_B T_e) > 80.
      const double Te = Theta_e * synch::kMe * synch::kC * synch::kC / synch::kKb;
      const double xp = synch::kH * nu / (synch::kKb * Te);
      if (xp <= 80.0) {
        const double Bnu = synch::planck(nu, Te);
        if (Bnu > 0.0) {
          out.aI = out.jI / Bnu;
          out.aQ = out.jQ / Bnu;
          out.aV = out.jV / Bnu;
        }
      }
    }
  }

  // Shcherbakov (2008) / Dexter (2016) transrelativistic Faraday rotativities rV and rQ.
  // X_f = Theta_e * sqrt(sqrt(2) * sin(theta_B) * 10^3 * nu_B / nu).
  const double Xf = Theta_e * std::sqrt(std::sqrt(2.0) * sth * 1000.0 * nuB / nu);
  const FaradayFits<double> fit = faraday_fits(Xf);  // faraday_fits.hpp, shared with the CUDA kernel

  const double re_c = (synch::kE * synch::kE) / (synch::kMe * synch::kC);  // e^2 / (m_e c) [cm^2 / s]
  // rV = (2 n_e e^2 nu_B cos(theta_B) / (m_e c nu^2)) * (K0(1/Theta_e)/K2(1/Theta_e)) * g(X_f)
  out.rV = (2.0 * ne * re_c * nuB * cth / (nu * nu)) * K0_over_K2(z) * fit.g;
  // rQ = -(n_e e^2 nu_B^2 sin^2(theta_B) / (m_e c nu^3)) * (K1(1/Theta_e)/K2(1/Theta_e) + 6 Theta_e) * f(X_f)
  out.rQ = -(ne * re_c * nuB * nuB * sth * sth / (nu * nu * nu)) * (K1_over_K2(z) + 6.0 * Theta_e) * fit.f;

  return out;
}

// ============================================================================
// 2. Unconditionally-Stable 4x4 Strang-Split Mueller Integrator
// ============================================================================

// Rotate a Stokes (Q, U) pair by angle 2*chi:
//   Q' = cos(2*chi)*Q - sin(2*chi)*U
//   U' = sin(2*chi)*Q + cos(2*chi)*U
// Maps aligned-frame quantities into a transported screen basis where B_perp is at angle chi from e1 toward e2.
inline void rotate_stokes_basis(double two_chi, double& Q, double& U) {
  const double c = std::cos(two_chi);
  const double s = std::sin(two_chi);
  const double q = c * Q - s * U;
  const double u = s * Q + c * U;
  Q = q;
  U = u;
}

// Rotate aligned-frame PolCoeffs into the transported screen basis at angle chi.
inline PolCoeffs rotate_coeffs(const PolCoeffs& c_aligned, double chi) {
  PolCoeffs c = c_aligned;
  const double two_chi = 2.0 * chi;
  rotate_stokes_basis(two_chi, c.jQ, c.jU);
  rotate_stokes_basis(two_chi, c.aQ, c.aU);
  rotate_stokes_basis(two_chi, c.rQ, c.rU);
  return c;
}

// Exact 4x4 (row-major) Faraday rotation/conversion matrix exp(ds_half * K_far_neg) = R_F(ds_half),
// where d(Q, U, V)/ds = (rQ, rU, rV) x (Q, U, V). Identity on I, SO(3) Rodrigues rotation on (Q, U, V).
inline void faraday_matrix(double rQ, double rU, double rV, double ds_half, double R[16]) {
  for (int i = 0; i < 16; ++i) R[i] = 0.0;
  R[0] = 1.0;

  const double kQ = rQ * ds_half;
  const double kU = rU * ds_half;
  const double kV = rV * ds_half;
  const double phi2 = kQ * kQ + kU * kU + kV * kV;
  const double phi = std::sqrt(phi2);

  double c = 1.0, sinc = 1.0, c2 = 0.5;
  if (phi < 1e-4) {
    c = 1.0 - 0.5 * phi2 + (phi2 * phi2) / 24.0;
    sinc = 1.0 - phi2 / 6.0 + (phi2 * phi2) / 120.0;
    c2 = 0.5 - phi2 / 24.0 + (phi2 * phi2) / 720.0;
  } else {
    c = std::cos(phi);
    sinc = std::sin(phi) / phi;
    const double s_half = std::sin(0.5 * phi);
    c2 = 2.0 * s_half * s_half / phi2;
  }

  R[5]  = c + c2 * kQ * kQ;
  R[6]  = -sinc * kV + c2 * kQ * kU;
  R[7]  =  sinc * kU + c2 * kQ * kV;

  R[9]  =  sinc * kV + c2 * kU * kQ;
  R[10] = c + c2 * kU * kU;
  R[11] = -sinc * kQ + c2 * kU * kV;

  R[13] = -sinc * kU + c2 * kV * kQ;
  R[14] =  sinc * kQ + c2 * kV * kU;
  R[15] = c + c2 * kV * kV;
}

namespace detail {

// phi_1(x) = (1 - exp(-x)) / x, smooth at x -> 0.
inline double phi1(double x) {
  if (std::abs(x) <= 1e-4) {
    return 1.0 - x * (0.5 - x * (1.0 / 6.0 - x * (1.0 / 24.0 - x / 120.0)));
  }
  return -std::expm1(-x) / x;
}

// Moments M_n(tau) = int_0^1 u^n exp(-tau * u) du for n = 0..4, smooth for all tau >= 0.
inline void exp_moments(double tau, double m[5]) {
  if (tau <= 0.25) {
    for (int n = 0; n <= 4; ++n) {
      double s = 0.0;
      double term = 1.0;
      for (int k = 0; k <= 12; ++k) {
        s += term / double(n + k + 1);
        term *= -tau / double(k + 1);
      }
      m[n] = s;
    }
  } else {
    const double e = std::exp(-tau);
    const double inv = 1.0 / tau;
    m[0] = (1.0 - e) * inv;
    for (int n = 1; n <= 4; ++n) {
      m[n] = (double(n) * m[n - 1] - e) * inv;
    }
  }
}

}  // namespace detail

// Exact analytic 3-eigenvalue (aI, aI + aP, aI - aP) absorption + emission step (Moscibrodzka & Gammie 2018 App. A2):
//   S_out = O * S_in + E, where O[16] is row-major 4x4.
inline void abs_emis_step(double jI, double jQ, double jU, double jV,
                          double aI, double aQ, double aU, double aV,
                          double ds, double O[16], double E[4]) {
  for (int i = 0; i < 16; ++i) O[i] = 0.0;
  for (int i = 0; i < 4; ++i) E[i] = 0.0;

  if (ds == 0.0) {
    O[0] = O[5] = O[10] = O[15] = 1.0;
    return;
  }

  const double aP2 = aQ * aQ + aU * aU + aV * aV;
  const double aP = std::sqrt(aP2);
  const double tauI = aI * ds;
  const double tauP = aP * ds;

  // Small-polarization branch (aP <= 1e-30*aI or tauP <= 1e-4) avoids 0/0 cancellation completely.
  if (aP <= 1e-30 * std::abs(aI) || tauP <= 1e-4) {
    const double eI = std::exp(-tauI);
    const double tauP2 = tauP * tauP;
    const double sinhc = 1.0 + tauP2 / 6.0 + (tauP2 * tauP2) / 120.0;
    const double coshm1c = 0.5 + tauP2 / 24.0 + (tauP2 * tauP2) / 720.0;

    const double ds_eI = ds * eI;
    const double c_avg = eI * (1.0 + coshm1c * tauP2);
    const double s_over_aP = ds_eI * sinhc;
    const double cm1_over_aP2 = ds * ds_eI * coshm1c;

    O[0] = c_avg;
    O[1] = O[4]  = -s_over_aP * aQ;
    O[2] = O[8]  = -s_over_aP * aU;
    O[3] = O[12] = -s_over_aP * aV;

    const double aa[3] = {aQ, aU, aV};
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        O[4 * (i + 1) + (j + 1)] = (i == j ? eI : 0.0) + cm1_over_aP2 * aa[i] * aa[j];
      }
    }

    double m[5];
    detail::exp_moments(tauI, m);
    const double aj = aQ * jQ + aU * jU + aV * jV;
    const double w0 = ds * m[0];
    const double w_avg = ds * (m[0] + 0.5 * m[2] * tauP2 + (m[4] / 24.0) * tauP2 * tauP2);
    const double wdiff_over_aP = ds * ds * (m[1] + (m[3] / 6.0) * tauP2);
    const double wavgm0_over_aP2 = ds * ds * ds * (0.5 * m[2] + (m[4] / 24.0) * tauP2);

    E[0] = w_avg * jI - wdiff_over_aP * aj;
    const double jj[3] = {jQ, jU, jV};
    for (int i = 0; i < 3; ++i) {
      E[i + 1] = w0 * jj[i] + (wavgm0_over_aP2 * aj - wdiff_over_aP * jI) * aa[i];
    }
    return;
  }

  // General case: exact 3-eigenvalue decomposition in decaying exponentials exp(-tau_-) and exp(-tau_+).
  const double inv_aP = 1.0 / aP;
  const double u[3] = {aQ * inv_aP, aU * inv_aP, aV * inv_aP};

  const double tau_p = tauI + tauP;
  const double tau_m = tauI - tauP;
  const double eI = std::exp(-tauI);
  const double ep = std::exp(-tau_p);
  const double em = std::exp(-tau_m);

  const double c_avg = 0.5 * (em + ep);
  const double s_avg = 0.5 * (em - ep);

  O[0] = c_avg;
  O[1] = O[4]  = -s_avg * u[0];
  O[2] = O[8]  = -s_avg * u[1];
  O[3] = O[12] = -s_avg * u[2];

  const double c_diff = c_avg - eI;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      O[4 * (i + 1) + (j + 1)] = (i == j ? eI : 0.0) + c_diff * u[i] * u[j];
    }
  }

  const double w0 = ds * detail::phi1(tauI);
  const double wp = ds * detail::phi1(tau_p);
  const double wm = ds * detail::phi1(tau_m);
  const double w_avg = 0.5 * (wm + wp);
  const double w_diff = 0.5 * (wm - wp);

  const double uj = u[0] * jQ + u[1] * jU + u[2] * jV;
  const double jj[3] = {jQ, jU, jV};
  E[0] = w_avg * jI - w_diff * uj;
  for (int i = 0; i < 3; ++i) {
    E[i + 1] = w0 * jj[i] + ((w_avg - w0) * uj - w_diff * jI) * u[i];
  }
}

// Strang-split Mueller step: R_F(ds/2) * (O, E_abs) * R_F(ds/2),
// producing M_out[16] and E_out[4] such that S_out = M_out * S_in + E_out.
inline void step_mueller(const PolCoeffs& c_rot, double ds, double M_out[16], double E_out[4]) {
  double R[16], O[16], E_abs[4], RO[16];
  faraday_matrix(c_rot.rQ, c_rot.rU, c_rot.rV, 0.5 * ds, R);
  abs_emis_step(c_rot.jI, c_rot.jQ, c_rot.jU, c_rot.jV,
                c_rot.aI, c_rot.aQ, c_rot.aU, c_rot.aV, ds, O, E_abs);

  // RO = R * O
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      double s = 0.0;
      for (int k = 0; k < 4; ++k) s += R[4 * i + k] * O[4 * k + j];
      RO[4 * i + j] = s;
    }
  }
  // M_out = RO * R
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      double s = 0.0;
      for (int k = 0; k < 4; ++k) s += RO[4 * i + k] * R[4 * k + j];
      M_out[4 * i + j] = s;
    }
  }
  // E_out = R * E_abs
  for (int i = 0; i < 4; ++i) {
    double s = 0.0;
    for (int k = 0; k < 4; ++k) s += R[4 * i + k] * E_abs[k];
    E_out[i] = s;
  }
}

// Apply S <- M * S + E safely in-place.
inline void apply_step(const double M[16], const double E[4], double S[4]) {
  const double s0 = S[0], s1 = S[1], s2 = S[2], s3 = S[3];
  for (int i = 0; i < 4; ++i) {
    S[i] = M[4 * i + 0] * s0 + M[4 * i + 1] * s1 + M[4 * i + 2] * s2 + M[4 * i + 3] * s3 + E[i];
  }
}

// ============================================================================
// 3. Exact Kerr Walker-Penrose Parallel Transport & Fluid-Frame Projection
// ============================================================================

struct WPConst {
  double k1 = 0.0, k2 = 0.0;
};

// Covariant Boyer-Lindquist metric g_{mu nu} (M = 1, signature (-,+,+,+)) at (r, mu = cos theta).
inline void bl_metric(double a, double r, double mu, double g[4][4]) {
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) g[i][j] = 0.0;
  const double s2 = std::max(0.0, 1.0 - mu * mu);
  const double Sig = r * r + a * a * mu * mu;
  const double Del = kerr::delta(r, a);
  g[0][0] = -(1.0 - 2.0 * r / Sig);
  g[0][3] = g[3][0] = -2.0 * a * r * s2 / Sig;
  g[1][1] = Sig / Del;
  g[2][2] = Sig;
  g[3][3] = (r * r + a * a + 2.0 * a * a * r * s2 / Sig) * s2;
}

// Covariant Kerr-Schild metric packed into 7 independent non-zero components:
//   gks = {g_tt, g_tr, g_tphi, g_rr, g_rphi, g_thth, g_phph}.
inline void ks_metric(double a, double r, double mu, double gks[7]) {
  const double s2 = std::max(0.0, 1.0 - mu * mu);
  const double Sig = r * r + a * a * mu * mu;
  const double H = 2.0 * r / Sig;
  gks[0] = -(1.0 - H);
  gks[1] = H;
  gks[2] = -a * H * s2;
  gks[3] = 1.0 + H;
  gks[4] = -a * (1.0 + H) * s2;
  gks[5] = Sig;
  gks[6] = s2 * (Sig + a * a * s2 * (1.0 + H));
}

// Inner product g_{mu nu} u^mu v^nu using packed Kerr-Schild metric gks[7].
inline double ks_dot(const double gks[7], const double u[4], const double v[4]) {
  return gks[0] * u[0] * v[0]
       + gks[1] * (u[0] * v[1] + u[1] * v[0])
       + gks[2] * (u[0] * v[3] + u[3] * v[0])
       + gks[3] * u[1] * v[1]
       + gks[4] * (u[1] * v[3] + u[3] * v[1])
       + gks[5] * u[2] * v[2]
       + gks[6] * u[3] * v[3];
}

// Compute Walker-Penrose complex constant kappa_WP = k1 + i k2 = (r - i a mu)(A - i B)
// from Boyer-Lindquist photon wavevector k_bl[4] and polarization 4-vector f_bl[4] (k . f = 0).
inline WPConst wp_const(double a, double r, double mu, const double k_bl[4], const double f_bl[4]) {
  const double s2 = std::max(0.0, 1.0 - mu * mu);
  const double s = std::sqrt(s2);
  const double A = (k_bl[0] * f_bl[1] - k_bl[1] * f_bl[0])
                 + a * s2 * (k_bl[1] * f_bl[3] - k_bl[3] * f_bl[1]);
  const double B = s * ((r * r + a * a) * (k_bl[3] * f_bl[2] - k_bl[2] * f_bl[3])
                        - a * (k_bl[0] * f_bl[2] - k_bl[2] * f_bl[0]));
  return {r * A - a * mu * B, -(r * B + a * mu * A)};
}

// Algebraically reconstruct polarization vector f_bl[4] in Boyer-Lindquist coordinates
// in the spatial gauge f_bl[0] = 0, satisfying f . k = 0 and normalized to g_munu f^mu f^nu = 1.
// Handles a = 0 and special kinematic points (k^theta = 0, k^phi = 0, k^r = 0) via partial-pivoted 3x3 solve.
inline void wp_reconstruct(double a, double r, double mu, const double k_bl[4], const WPConst& wp, double f_bl[4]) {
  const double s2 = std::max(0.0, 1.0 - mu * mu);
  const double s = std::sqrt(s2);
  const double Sig = r * r + a * a * mu * mu;

  // Invert (r - i a mu)(A - i B) = k1 + i k2
  const double A = (r * wp.k1 - a * mu * wp.k2) / Sig;
  const double B = -(r * wp.k2 + a * mu * wp.k1) / Sig;

  double g[4][4];
  bl_metric(a, r, mu, g);
  const double k_r  = g[1][1] * k_bl[1];
  const double k_th = g[2][2] * k_bl[2];
  const double k_ph = g[3][0] * k_bl[0] + g[3][3] * k_bl[3];

  // 3x3 system for (f^r, f^theta, f^phi) with f^t = 0:
  //   (k^t - a s^2 k^phi) f^r + a s^2 k^r f^phi = A
  //   s ((r^2+a^2) k^phi - a k^t) f^theta - s (r^2+a^2) k^theta f^phi = B
  //   k_r f^r + k_th f^theta + k_ph f^phi = 0
  double M[3][4] = {
    {k_bl[0] - a * s2 * k_bl[3], 0.0, a * s2 * k_bl[1], A},
    {0.0, s * ((r * r + a * a) * k_bl[3] - a * k_bl[0]), -s * (r * r + a * a) * k_bl[2], B},
    {k_r, k_th, k_ph, 0.0}
  };

  bool ok = true;
  for (int col = 0; col < 3; ++col) {
    int piv = col;
    double best = std::abs(M[col][col]);
    for (int row = col + 1; row < 3; ++row) {
      if (std::abs(M[row][col]) > best) {
        best = std::abs(M[row][col]);
        piv = row;
      }
    }
    if (best < 1e-30) {
      ok = false;
      break;
    }
    if (piv != col) {
      for (int c = col; c < 4; ++c) std::swap(M[col][c], M[piv][c]);
    }
    for (int row = col + 1; row < 3; ++row) {
      const double fac = M[row][col] / M[col][col];
      for (int c = col; c < 4; ++c) M[row][c] -= fac * M[col][c];
    }
  }

  f_bl[0] = 0.0;
  if (ok) {
    double x[3] = {0.0, 0.0, 0.0};
    for (int row = 2; row >= 0; --row) {
      double rhs = M[row][3];
      for (int c = row + 1; c < 3; ++c) rhs -= M[row][c] * x[c];
      x[row] = rhs / M[row][row];
    }
    f_bl[1] = x[0];
    f_bl[2] = x[1];
    f_bl[3] = x[2];
  } else {
    // Degenerate case (e.g. purely radial Schwarzschild ray where kappa_WP = 0):
    // pick a unit spacelike vector orthogonal to k with f^t = 0.
    if (std::abs(k_th) >= std::abs(k_ph) && std::abs(k_th) > 1e-30) {
      f_bl[1] = 0.0;
      f_bl[3] = 1.0;
      f_bl[2] = -k_ph / k_th;
    } else if (std::abs(k_ph) > 1e-30) {
      f_bl[1] = 0.0;
      f_bl[2] = 1.0;
      f_bl[3] = -k_th / k_ph;
    } else {
      f_bl[1] = 0.0;
      f_bl[2] = 1.0;
      f_bl[3] = 0.0;
    }
  }

  double norm2 = 0.0;
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) norm2 += g[i][j] * f_bl[i] * f_bl[j];
  if (norm2 > 0.0) {
    const double inv_norm = 1.0 / std::sqrt(norm2);
    f_bl[1] *= inv_norm;
    f_bl[2] *= inv_norm;
    f_bl[3] *= inv_norm;
  }
}

// Transform contravariant 4-vector from Boyer-Lindquist to ingoing Kerr-Schild coordinates.
// Safe when v_bl and v_ks alias the same array.
inline void bl_to_ks_vec(double a, double r, const double v_bl[4], double v_ks[4]) {
  const double Del = kerr::delta(r, a);
  const double vt = v_bl[0], vr = v_bl[1], vth = v_bl[2], vph = v_bl[3];
  v_ks[0] = vt + (2.0 * r / Del) * vr;
  v_ks[1] = vr;
  v_ks[2] = vth;
  v_ks[3] = vph + (a / Del) * vr;
}

// Project transported screen basis (e1_ks, e2_ks) and magnetic field b_ks into the comoving fluid frame (u_ks),
// returning the EVPA rotation angle chi [rad] of B_perp from e1' toward e2', and setting cos_thB = b_hat . k_hat.
inline double fluid_frame_chi(const double gks[7], const double k_ks[4], const double u_ks[4],
                              const double b_ks[4], const double e1_ks[4], const double e2_ks[4],
                              double& cos_thB) {
  const double ku = ks_dot(gks, k_ks, u_ks);
  if (std::abs(ku) < 1e-30) {
    cos_thB = 0.0;
    return 0.0;
  }

  // Fluid-frame spatial photon direction n_hat = -(k / (k . u)) - u, normalized.
  double n[4];
  for (int i = 0; i < 4; ++i) n[i] = -k_ks[i] / ku - u_ks[i];
  const double nn = ks_dot(gks, n, n);
  if (!(nn > 0.0)) {
    cos_thB = 0.0;
    return 0.0;
  }
  const double inv_n = 1.0 / std::sqrt(nn);
  for (int i = 0; i < 4; ++i) n[i] *= inv_n;

  // Project basis vectors perpendicular to k in the fluid frame: e' = e - (e.u)/(k.u) k,
  // then Gram-Schmidt orthonormalize against u and n_hat (and e1' for e2').
  const double uu = ks_dot(gks, u_ks, u_ks);  // -1 for timelike u
  const double inv_uu = (std::abs(uu) > 1e-30) ? (1.0 / uu) : -1.0;

  auto project_basis = [&](const double e_in[4], double e_out[4]) {
    const double eu = ks_dot(gks, e_in, u_ks);
    const double c = eu / ku;
    for (int i = 0; i < 4; ++i) e_out[i] = e_in[i] - c * k_ks[i];
    const double ru = ks_dot(gks, e_out, u_ks) * inv_uu;
    const double rn = ks_dot(gks, e_out, n);
    for (int i = 0; i < 4; ++i) e_out[i] -= ru * u_ks[i] + rn * n[i];
  };

  double e1[4], e2[4];
  project_basis(e1_ks, e1);
  const double n1 = ks_dot(gks, e1, e1);
  if (!(n1 > 0.0)) {
    cos_thB = 0.0;
    return 0.0;
  }
  const double inv_e1 = 1.0 / std::sqrt(n1);
  for (int i = 0; i < 4; ++i) e1[i] *= inv_e1;

  project_basis(e2_ks, e2);
  const double e21 = ks_dot(gks, e2, e1);
  for (int i = 0; i < 4; ++i) e2[i] -= e21 * e1[i];
  const double n2 = ks_dot(gks, e2, e2);
  if (!(n2 > 0.0)) {
    cos_thB = 0.0;
    return 0.0;
  }
  const double inv_e2 = 1.0 / std::sqrt(n2);
  for (int i = 0; i < 4; ++i) e2[i] *= inv_e2;

  // Project magnetic field perpendicular to u_ks (already orthogonal in ideal MHD).
  const double bu = ks_dot(gks, b_ks, u_ks) * inv_uu;
  double bp[4];
  for (int i = 0; i < 4; ++i) bp[i] = b_ks[i] - bu * u_ks[i];
  const double b2 = ks_dot(gks, bp, bp);
  if (!(b2 > 0.0)) {
    cos_thB = 0.0;
    return 0.0;
  }
  const double inv_b = 1.0 / std::sqrt(b2);
  for (int i = 0; i < 4; ++i) bp[i] *= inv_b;

  cos_thB = std::clamp(ks_dot(gks, bp, n), -1.0, 1.0);
  const double b_e1 = ks_dot(gks, bp, e1);
  const double b_e2 = ks_dot(gks, bp, e2);
  return std::atan2(b_e2, b_e1);
}

}  // namespace bhs::pol
