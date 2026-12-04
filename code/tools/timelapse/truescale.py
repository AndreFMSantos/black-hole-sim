"""True-scale descent for video 2: real units for Sgr A* (M = 4.297e6 Msun) along a slow descent through circular Kerr orbits.

Same formulas as core/include/bhs/units.hpp (t_g = 21.16 s, r_g = 6.345e6 km; Omega = 1 / (r^1.5 + a); period = 2 pi (r^1.5 + a)).
The camera radius goes from R0 to R1 on a log scale over the clip; the HUD quotes the real distance and the real orbital period at that radius
(the visual rotation rate is constant: the clip does not pretend to show real time).
"""
import math

MSUN_T = 4.925490947e-6        # G Msun / c^3, s
C_KM_S = 299792.458
MASS = 4.297e6
TG = MSUN_T * MASS             # s per M
RG_KM = C_KM_S * TG            # km per M
A = 0.9375
R0, R1 = 500.0, 3.0


def radius(x):
    """camera radius (M) at the clip fraction x in [0, 1] (clamped), log-spaced"""
    x = min(1.0, max(0.0, x))
    return R0 * (R1 / R0) ** x


def period_s(r, a=A):
    return 2.0 * math.pi * (r ** 1.5 + a) * TG


def human_time(s):
    if s < 1e-3:
        return "%.1f us" % (s * 1e6)
    if s < 1.0:
        return "%.1f ms" % (s * 1e3)
    if s < 120.0:
        return "%.1f s" % s
    if s < 7200.0:
        return "%.1f min" % (s / 60.0)
    if s < 172800.0:
        return "%.1f h" % (s / 3600.0)
    return "%.1f d" % (s / 86400.0)


def hud(r, a=A):
    """one HUD line; only characters that are safe inside an ffmpeg drawtext/sendcmd argument"""
    km = r * RG_KM
    return "r = %.1f M   %.3g km   %.0f light-seconds   orbital period %s" % (r, km, r * TG, human_time(period_s(r, a)))


def sendcmd(frames, fps, dur, a=A, path=None):
    """text of a sendcmd file that re-initialises the drawtext@hud text on every frame"""
    lines = []
    for k in range(frames):
        t0 = k / fps
        lines.append("%.5f drawtext@hud reinit 'text=%s';" % (t0, hud(radius(t0 / dur), a)))
    txt = "\n".join(lines) + "\n"
    if path:
        open(path, "w").write(txt)
    return txt


def waypoints(total_s, dur, theta=75.0, deg_per_s=30.0, step=0.5):
    """route waypoints every `step` s up to total_s (the clip plus the overlap); the radius schedule runs over `dur`"""
    out, k = [], 0
    while k * step < total_s + step:
        t = k * step
        out.append({"t": round(t, 6), "r": radius(t / dur), "theta": theta, "phi": deg_per_s * t})
        k += 1
    return out
