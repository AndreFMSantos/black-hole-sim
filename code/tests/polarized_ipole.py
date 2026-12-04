#!/usr/bin/env python3
"""Black-box polarized GRRT validation against Illinois `data/ipole/ipole` & FP32 parity.

  polarized_ipole.py BINARY IPOLE DATA_DIR

Runs both `data/ipole/ipole` (black-box oracle on HDF5 GRMHD dumps) and `v4_0-metric-api --polarized`
on the converted `.bgm` snapshots (MAD a=0 frame 5500, and optionally MAD a=+0.94 frame 5500), verifying:
  1. Stokes physicality Q^2 + U^2 + V^2 <= I^2 at every pixel (no NaNs/infs).
  2. Exact sky-axis alignment against ipole HDF5 `.T[::-1]` (corr Q/U/V and arg(beta_2)).
  3. Total Stokes I flux parity, |m|_net, <|m|>, v_net, and |beta_2|.
  4. FP32 (`--prec float --polarized`) vs FP64 (`--prec double --polarized`) parity.
"""
import math
import os
import subprocess
import sys
import tempfile

import h5py
import numpy as np

APP = sys.argv[1]
IPOLE = sys.argv[2]
DATA = sys.argv[3]


def read_pfm_1ch(path):
    with open(path, "rb") as f:
        hdr = f.readline().strip()
        w, h = map(int, f.readline().split())
        scale = float(f.readline())
        data = np.frombuffer(f.read(), dtype="<f4" if scale < 0 else ">f4")
    nc = 3 if hdr == b"PF" else 1
    arr = data.reshape(h, w, nc)[..., 0][::-1].copy()  # flip PFM bottom-up to top-down
    return arr.astype(np.float64)


def norm_corr(a, b):
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    return float(np.sum(a * b) / max(1e-60, na * nb))


def wrap_deg(diff):
    return ((diff + 180.0) % 360.0) - 180.0


def metrics_from_stokes(I, Q, U, V):
    tot_I = float(np.sum(I))
    tot_Q = float(np.sum(Q))
    tot_U = float(np.sum(U))
    tot_V = float(np.sum(V))
    P = np.hypot(Q, U)
    m_net = math.hypot(tot_Q, tot_U) / max(1e-30, tot_I)
    m_avg = float(np.sum(P)) / max(1e-30, tot_I)
    v_net = tot_V / max(1e-30, tot_I)
    v_abs = float(np.sum(np.abs(V))) / max(1e-30, tot_I)

    # Complex linear polarization P_c = Q + i U and EHT beta_2 mode around center of light:
    ny, nx = I.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    cx = float(np.sum(xx * I)) / max(1e-30, tot_I)
    cy = float(np.sum(yy * I)) / max(1e-30, tot_I)
    # Image row y increases downward (North = -y), x increases rightward (East = -x)
    dx = -(xx - cx)  # East
    dy = -(yy - cy)  # North
    phi = np.arctan2(dx, dy)  # East of North
    mask = I > 0.01 * np.max(I)
    b2 = np.sum((Q[mask] + 1j * U[mask]) * np.exp(-2j * phi[mask])) / max(1e-30, float(np.sum(I[mask])))
    return {
        "tot_I": tot_I,
        "m_net": m_net,
        "m_avg": m_avg,
        "v_net": v_net,
        "v_abs": v_abs,
        "beta2_abs": float(abs(b2)),
        "beta2_arg_deg": float(math.degrees(math.atan2(b2.imag, b2.real))),
    }


def check_physicality(label, I, Q, U, V):
    for nm, arr in (("I", I), ("Q", Q), ("U", U), ("V", V)):
        if not np.all(np.isfinite(arr)):
            sys.exit(f"FAIL ({label}): non-finite values in Stokes {nm}")
    pol_mag = np.sqrt(Q * Q + U * U + V * V)
    excess = float(np.max(pol_mag - I * (1.0 + 1e-4) - 1e-25))
    if excess > 0.0:
        sys.exit(f"FAIL ({label}): Stokes physicality violated sqrt(Q^2+U^2+V^2) > I (excess={excess:.3e})")


def run_case(tmp, label, h5_path, bgm_path, munit="1e25", electrons="rhigh", rhigh=20, nx=128):
    case_dir = os.path.join(tmp, label)
    os.makedirs(case_dir, exist_ok=True)
    ip_h5 = os.path.join(case_dir, "ipole.h5")

    ip_cmd = [
        IPOLE,
        f"--dump={h5_path}",
        "--thetacam=17", "--phicam=0", "--freqcgs=230e9",
        "--MBH=6.5e9", f"--M_unit={munit}", "--dsource=16.8e6",
        "--fov=160", f"--nx={nx}", f"--ny={nx}",
        f"--outfile={ip_h5}",
    ]
    if electrons == "rhigh":
        ip_cmd += [f"--trat_large={rhigh}", "--trat_small=1"]
    else:
        ip_cmd += ["--trat_large=3", "--trat_small=3"]

    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "8")
    p_ip = subprocess.run(ip_cmd, env=env, capture_output=True, text=True)
    if p_ip.returncode != 0:
        sys.exit(f"ipole failed ({label}): {p_ip.stdout}{p_ip.stderr}")

    prefix = os.path.join(case_dir, "ours")
    shot_png = os.path.join(case_dir, "ours.png")
    our_cmd = [
        APP, "--nohud", "--nosky", "--runs", "1",
        "--disk-model", "grmhd", "--grmhd", bgm_path,
        "--munit", munit, "--mbh", "6.5e9",
        "--theta-e-min", "0", "--nu-ghz", "230",
        "--grmhd-sigma-cut", "1", "--grmhd-rcap", "100",
        "--theta", "17", "--phi", "0", "--dist", "1000",
        "--fov", "2.3994257002047", "--w", str(nx), "--h", str(nx),
        "--prec", "double", "--tol", "1e-8",
        "--polarized", "--stokes-out", prefix, "--shot", shot_png,
    ]
    if electrons == "rhigh":
        our_cmd += ["--electrons", "rhigh", "--rhigh", str(rhigh)]
    else:
        our_cmd += ["--electrons", "prop", "--th-e-ratio", "734.461069372"]

    p_us = subprocess.run(our_cmd, capture_output=True, text=True)
    if p_us.returncode != 0:
        sys.exit(f"renderer failed ({label}): {p_us.stdout}{p_us.stderr}")

    # Unpolarized parity check on same resolution/scene
    unpol_pfm = os.path.join(case_dir, "unpol.pfm")
    unpol_cmd = [a for a in our_cmd if a not in ("--polarized", "--stokes-out", prefix)]
    unpol_cmd += ["--radio-cal", "--d-pc", "16.8e6", "--radio-out", unpol_pfm]
    p_un = subprocess.run(unpol_cmd, capture_output=True, text=True)
    if p_un.returncode != 0:
        sys.exit(f"unpolarized check failed ({label}): {p_un.stdout}{p_un.stderr}")

    I_us = read_pfm_1ch(prefix + "_I.pfm")
    Q_us = read_pfm_1ch(prefix + "_Q.pfm")
    U_us = read_pfm_1ch(prefix + "_U.pfm")
    V_us = read_pfm_1ch(prefix + "_V.pfm")
    check_physicality(label, I_us, Q_us, U_us, V_us)

    # Convert our cgs I -> Jy/uas^2 and Jy total:
    # 1 Jy = 1e-23 erg s^-1 cm^-2 Hz^-1; 1 uas = pi/(180 * 3600 * 1e6) rad
    uas_rad = math.pi / (180.0 * 3600.0 * 1e6)
    cgs_to_jy_uas2 = (uas_rad * uas_rad) / 1e-23
    pix_uas2 = (160.0 / float(nx)) ** 2
    I_us_jy_uas2 = I_us * cgs_to_jy_uas2
    us_jy = float(np.sum(I_us_jy_uas2)) * pix_uas2
    Q_us_jy = Q_us * cgs_to_jy_uas2 * pix_uas2
    U_us_jy = U_us * cgs_to_jy_uas2 * pix_uas2
    V_us_jy = V_us * cgs_to_jy_uas2 * pix_uas2
    I_us_jy = I_us_jy_uas2 * pix_uas2
    unpol_jy = float(np.sum(read_pfm_1ch(unpol_pfm))) * pix_uas2

    with h5py.File(ip_h5, "r") as f:
        pol_ip = np.array(f["pol"], dtype=np.float64)
        sc = float(f["header"]["scale"][()]) if "scale" in f["header"] else 1.0
    # Transform ipole HDF5 grid into our top-down image frame (.T[::-1], see compare_images.py).
    I_ip = pol_ip[..., 0].T[::-1] * sc
    Q_ip = pol_ip[..., 1].T[::-1] * sc
    U_ip = pol_ip[..., 2].T[::-1] * sc
    V_ip = pol_ip[..., 3].T[::-1] * sc
    ip_jy = float(np.sum(I_ip))

    m_us = metrics_from_stokes(I_us_jy, Q_us_jy, U_us_jy, V_us_jy)
    m_ip = metrics_from_stokes(I_ip, Q_ip, U_ip, V_ip)

    cQ = norm_corr(Q_us_jy, Q_ip)
    cU = norm_corr(U_us_jy, U_ip)
    cV = norm_corr(V_us_jy, V_ip)
    darg = wrap_deg(m_us["beta2_arg_deg"] - m_ip["beta2_arg_deg"])

    flux_rel = abs(us_jy - ip_jy) / max(1e-30, ip_jy)
    unpol_rel = abs(us_jy - unpol_jy) / max(1e-30, unpol_jy)
    mnet_diff = abs(m_us["m_net"] - m_ip["m_net"])
    mavg_rel = abs(m_us["m_avg"] - m_ip["m_avg"]) / max(1e-30, m_ip["m_avg"])
    vnet_diff = abs(m_us["v_net"] - m_ip["v_net"])
    b2_abs_diff = abs(m_us["beta2_abs"] - m_ip["beta2_abs"])

    print(
        f"[{label}] flux: ipole={ip_jy:.4f} Jy, ours={us_jy:.4f} Jy (unpol={unpol_jy:.4f} Jy, diff={flux_rel*100:.2f}%)"
    )
    print(
        f"  |m|_net: ipole={m_ip['m_net']:.4f} ours={m_us['m_net']:.4f} | "
        f"<|m|>: ipole={m_ip['m_avg']:.4f} ours={m_us['m_avg']:.4f} | "
        f"v_net: ipole={m_ip['v_net']:+.4f} ours={m_us['v_net']:+.4f} | "
        f"beta2_abs: ipole={m_ip['beta2_abs']:.4f} ours={m_us['beta2_abs']:.4f} | "
        f"arg(beta2): ipole={m_ip['beta2_arg_deg']:+.1f}deg ours={m_us['beta2_arg_deg']:+.1f}deg (darg={darg:+.1f}deg)"
    )
    print(f"  pixelwise corr (T[::-1]): corr(Q)={cQ:+.4f} corr(U)={cU:+.4f} corr(V)={cV:+.4f}")

    ok = True
    if unpol_rel > 0.05:
        print(f"FAIL ({label}): polarized Stokes I deviates from unpolarized GRMHD by {unpol_rel*100:.2f}% > 5%")
        ok = False
    if flux_rel > 0.15:
        print(f"FAIL ({label}): total Stokes I flux differs from ipole by {flux_rel*100:.2f}% > 15%")
        ok = False
    if mavg_rel > 0.25 and abs(m_us["m_avg"] - m_ip["m_avg"]) > 0.04:
        print(f"FAIL ({label}): <|m|> differs significantly (ours={m_us['m_avg']:.4f} vs ipole={m_ip['m_avg']:.4f})")
        ok = False
    if mnet_diff > 0.08:
        print(f"FAIL ({label}): |m|_net differs by {mnet_diff:.4f} > 0.08")
        ok = False
    # v_net is of order 1e-3 and V depends on the Faraday coefficients: these two limits failed with the swapped fits (found 2026-11-27),
    # which gave corr(V) = 0.93 and 0.79 and a v_net difference of 3e-4 in the second case (measured now: >= 0.96 and < 5e-5)
    if vnet_diff > 1.5e-4:
        print(f"FAIL ({label}): v_net differs by {vnet_diff:.5f} > 1.5e-4")
        ok = False
    if b2_abs_diff >= 0.05:
        print(f"FAIL ({label}): |beta2| differs by {b2_abs_diff:.4f} >= 0.05")
        ok = False
    if abs(darg) >= 10.0:
        print(f"FAIL ({label}): arg(beta2) differs by {darg:+.2f} deg >= 10 deg")
        ok = False
    if cQ <= 0.90 or cU <= 0.90 or cV <= 0.95:
        print(f"FAIL ({label}): pixelwise correlation too low (Q={cQ:.4f}, U={cU:.4f}, V={cV:.4f})")
        ok = False
    return ok


def run_float_parity(tmp, bgm_path, nx=128):
    case_dir = os.path.join(tmp, "fp32_parity")
    os.makedirs(case_dir, exist_ok=True)
    res = {}
    for prec, tol in (("double", "1e-8"), ("float", "2e-5")):
        pref = os.path.join(case_dir, prec)
        cmd = [
            APP, "--nohud", "--nosky", "--runs", "1",
            "--disk-model", "grmhd", "--grmhd", bgm_path,
            "--munit", "1e25", "--mbh", "6.5e9",
            "--theta-e-min", "0.3", "--nu-ghz", "230",
            "--grmhd-sigma-cut", "1", "--grmhd-rcap", "60",
            "--electrons", "rhigh", "--rhigh", "20",
            "--theta", "17", "--phi", "0", "--dist", "1000",
            "--fov", "2.3994257002047", "--w", str(nx), "--h", str(nx),
            "--prec", prec, "--tol", tol,
            "--polarized", "--stokes-out", pref, "--shot", pref + ".png",
        ]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            sys.exit(f"FP32 parity run failed ({prec}): {p.stdout}{p.stderr}")
        st = tuple(read_pfm_1ch(pref + s) for s in ("_I.pfm", "_Q.pfm", "_U.pfm", "_V.pfm"))
        check_physicality(f"fp32_parity/{prec}", *st)
        res[prec] = st

    Id, Qd, Ud, Vd = res["double"]
    If, Qf, Uf, Vf = res["float"]
    md = metrics_from_stokes(Id, Qd, Ud, Vd)
    mf = metrics_from_stokes(If, Qf, Uf, Vf)
    cI, cQ, cU, cV = norm_corr(If, Id), norm_corr(Qf, Qd), norm_corr(Uf, Ud), norm_corr(Vf, Vd)
    flux_rel = abs(mf["tot_I"] - md["tot_I"]) / max(1e-30, md["tot_I"])
    darg = wrap_deg(mf["beta2_arg_deg"] - md["beta2_arg_deg"])

    print(
        f"[FP32 vs FP64 parity] flux_rel={flux_rel*100:.3f}% | "
        f"|m|_net={mf['m_net']:.4f} vs {md['m_net']:.4f} | "
        f"<|m|>={mf['m_avg']:.4f} vs {md['m_avg']:.4f} | "
        f"beta2_abs={mf['beta2_abs']:.4f} vs {md['beta2_abs']:.4f} | darg={darg:+.2f}deg | "
        f"corr(I,Q,U,V)=({cI:.5f},{cQ:.5f},{cU:.5f},{cV:.5f})"
    )

    ok = True
    if flux_rel >= 0.01:
        print(f"FAIL (fp32 parity): flux_rel={flux_rel:.4f} >= 0.01")
        ok = False
    if abs(mf["m_net"] - md["m_net"]) >= 0.01 or abs(mf["m_avg"] - md["m_avg"]) >= 0.01:
        print("FAIL (fp32 parity): |m| mismatch >= 0.01")
        ok = False
    if abs(mf["beta2_abs"] - md["beta2_abs"]) >= 0.01 or abs(darg) >= 2.0:
        print("FAIL (fp32 parity): beta2 mismatch")
        ok = False
    if min(cI, cQ, cU, cV) <= 0.99:
        print(f"FAIL (fp32 parity): min correlation {min(cI, cQ, cU, cV):.5f} <= 0.99")
        ok = False
    return ok


def main():
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        h5_0 = os.path.join(DATA, "illinois-grmhd-v3", "MAD_a0", "torus.out0.05500.h5")
        bgm_0 = os.path.join(DATA, "bgm", "MAD_a0_5500.bgm")
        if not (os.path.exists(h5_0) and os.path.exists(bgm_0)):
            sys.exit("SKIP: MAD_a0_5500 dataset not present")
        ok &= run_case(tmp, "MAD_a0_rhigh20", h5_0, bgm_0, munit="1e25", electrons="rhigh", rhigh=20, nx=128)

        h5_94 = os.path.join(DATA, "illinois-grmhd-v3", "MAD_a+0.94", "torus.out0.05500.h5")
        bgm_94 = os.path.join(DATA, "bgm", "MAD_a094_5500.bgm")
        if os.path.exists(h5_94) and os.path.exists(bgm_94):
            ok &= run_case(tmp, "MAD_a094_rhigh20", h5_94, bgm_94, munit="1e25", electrons="rhigh", rhigh=20, nx=128)

        ok &= run_float_parity(tmp, bgm_94 if os.path.exists(bgm_94) else bgm_0, nx=128)

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
