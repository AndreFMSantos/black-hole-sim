#!/usr/bin/env python3
"""AthenaK Own GRMHD Diagnostics (literature checks #6-#8 vs Porth+2019 & Stone+2024).

Computes and saves to data/grmhd_diagnostics/:
  A. Horizon history diagnostics (Mdot, Phi_BH/sqrt(Mdot) HL & Gauss, Ldot/Mdot, edot)
     for own MAD (T10k_d), own SANE (run_sane), and Tilted 15 deg SANE (run_tilt15).
  B. MRI quality factors Q_theta(r), Q_phi(r) & inflow-equilibrium r_strict from
     run_sane/bin/*.bin SMR leaf cells across t in [5000, 10000] M.
  C. Variability diagnostics:
     - Mdot(t) rms-flux slope k & PSD slope beta (run_sane/torus.user.hst)
     - Porth+2019 emission proxy L(t) PSD beta (run_sane/bin/ dumps, dt = 40 M)
     - Genuine 230 GHz GRRT light curve F_230(t) rms-flux k & PSD beta across
       run_d/bgm_hi/mad_00201..00500.bgm (dt = 2 M, i = 60 deg) via GPU --batch.

Usage:
  uv run --quiet --with numpy --with h5py --with matplotlib python -I code/tools/grmhd_diagnostics.py
"""
import json
import math
import pathlib
import struct
import subprocess
import sys
import tempfile

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
BIN = ROOT / "code" / "build" / "apps" / "v4_0-metric-api" / "v4_0-metric-api"
OUT_DIR = DATA / "grmhd_diagnostics"

sys.path.insert(0, str(ROOT / "code" / "tools"))
sys.path.insert(0, str(DATA / "athenak" / "vis" / "python"))
import bin_convert  # noqa: E402
import convert_athenak  # noqa: E402
from convert_grmhd import gcov_ks  # noqa: E402


def parse_hst(path: pathlib.Path):
    cols = []
    rows = []
    with open(path, "r") as f:
        for ln in f:
            s = ln.strip()
            if not s:
                continue
            if s.startswith("#"):
                if "[1]=" in s:
                    for tok in s[1:].split():
                        if "=" in tok:
                            cols.append(tok.split("=", 1)[1])
                continue
            vals = [float(x) for x in s.split()]
            rows.append(vals)
    arr = np.asarray(rows, dtype=np.float64)
    return {c: arr[:, i] for i, c in enumerate(cols)}


def horizon_summary(name: str, hst: dict, t_min: float = 5000.0):
    t = hst["time"]
    m = t >= t_min
    mdot = hst["mdot_1.3"][m]
    edot = hst["edot_1.3"][m]
    ldot = hst["ldot_1.3"][m]
    phi = hst["phi_1.3"][m]

    mdot_abs = np.maximum(np.abs(mdot), 1e-30)
    phi_hl = np.abs(phi) / np.sqrt(mdot_abs)
    phi_gauss = phi_hl * math.sqrt(4.0 * math.pi)
    l_over_m = ldot / np.where(np.abs(mdot) > 1e-30, mdot, np.nan)
    eta = 1.0 - np.abs(edot) / mdot_abs
    return {
        "name": name,
        "t_range": [float(t[m][0]), float(t[m][-1])],
        "n_samples": int(m.sum()),
        "mdot_mean": float(np.mean(mdot)),
        "mdot_std": float(np.std(mdot)),
        "phi_hl_mean": float(np.mean(phi_hl)),
        "phi_hl_median": float(np.median(phi_hl)),
        "phi_hl_std": float(np.std(phi_hl)),
        "phi_gauss_mean": float(np.mean(phi_gauss)),
        "ldot_over_mdot_mean": float(np.nanmean(l_over_m)),
        "edot_over_mdot_abs_mean": float(np.mean(np.abs(edot) / mdot_abs)),
        "eta_rad_or_wind_mean": float(np.mean(eta)),
    }


def cks_r(x, y, z, a):
    r2_sum = x * x + y * y + z * z - a * a
    return np.sqrt(0.5 * (r2_sum + np.sqrt(r2_sum * r2_sum + 4.0 * a * a * z * z)))


def analyze_bin_dump(bin_path: pathlib.Path, a: float, gamma: float, sample_shells: bool = False):
    d = bin_convert.read_binary(str(bin_path))
    geo = np.asarray(d["mb_geometry"], dtype=np.float64)
    lg = np.asarray(d["mb_logical"], dtype=np.int64)
    nx = int(d["nx1_mb"])
    d["mb_data"] = {k: np.asarray(v, dtype=np.float64) for k, v in d["mb_data"].items()}

    # Identify leaf cells (blocks without a finer child covering each cell)
    levels = {}
    for m in range(len(geo)):
        levels.setdefault(int(lg[m, 3]), []).append(m)
    x0 = np.array([float(d["x1min"]), float(d["x2min"]), float(d["x3min"])])
    lk = convert_athenak.build_lookup(d)

    # Precompute leaf block mask: a block m at level L is covered at L+1 if any L+1 block has floor/2 == m's (lx,ly,lz)
    has_child = np.zeros(len(geo), dtype=bool)
    max_L = max(levels.keys())
    for L in range(max_L):
        if L not in levels or (L + 1) not in levels:
            continue
        c_keys = set(zip(lg[levels[L + 1], 0] // 2, lg[levels[L + 1], 1] // 2, lg[levels[L + 1], 2] // 2))
        for m in levels[L]:
            if (int(lg[m, 0]), int(lg[m, 1]), int(lg[m, 2])) in c_keys:
                has_child[m] = True

    leaf_blocks = np.where(~has_child)[0]
    offs = (np.arange(nx) + 0.5) / nx
    oz, oy, ox = np.meshgrid(offs, offs, offs, indexing="ij")
    oxf, oyf, ozf = ox.ravel(), oy.ravel(), oz.ravel()

    q_bins = [(2.0, 4.0), (4.0, 8.0), (8.0, 12.0), (12.0, 20.0), (20.0, 30.0), (30.0, 45.0)]
    qth_num = np.zeros(len(q_bins))
    qph_num = np.zeros(len(q_bins))
    q_den = np.zeros(len(q_bins))
    beta_num = np.zeros(len(q_bins))
    L_proxy = 0.0

    dens_a = d["mb_data"]["dens"]
    eint_a = d["mb_data"]["eint"]
    vx_a = d["mb_data"]["velx"]
    vy_a = d["mb_data"]["vely"]
    vz_a = d["mb_data"]["velz"]
    bx_a = d["mb_data"]["bcc1"]
    by_a = d["mb_data"]["bcc2"]
    bz_a = d["mb_data"]["bcc3"]

    for m in leaf_blocks:
        xmin, xmax, ymin, ymax, zmin, zmax = geo[m]
        dx = (xmax - xmin) / nx
        X = xmin + ox * (xmax - xmin)
        Y = ymin + oy * (ymax - ymin)
        Z = zmin + oz * (zmax - zmin)
        r = cks_r(X, Y, Z, a)
        rmask = (r >= 2.0) & (r <= 50.0)
        if not np.any(rmask):
            continue

        rho = dens_a[m][rmask]
        eint = eint_a[m][rmask]
        X1, Y1, Z1, r1 = X[rmask], Y[rmask], Z[rmask], r[rmask]
        ut = np.stack([vx_a[m][rmask], vy_a[m][rmask], vz_a[m][rmask]], 1)
        B = np.stack([bx_a[m][rmask], by_a[m][rmask], bz_a[m][rmask]], 1)

        H = (r1 ** 3) / (r1 ** 4 + a * a * Z1 * Z1)
        lc = np.stack([
            (r1 * X1 + a * Y1) / (r1 * r1 + a * a),
            (r1 * Y1 - a * X1) / (r1 * r1 + a * a),
            Z1 / r1,
        ], 1)
        g3 = np.eye(3)[None] + 2.0 * H[:, None, None] * lc[:, :, None] * lc[:, None, :]
        alpha = 1.0 / np.sqrt(1.0 + 2.0 * H)
        q2 = np.einsum("ni,nij,nj->n", ut, g3, ut)
        gamL = np.sqrt(1.0 + np.maximum(q2, 0.0))
        u0 = gamL / alpha
        u3 = ut - (gamL * alpha * 2.0 * H)[:, None] * lc
        lu = u0 + np.einsum("ni,ni->n", lc, u3)
        ucov3 = u3 + (2.0 * H * lu)[:, None] * lc
        b0 = np.einsum("ni,ni->n", B, ucov3)
        b3 = (B + b0[:, None] * u3) / u0[:, None]

        # Covariant b_mu in CKS to compute b^2 (in CKS g_00 = -1 + 2H, g_0i = 2H l_i, g_ij = d_ij + 2H l_i l_j)
        lb = b0 + np.einsum("ni,ni->n", lc, b3)
        b0_cov = -b0 + 2.0 * H * lb
        b3_cov = b3 + (2.0 * H * lb)[:, None] * lc
        bsq = np.maximum(b0 * b0_cov + np.einsum("ni,ni->n", b3, b3_cov), 1e-30)

        Pg = np.maximum((gamma - 1.0) * eint, 1e-30)
        sigma = bsq / np.maximum(rho, 1e-30)

        # Porth+2019 eq. (proxy luminosity) L ~ int rho^3 p^-2 exp(-0.2 (rho^2/(B^2 p))^(1/3)) dV (dV = dx^3 since sqrt(-g_CKS) = 1)
        mask_lum = (sigma < 1.0) & (rho > 1e-5) & (r1 <= 40.0)
        if np.any(mask_lum):
            arg = 0.2 * np.cbrt((rho[mask_lum] ** 2) / (np.maximum(bsq[mask_lum], 1e-30) * Pg[mask_lum]))
            L_proxy += float(np.sum((rho[mask_lum] ** 3) / (Pg[mask_lum] ** 2) * np.exp(-np.minimum(arg, 60.0))) * (dx ** 3))

        # MRI quality factors inside disk body |cos theta| <= 0.5
        mu = Z1 / r1
        dmask = (np.abs(mu) <= 0.5) & (r1 >= 2.0) & (r1 < 45.0) & (rho > 1e-4) & (sigma < 1.0)
        if not np.any(dmask):
            continue

        r_d = r1[dmask]
        th_d = np.arccos(np.clip(mu[dmask], -1.0, 1.0))
        ph_d = np.arctan2(Y1[dmask], X1[dmask]) - np.arctan2(a, r_d)
        st, ct, sp, cp = np.sin(th_d), np.cos(th_d), np.sin(ph_d), np.cos(ph_d)

        # Jacobian from Cartesian (x, y, z) -> spherical KS (r, theta, phi)
        Jf = np.zeros((len(r_d), 3, 3))
        Jf[:, 0, 0] = st * cp; Jf[:, 0, 1] = ct * (r_d * cp - a * sp); Jf[:, 0, 2] = st * (-r_d * sp - a * cp)
        Jf[:, 1, 0] = st * sp; Jf[:, 1, 1] = ct * (r_d * sp + a * cp); Jf[:, 1, 2] = st * (r_d * cp - a * sp)
        Jf[:, 2, 0] = ct;      Jf[:, 2, 1] = -r_d * st
        Ji = np.linalg.inv(Jf)

        us = np.einsum("nij,nj->ni", Ji, u3[dmask])
        bs = np.einsum("nij,nj->ni", Ji, b3[dmask])
        om = np.maximum(np.abs(us[:, 2] / u0[dmask]), 1.0 / (r_d ** 1.5 + a) * 0.25)

        Sig = r_d * r_d + a * a * ct * ct
        s2 = st * st
        g_thth = Sig
        g_phph = s2 * (r_d * r_d + a * a + 2.0 * a * a * r_d * s2 / Sig)
        wtot = rho[dmask] + (gamma / (gamma - 1.0)) * Pg[dmask] + bsq[dmask]
        vA_th = np.abs(bs[:, 1]) * np.sqrt(g_thth) / np.sqrt(wtot)
        vA_ph = np.abs(bs[:, 2]) * np.sqrt(g_phph) / np.sqrt(wtot)
        qth = (2.0 * math.pi * vA_th) / (om * dx)
        qph = (2.0 * math.pi * vA_ph) / (om * dx)
        rho_w = rho[dmask]
        beta_inv = 0.5 * bsq[dmask] / Pg[dmask]

        for bi, (rlo, rhi) in enumerate(q_bins):
            bm = (r_d >= rlo) & (r_d < rhi)
            if np.any(bm):
                wsum = float(np.sum(rho_w[bm]))
                q_den[bi] += wsum
                qth_num[bi] += float(np.sum(rho_w[bm] * qth[bm]))
                qph_num[bi] += float(np.sum(rho_w[bm] * qph[bm]))
                beta_num[bi] += float(np.sum(rho_w[bm] * beta_inv[bm]))

    mdot_profile = None
    if sample_shells:
        r_shells = np.geomspace(1.4, 40.0, 28)
        n_th, n_ph = 48, 64
        dth = math.pi / n_th
        dph = 2.0 * math.pi / n_ph
        th = (np.arange(n_th) + 0.5) * dth
        ph = (np.arange(n_ph) + 0.5) * dph
        TH, PH = np.meshgrid(th, ph, indexing="ij")
        st, ct, sp, cp = np.sin(TH).ravel(), np.cos(TH).ravel(), np.sin(PH).ravel(), np.cos(PH).ravel()
        fields = ["dens", "velx", "vely", "velz"]
        mdot_r = []
        for rv in r_shells:
            X = st * (rv * cp - a * sp)
            Y = st * (rv * sp + a * cp)
            Z = rv * ct
            pts = np.stack([X, Y, Z], 1)
            P, _ = convert_athenak.sample(d, lk, pts, fields)
            rho = P[:, 0]
            ut = P[:, 1:4]
            H = (rv ** 3) / (rv ** 4 + a * a * Z * Z)
            lc = np.stack([(rv * X + a * Y) / (rv * rv + a * a), (rv * Y - a * X) / (rv * rv + a * a), Z / rv], 1)
            g3 = np.eye(3)[None] + 2.0 * H[:, None, None] * lc[:, :, None] * lc[:, None, :]
            alpha = 1.0 / np.sqrt(1.0 + 2.0 * H)
            q2 = np.einsum("ni,nij,nj->n", ut, g3, ut)
            gamL = np.sqrt(1.0 + np.maximum(q2, 0.0))
            u3 = ut - (gamL * alpha * 2.0 * H)[:, None] * lc
            Jf = np.zeros((len(st), 3, 3))
            Jf[:, 0, 0] = st * cp; Jf[:, 0, 1] = ct * (rv * cp - a * sp); Jf[:, 0, 2] = st * (-rv * sp - a * cp)
            Jf[:, 1, 0] = st * sp; Jf[:, 1, 1] = ct * (rv * sp + a * cp); Jf[:, 1, 2] = st * (rv * cp - a * sp)
            Jf[:, 2, 0] = ct;      Jf[:, 2, 1] = -rv * st
            Ji = np.linalg.inv(Jf)
            ur = np.einsum("nj,nj->n", Ji[:, 0, :], u3)  # u^r
            sqrt_g = (rv * rv + a * a * ct * ct) * st
            mdot_r.append(float(-np.sum(rho * ur * sqrt_g) * dth * dph))
        mdot_profile = (r_shells, np.asarray(mdot_r))

    return {
        "time": float(d["time"]),
        "L_proxy": L_proxy,
        "q_bins": q_bins,
        "qth_num": qth_num,
        "qph_num": qph_num,
        "q_den": q_den,
        "beta_num": beta_num,
        "mdot_profile": mdot_profile,
    }


def variability_metrics(t: np.ndarray, y: np.ndarray, chunk_pts: int = 25, f_cut: float = 0.01):
    dt = float(np.median(np.diff(t)))
    y = np.asarray(y, dtype=np.float64)
    mean_y = float(np.mean(y))
    rms_over_mean = float(np.std(y) / max(1e-30, abs(mean_y)))

    # Segmented rms-flux slope k
    n_chunks = len(y) // chunk_pts
    rms_flux_k, rms_flux_r = float("nan"), float("nan")
    if n_chunks >= 5:
        seg = y[: n_chunks * chunk_pts].reshape(n_chunks, chunk_pts)
        means = np.mean(seg, axis=1)
        stds = np.std(seg, axis=1)
        if np.std(means) > 1e-30:
            slope, _ = np.polyfit(means, stds, 1)
            rms_flux_k = float(slope)
            rms_flux_r = float(np.corrcoef(means, stds)[0, 1])

    # Periodogram PSD & log-log power-law slope beta: P(f) ~ f^-beta
    yf = y - mean_y
    n = len(yf)
    fft = np.fft.rfft(yf * np.hanning(n))
    freqs = np.fft.rfftfreq(n, d=dt)
    psd = (np.abs(fft) ** 2) / n

    def fit_beta(mask):
        if mask.sum() < 4:
            return float("nan")
        lx = np.log10(freqs[mask])
        ly = np.log10(np.maximum(psd[mask], 1e-300))
        sl, _ = np.polyfit(lx, ly, 1)
        return float(-sl)

    beta_all = fit_beta(freqs > 0)
    beta_low = fit_beta((freqs > 0) & (freqs <= f_cut))
    return {
        "n_pts": int(len(y)),
        "dt_M": dt,
        "mean": mean_y,
        "rms_over_mean": rms_over_mean,
        "rms_flux_slope": rms_flux_k,
        "rms_flux_corr": rms_flux_r,
        "psd_beta_all": beta_all,
        "psd_beta_low": beta_low,
    }, freqs, psd


def read_pfm_sum(path: pathlib.Path) -> float:
    with open(path, "rb") as f:
        hdr = f.readline().strip()
        w, h = map(int, f.readline().split())
        sc = float(f.readline())
        data = np.frombuffer(f.read(), dtype="<f4" if sc < 0 else ">f4")
    nc = 3 if hdr == b"PF" else 1
    return float(np.sum(data.reshape(h, w, nc)[..., 0]))


def compute_230ghz_lightcurve():
    bgm_dir = DATA / "athenak" / "run_d" / "bgm_hi"
    files = sorted(bgm_dir.glob("mad_*.bgm"))
    if len(files) < 20 or not BIN.exists():
        return None, None, None
    fov_deg = 2.3994257002047  # 160 uas at 1000 M for M87*
    uas_rad = math.pi / (180.0 * 3600.0 * 1e6)
    cgs_to_jy_pixel = ((uas_rad * uas_rad) / 1e-23) * ((160.0 / 96.0) ** 2)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = pathlib.Path(tmp)
        batch = tmp_p / "lc.batch"
        prefixes = []
        with open(batch, "w") as bf:
            for i, p in enumerate(files):
                pref = tmp_p / f"f_{i:04d}"
                png_p = tmp_p / "d.png"
                prefixes.append(pref)
                bf.write(
                    f'--nohud --nosky --runs 1 --disk-model grmhd --grmhd "{p}" '
                    f'--munit 8.589e24 --mbh 6.5e9 --theta-e-min 0.3 --nu-ghz 230 '
                    f'--grmhd-sigma-cut 1 --grmhd-rcap 60 --electrons prop --th-e-ratio 734.461069372 '
                    f'--theta 60 --phi 0 --dist 1000 --fov {fov_deg} --w 96 --h 96 --prec float --tol 2e-5 '
                    f'--polarized --stokes-out "{pref}" --shot "{png_p}"\n'
                )
        subprocess.run([str(BIN), "--batch", str(batch)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        flux = np.array([read_pfm_sum(pathlib.Path(f"{pref}_I.pfm")) * cgs_to_jy_pixel for pref in prefixes], dtype=np.float64)
    t = 10000.0 + 2.0 * np.arange(len(flux))
    var, freqs, psd = variability_metrics(t, flux, chunk_pts=20, f_cut=0.1)
    return t, flux, (var, freqs, psd)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {}

    # Diagnostic A: Horizon History Fluxes
    hsts = {
        "MAD_own": parse_hst(DATA / "athenak" / "run_d" / "T10k_d" / "torus.user.hst"),
        "SANE_own": parse_hst(DATA / "athenak" / "run_sane" / "torus.user.hst"),
        "SANE_tilt15": parse_hst(DATA / "athenak" / "run_tilt15" / "torus.user.hst"),
    }
    report["horizon_fluxes_t5k_10k"] = {k: horizon_summary(k, v) for k, v in hsts.items()}

    # Diagnostic B & C(proxy): run_sane SMR .bin dumps
    sane_bins = sorted((DATA / "athenak" / "run_sane" / "bin").glob("torus.mhd_w_bcc.*.bin"))
    # Select dumps t >= 4000 (index >= 200) at stride 5 (dt = 100 M) for variability & stride 25 (t >= 5000 M) for MRI + r_strict
    sel_bins = sane_bins[200::5]  # 00200, 00205, ..., 00500 (61 dumps, t=4000..10000 M, dt=100 M)
    q_bins = [(2.0, 4.0), (4.0, 8.0), (8.0, 12.0), (12.0, 20.0), (20.0, 30.0), (30.0, 45.0)]
    qth_num = np.zeros(len(q_bins))
    qph_num = np.zeros(len(q_bins))
    q_den = np.zeros(len(q_bins))
    beta_num = np.zeros(len(q_bins))
    mdot_acc = []
    r_shells = None
    t_L, L_vals = [], []

    for bp in sel_bins:
        idx = int(bp.stem.split(".")[-1])
        is_mri = (idx >= 250) and ((idx - 250) % 25 == 0)
        res = analyze_bin_dump(bp, a=0.9375, gamma=4.0 / 3.0, sample_shells=is_mri)
        t_L.append(res["time"])
        L_vals.append(res["L_proxy"])
        if idx >= 250:
            qth_num += res["qth_num"]
            qph_num += res["qph_num"]
            q_den += res["q_den"]
            beta_num += res["beta_num"]
        if res["mdot_profile"] is not None:
            r_shells, mr = res["mdot_profile"]
            mdot_acc.append(mr)

    mri_rows = []
    for bi, (rlo, rhi) in enumerate(q_bins):
        den = max(q_den[bi], 1e-30)
        mri_rows.append({
            "r_range": [rlo, rhi],
            "Q_theta": float(qth_num[bi] / den),
            "Q_phi": float(qph_num[bi] / den),
            "beta_inv": float(beta_num[bi] / den),
        })
    report["sane_mri_quality_t5k_10k"] = mri_rows

    mdot_mean_r = np.mean(np.stack(mdot_acc, 0), 0)
    ref_m = float(np.mean(mdot_mean_r[:3]))  # innermost r ~ 1.4..1.9 M
    rel_diff = np.abs(mdot_mean_r - ref_m) / max(1e-30, abs(ref_m))
    # Outermost radius from r = 1.4 staying within 25% of inner accretion rate
    r_strict = float(r_shells[0])
    for rv, rd in zip(r_shells, rel_diff):
        if rd <= 0.25:
            r_strict = float(rv)
        elif rv > 3.0:
            break
    report["sane_inflow_equilibrium"] = {
        "r_shells": [float(x) for x in r_shells],
        "mdot_r_mean": [float(x) for x in mdot_mean_r],
        "mdot_inner_ref": ref_m,
        "r_strict_25pct_M": r_strict,
    }

    # Diagnostic C: Variability
    s_t = hsts["SANE_own"]["time"]
    s_m = s_t >= 2000.0
    var_mdot, fm, pm = variability_metrics(s_t[s_m], hsts["SANE_own"]["mdot_1.3"][s_m], chunk_pts=25, f_cut=0.01)
    var_L, fL, pL = variability_metrics(np.asarray(t_L), np.asarray(L_vals), chunk_pts=10, f_cut=0.01)
    t_grrt, f_grrt, grrt_res = compute_230ghz_lightcurve()
    report["variability"] = {
        "sane_mdot_hst_t2k_10k": var_mdot,
        "sane_L_proxy_t4k_10k": var_L,
        "mad_hi_grrt_230ghz_dt2M": grrt_res[0] if grrt_res else None,
    }

    with open(OUT_DIR / "diagnostics.json", "w") as f:
        json.dump(report, f, indent=2)

    # Diagnostic figure
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=140)
    # Panel 1: Phi_BH/sqrt(Mdot) vs time
    ax = axes[0, 0]
    for k, lbl, col in [("MAD_own", "MAD (Gamma=13/9)", "#d95f02"), ("SANE_own", "SANE (Gamma=4/3)", "#1b9e77"), ("SANE_tilt15", "SANE tilt 15°", "#7570b3")]:
        h = hsts[k]
        m = h["time"] >= 500.0
        ph = np.abs(h["phi_1.3"][m]) / np.sqrt(np.maximum(np.abs(h["mdot_1.3"][m]), 1e-30))
        ax.plot(h["time"][m], ph, label=lbl, color=col, lw=1.2)
    ax.axhline(15.0, ls="--", color="gray", lw=1, label="Porth+19 MAD ~15 HL")
    ax.set_xlabel("Time [M]"); ax.set_ylabel("Phi_BH / sqrt(Mdot) [HL]")
    ax.set_title("Horizon Magnetization Parameter phi_BH(t)")
    ax.legend(fontsize=8)

    # Panel 2: MRI Q_theta, Q_phi vs radius
    ax = axes[0, 1]
    rc = [0.5 * (row["r_range"][0] + row["r_range"][1]) for row in mri_rows]
    ax.plot(rc, [row["Q_theta"] for row in mri_rows], "o-", label="Q_theta (poloidal)")
    ax.plot(rc, [row["Q_phi"] for row in mri_rows], "s-", label="Q_phi (toroidal)")
    ax.axhline(10.0, ls="--", color="C0", alpha=0.6, label="Hawley+13 Q_th>=10")
    ax.axhline(20.0, ls="--", color="C1", alpha=0.6, label="Hawley+13 Q_ph>=20")
    ax.set_xlabel("Radius [M]"); ax.set_ylabel("MRI Quality Factor")
    ax.set_title(f"Own SANE (CKS SMR) MRI Quality Factors (t>=5000 M)")
    ax.legend(fontsize=8)

    # Panel 3: Inflow equilibrium <Mdot(r)>
    ax = axes[1, 0]
    ax.plot(r_shells, mdot_mean_r, "o-", color="#2b8cbe")
    ax.axhline(ref_m, ls="--", color="gray", lw=1)
    ax.axhspan(0.75 * ref_m, 1.25 * ref_m, color="gray", alpha=0.15, label="+-25% band")
    ax.axvline(r_strict, ls=":", color="red", label=f"r_strict ~ {r_strict:.1f} M")
    ax.set_xscale("log"); ax.set_xlabel("Radius [M]"); ax.set_ylabel("<Mdot(r)> [code]")
    ax.set_title("SANE Inflow Equilibrium Profile (t=5000..10000 M)")
    ax.legend(fontsize=8)

    # Panel 4: Variability PSDs
    ax = axes[1, 1]
    for name, fq, ps, b in [
        (f"SANE Mdot (beta={var_mdot['psd_beta_low']:.2f})", fm, pm, var_mdot["psd_beta_low"]),
        (f"SANE L_proxy (beta={var_L['psd_beta_all']:.2f})", fL, pL, var_L["psd_beta_all"]),
    ] + ([(f"MAD 230GHz (beta={grrt_res[0]['psd_beta_all']:.2f})", grrt_res[1], grrt_res[2], grrt_res[0]["psd_beta_all"])] if grrt_res else []):
        pos = fq > 0
        ax.loglog(fq[pos], ps[pos] / np.max(ps[pos]), label=name, lw=1.2)
    f_ref = np.geomspace(2e-4, 5e-2, 20)
    ax.loglog(f_ref, 0.2 * (f_ref / 1e-3) ** (-2.0), "--", color="black", alpha=0.5, label="f^-2 red noise ref")
    ax.set_xlabel("Frequency [1/M]"); ax.set_ylabel("Normalized PSD")
    ax.set_title("GRMHD Variability Power Spectra")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "grmhd_diagnostics.png")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
