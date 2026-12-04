#!/usr/bin/env python3
"""Automated literature oracles against published GR ray-tracing benchmarks.

  literature_oracles.py BINARY

Pure Python (standard library + tools/raycmp.py; runs under `python3 -I`).
Checks:
  1. Johnson+2020 Fig. 7: Kerr shadow diameters at a = 0.94, theta = 17 deg
     (d_par = 9.837 M/D, d_perp = 9.737 M/D, ~1.02% asymmetry).
  2. Luminet 1979 / Johnson+2020: Schwarzschild critical impact parameter
     b_c = sqrt(27) = 5.196152 M, and e^-pi subring width scaling w2 / w1
     across --dump-oracle, double, df64-mixed, and float.
  3. James+2015 Fig. 12: Moving observer aberration (--observer static vs orbit)
     at a = 0.999, r = 2.6 M, theta = 90 deg.
  4. Gralla-Lupsasca-Marrone 2020: Equatorial disk crossings & sky directions
     (--prec double --tol 1e-9 vs --dump-oracle) at a = 0.9, theta = 70 deg.
"""
import math
import os
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import raycmp  # noqa: E402

if len(sys.argv) < 2:
    sys.exit("usage: literature_oracles.py BINARY")
B = sys.argv[1]


def run_dump(tmp, name, args):
    path = os.path.join(tmp, name + ".bin")
    cmd = [B, "--nohud", "--nosky", "--shot", "x", "--dump-rays", path] + args
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        sys.exit(f"{name}: exit {p.returncode}\n{p.stdout}{p.stderr}")
    nx, ny, rays = raycmp.load(path)
    return nx, ny, rays, p.stdout + p.stderr


def grid_coords(nx, ny, w, h, fov_deg, dist):
    tan_half = math.tan(0.5 * math.radians(fov_deg))
    aspect = float(w) / float(h)
    dx = dist * (2.0 / nx) * tan_half * aspect
    dy = dist * (2.0 / ny) * tan_half
    xs = [dist * (2.0 * (i + 0.5) / nx - 1.0) * tan_half * aspect for i in range(nx)]
    ys = [dist * (1.0 - 2.0 * (j + 0.5) / ny) * tan_half for j in range(ny)]
    return xs, ys, dx, dy


def check_johnson2020(tmp):
    w, h, fov, dist = 640, 640, 1.0, 1000.0
    args = ["--w", str(w), "--h", str(h), "--a", "0.94", "--theta", "17",
            "--dist", str(dist), "--fov", str(fov), "--nodisk",
            "--prec", "double", "--tol", "1e-9", "--dump-grid", "160"]
    nx, ny, rays, _ = run_dump(tmp, "johnson2020", args)
    xs, ys, dx, dy = grid_coords(nx, ny, w, h, fov, dist)
    cap_x, cap_y = [], []
    for j in range(ny):
        row = j * nx
        for i in range(nx):
            if rays[row + i][0] == 1:
                cap_x.append(xs[i])
                cap_y.append(ys[j])
    if not cap_x:
        print("FAILED Johnson+2020: no captured rays")
        return 1
    d_perp = (max(cap_x) - min(cap_x)) + dx
    d_par = (max(cap_y) - min(cap_y)) + dy
    asym = (d_par - d_perp) / d_perp
    err_par = abs(d_par - 9.837) / 9.837
    err_perp = abs(d_perp - 9.737) / 9.737
    print(f"1. Johnson+2020 (a=0.94, i=17): d_par={d_par:.4f} (ref 9.837, err {100*err_par:.2f}%) | "
          f"d_perp={d_perp:.4f} (ref 9.737, err {100*err_perp:.2f}%) | asym={100*asym:.2f}% (ref 1.02%)")
    bad = 0
    if err_par >= 0.015:
        print(f"FAILED Johnson+2020: d_par error {100*err_par:.2f}% >= 1.5%")
        bad += 1
    if err_perp >= 0.015:
        print(f"FAILED Johnson+2020: d_perp error {100*err_perp:.2f}% >= 1.5%")
        bad += 1
    if not (0.003 < asym < 0.025):
        print(f"FAILED Johnson+2020: asymmetry {100*asym:.2f}% not positive ~1%")
        bad += 1
    return bad


def check_luminet_subrings(tmp):
    bad = 0
    # 2a. Schwarzschild critical impact parameter b_c = sqrt(27) = 5.196152 M
    w, h, fov, dist = 640, 640, 7.0, 100.0
    args_bc = ["--w", str(w), "--h", str(h), "--a", "0", "--theta", "90",
               "--dist", str(dist), "--fov", str(fov), "--nodisk",
               "--prec", "double", "--tol", "1e-9", "--dump-grid", "160"]
    nx, ny, rays, _ = run_dump(tmp, "luminet_bc", args_bc)
    _, _, dx, dy = grid_coords(nx, ny, w, h, fov, dist)
    cap_cnt = sum(1 for r in rays if r[0] == 1)
    r_meas = math.sqrt(cap_cnt * dx * dy / math.pi)
    b_meas = dist * r_meas / math.sqrt((dist * dist + r_meas * r_meas) * (1.0 - 2.0 / dist))
    bc_ref = math.sqrt(27.0)
    err_bc = abs(b_meas - bc_ref) / bc_ref
    print(f"2a. Luminet 1979 (a=0): b_c={b_meas:.6f} M (ref {bc_ref:.6f} M, err {100*err_bc:.3f}%)")
    if err_bc >= 0.005:
        print(f"FAILED Luminet b_c: error {100*err_bc:.3f}% >= 0.5%")
        bad += 1

    # 2b. e^-pi subring width scaling across precision modes on an equatorial strip
    sw, sh, sdist = 16384, 1, 100.0
    tan_half = 5.6 / (sdist * float(sw))
    sfov = 2.0 * math.degrees(math.atan(tan_half))
    strip_base = ["--w", str(sw), "--h", str(sh), "--a", "0", "--theta", "90",
                  "--dist", str(sdist), "--fov", f"{sfov:.12g}", "--nodisk", "--dump-grid", "32768"]
    modes = [
        ("oracle", ["--dump-oracle"]),
        ("double", ["--prec", "double", "--tol", "1e-9"]),
        ("df64-mixed", ["--prec", "df64-mixed", "--tol", "1e-8"]),
        ("float", ["--prec", "float", "--tol", "2e-5"]),
    ]
    res = {}
    for mname, margs in modes:
        nx, ny, m_rays, _ = run_dump(tmp, f"subring_{mname}", strip_base + margs)
        _, _, sdx, _ = grid_coords(nx, ny, sw, sh, sfov, sdist)
        n1 = sum(1 for r in m_rays if r[0] == 0 and 2.0 * math.pi <= abs(r[5]) < 3.0 * math.pi)
        n2 = sum(1 for r in m_rays if r[0] == 0 and 3.0 * math.pi <= abs(r[5]) < 4.0 * math.pi)
        w1 = 0.5 * (n1 / float(ny)) * sdx
        w2 = 0.5 * (n2 / float(ny)) * sdx
        ratio = (w2 / w1) if w1 > 0.0 else 0.0
        res[mname] = (m_rays, w1, w2, ratio)

    exp_mpi = math.exp(-math.pi)
    ref_rays, ref_w1, ref_w2, _ = res["oracle"]
    print(f"2b. Subring e^-pi scaling (ref e^-pi={exp_mpi:.6f}):")
    for mname, _ in modes:
        m_rays, w1, w2, ratio = res[mname]
        fdiff = sum(1 for a, b in zip(ref_rays, m_rays) if a[0] != b[0])
        print(f"    {mname:10s}: w1={w1:.5f} M  w2={w2:.5f} M  w2/w1={ratio:.5f}  fate_diff={fdiff}/{len(ref_rays)}")
        if mname in ("oracle", "double", "df64-mixed"):
            if not (0.035 < ratio < 0.052):
                print(f"FAILED subring {mname}: ratio {ratio:.5f} outside [0.035, 0.052]")
                bad += 1
        if mname in ("double", "df64-mixed"):
            if abs(w1 - ref_w1) / ref_w1 >= 0.02 or abs(w2 - ref_w2) / ref_w2 >= 0.10:
                print(f"FAILED subring {mname}: widths ({w1:.5f}, {w2:.5f}) differ from oracle ({ref_w1:.5f}, {ref_w2:.5f})")
                bad += 1
            if fdiff > 0.001 * len(ref_rays):
                print(f"FAILED subring {mname}: fate_diff {fdiff} > 0.1%")
                bad += 1
        if mname == "float":
            if abs(w1 - ref_w1) / ref_w1 >= 0.05 or fdiff > 0.01 * len(ref_rays):
                print(f"FAILED subring float: w1 {w1:.5f} vs {ref_w1:.5f} or fate_diff {fdiff} > 1%")
                bad += 1
    return bad


def check_james2015_aberration(tmp):
    w, h, fov, dist = 640, 640, 140.0, 2.6
    base = ["--w", str(w), "--h", str(h), "--a", "0.999", "--dist", str(dist),
            "--theta", "90", "--fov", str(fov), "--nodisk",
            "--prec", "double", "--tol", "1e-8", "--dump-grid", "120"]
    out = {}
    bad = 0
    for obs in ("static", "orbit"):
        nx, ny, rays, log = run_dump(tmp, f"james_{obs}", base + ["--observer", obs])
        tan_half = math.tan(0.5 * math.radians(fov))
        cap_x = []
        stuck = 0
        for j in range(ny):
            row = j * nx
            for i in range(nx):
                r = rays[row + i]
                if r[0] == 2:
                    stuck += 1
                elif r[0] == 1:
                    cap_x.append((2.0 * (i + 0.5) / nx - 1.0) * tan_half)
        frac = len(cap_x) / float(nx * ny)
        mean_x = sum(cap_x) / len(cap_x) if cap_x else 0.0
        warn = ("max_steps" in log) or ("WARNING" in log)
        out[obs] = (frac, mean_x, stuck, warn)

    sf, sx, ss, sw = out["static"]
    of, ox, os_, ow = out["orbit"]
    print(f"3. James+2015 Fig. 12 (a=0.999, r=2.6): static frac={sf:.4f} mean_x={sx:+.4f} stuck={ss} | "
          f"orbit frac={of:.4f} mean_x={ox:+.4f} stuck={os_}")
    if sw or ow or ss > 2 or os_ > 2:
        print(f"FAILED James+2015: max_steps warnings or stuck rays (static={ss}, orbit={os_})")
        bad += 1
    if sf <= 0.50:
        print(f"FAILED James+2015: static shadow fraction {sf:.4f} <= 0.50")
        bad += 1
    if of >= sf:
        print(f"FAILED James+2015: orbit fraction {of:.4f} not smaller than static {sf:.4f}")
        bad += 1
    if ox <= sx + 0.3:
        print(f"FAILED James+2015: orbit shadow shift {ox:+.4f} vs static {sx:+.4f} too small")
        bad += 1
    return bad


def check_glm2020(tmp):
    args = ["--w", "640", "--h", "360", "--a", "0.9", "--theta", "70",
            "--dist", "40", "--fov", "30", "--rout", "20", "--dump-grid", "128"]
    _, _, ref, _ = run_dump(tmp, "glm_oracle", args + ["--dump-oracle"])
    _, _, dbl, _ = run_dump(tmp, "glm_double", args + ["--prec", "double", "--tol", "1e-9"])
    fate_diff, dirs, dr, dphi = 0, [], [], []
    for r, c in zip(ref, dbl):
        if r[0] != c[0] or r[1] != c[1]:
            fate_diff += 1
            continue
        if r[0] == 0:
            dirs.append(raycmp.angle(raycmp.direction(r[4], r[5]), raycmp.direction(c[4], c[5])))
        if r[1]:
            dr.append(abs(c[6] - r[6]) / r[6])
            dphi.append(abs(c[7] - r[7]))
    max_dir = max(dirs) if dirs else 0.0
    max_dr = max(dr) if dr else 0.0
    max_dphi = max(dphi) if dphi else 0.0
    print(f"4. GLM+2020 (a=0.9, i=70, rout=20): disk_hits={len(dr)}/{len(ref)} | "
          f"fate_diff={fate_diff} | max_dr={max_dr:.2e} | max_dphi={max_dphi:.2e} | max_dir={max_dir:.2e}")
    bad = 0
    if not dr or fate_diff != 0:
        print(f"FAILED GLM+2020: disk_hits={len(dr)}, fate_diff={fate_diff}")
        bad += 1
    if max_dr >= 1e-8 or max_dphi >= 1e-8 or max_dir >= 1e-8:
        print(f"FAILED GLM+2020: error >= 1e-8 (dr={max_dr:.2e}, dphi={max_dphi:.2e}, dir={max_dir:.2e})")
        bad += 1
    return bad


def check_james2015_wormhole(tmp):
    """James+2015 AJP Figs. 7 & 9 (Dneg wormhole, eq. 5 & Fig. 7/9 configs):
    Five parameter sets at rho=1, l_c = 6.25 rho + a:
      Fig. 7 (W=0.05): 2a/rho = 0.01, 1.0, 10.0  (a = 0.005, 0.5, 5.0)
      Fig. 9 (2a=1.0): W/rho  = 0.014, 0.43       (a = 0.5, M = W/1.42953)
    Verifies exact critical throat radius alpha_crit = asin(rho / r(l_c)) across double and float (wh_lut),
    monotonic shrinking of alpha_crit as lensing width W grows, and >= 99.5% side-map parity.
    """
    assets_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "assets", "sky"))
    sky1 = os.path.join(assets_dir, "starmap_2020_8k.exr")
    sky2 = os.path.join(assets_dir, "wise", "wise_8k.exr")
    if not (os.path.exists(sky1) and os.path.exists(sky2)):
        print("5. James+2015 Figs. 7&9 wormhole: SKIPPED (sky EXR textures not present)")
        return 0

    def wh_r(rho, a, M, l):
        al = abs(l)
        if al <= a:
            return rho
        x = 2.0 * (al - a) / (math.pi * M)
        return rho + M * (x * math.atan(x) - 0.5 * math.log(1.0 + x * x))

    def read_pfm_rgb(path):
        with open(path, "rb") as f:
            hdr = f.readline().strip()
            w, h = map(int, f.readline().split())
            sc = float(f.readline())
            raw = f.read()
        fmt = "<" if sc < 0 else ">"
        nc = 3 if hdr == b"PF" else 1
        vals = struct.unpack(f"{fmt}{w*h*nc}f", raw)
        return w, h, nc, vals

    configs = [
        ("fig7_2a0.01", 1.0, 0.005, 0.05),
        ("fig7_2a1.0",  1.0, 0.5,   0.05),
        ("fig7_2a10.0", 1.0, 5.0,   0.05),
        ("fig9_W0.014", 1.0, 0.5,   0.014),
        ("fig9_W0.43",  1.0, 0.5,   0.43),
    ]
    nx, ny = 160, 160
    fov_deg = 35.0
    tan_half = math.tan(0.5 * math.radians(fov_deg))

    batch_path = os.path.join(tmp, "wh_j15.batch")
    job_paths = {}
    with open(batch_path, "w") as bf:
        for label, rho, a, W in configs:
            M = W / 1.42953
            lc = 6.25 * rho + a
            base = (f"--nohud --runs 1 --w {nx} --h {ny} --fov {fov_deg} --theta 90 --phi 0 "
                    f"--exposure 1 --sky-exposure 1 --wormhole {rho},{a},{M:.8f} --wh-l {lc:.6f}")
            for prec, tol in (("double", "1e-8"), ("float", "2e-5")):
                p_same = os.path.join(tmp, f"{label}_{prec}_same.pfm")
                p_two = os.path.join(tmp, f"{label}_{prec}_two.pfm")
                shot_d = os.path.join(tmp, f"{label}_{prec}.png")
                bf.write(f'{base} --prec {prec} --tol {tol} --no-sky2 --hdr "{p_same}" --shot "{shot_d}"\n')
                bf.write(f'{base} --prec {prec} --tol {tol} --hdr "{p_two}" --shot "{shot_d}"\n')
                job_paths[(label, prec)] = (p_same, p_two)

    pr = subprocess.run([B, "--batch", batch_path, "--sky", sky1, "--sky2", sky2], capture_output=True, text=True)
    if pr.returncode != 0:
        sys.exit(f"James+2015 wormhole batch failed:\n{pr.stdout}{pr.stderr}")

    bad = 0
    alphas_fig9 = {}
    summary = []
    for label, rho, a, W in configs:
        M = W / 1.42953
        lc = 6.25 * rho + a
        r_c = wh_r(rho, a, M, lc)
        alpha_crit = math.asin(rho / r_c)

        masks = {}
        for prec in ("double", "float"):
            ps, pt = job_paths[(label, prec)]
            w1, h1, nc1, v1 = read_pfm_rgb(ps)
            w2, h2, nc2, v2 = read_pfm_rgb(pt)
            assert w1 == w2 == nx and h1 == h2 == ny and nc1 == nc2 == 3
            n_px = w1 * h1
            mask = bytearray(n_px)
            for idx in range(n_px):
                off = 3 * idx
                if (abs(v1[off] - v2[off]) + abs(v1[off + 1] - v2[off + 1]) + abs(v1[off + 2] - v2[off + 2])) > 1e-6:
                    mask[idx] = 1
            masks[prec] = mask

        frac_d = sum(masks["double"]) / float(nx * ny)
        frac_f = sum(masks["float"]) / float(nx * ny)
        alpha_meas_d = math.atan(math.sqrt(frac_d * 4.0 / math.pi) * tan_half)
        alpha_meas_f = math.atan(math.sqrt(frac_f * 4.0 / math.pi) * tan_half)
        rel_d = abs(alpha_meas_d - alpha_crit) / alpha_crit
        rel_f = abs(alpha_meas_f - alpha_crit) / alpha_crit
        side_agree = sum(1 for x, y in zip(masks["double"], masks["float"]) if x == y) / float(nx * ny)
        alphas_fig9[label] = alpha_meas_d

        summary.append(
            f"{label}: alpha_crit={alpha_crit:.4f} rad, dbl={alpha_meas_d:.4f} ({rel_d*100:.2f}%), "
            f"flt={alpha_meas_f:.4f} ({rel_f*100:.2f}%), agree={side_agree*100:.2f}%"
        )
        if rel_d >= 0.025 or rel_f >= 0.025 or side_agree < 0.995:
            print(f"FAILED James+2015 wormhole ({label}): rel_d={rel_d:.4f}, rel_f={rel_f:.4f}, side_agree={side_agree:.4f}")
            bad += 1

    # Larger lensing width W smooths the funnel (smaller r(l_c) at fixed l_c - a = 6.25 rho) -> larger alpha_crit:
    if not (alphas_fig9["fig9_W0.014"] < alphas_fig9["fig7_2a1.0"] < alphas_fig9["fig9_W0.43"]):
        print(f"FAILED James+2015 Fig. 9 monotonicity: {alphas_fig9}")
        bad += 1

    print("5. James+2015 Figs. 7&9 wormhole (Dneg, 5 configs):\n   " + "\n   ".join(summary))
    return bad


def main():
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        bad += check_johnson2020(tmp)
        bad += check_luminet_subrings(tmp)
        bad += check_james2015_aberration(tmp)
        bad += check_glm2020(tmp)
        bad += check_james2015_wormhole(tmp)
    print("literature oracles OK" if not bad else f"literature oracles: {bad} checks FAILED")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
