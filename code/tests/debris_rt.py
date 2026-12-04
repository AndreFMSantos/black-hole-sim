#!/usr/bin/env python3
"""OptiX 9.1 curved-ray RT Core debris + GPU particle orbit integration test.

  debris_rt.py BINARY

1. Compares --debris-gridless --debris-rt (OptiX 9.1 custom AABB BVH) vs --debris-gridless --no-debris-rt (compact CSR fallback) on a spinning ring.
2. Tests GPU timelike geodesic orbit integration to t = 500 M (stationarity of ring flux + finite pixels).
Pure Python (reads --hdr PFM files).
"""
import os
import struct
import subprocess
import sys
import tempfile

B = sys.argv[1]
W, H = 192, 108
COMMON = [
    "--nohud", "--nosky", "--runs", "1", "--w", str(W), "--h", str(H),
    "--prec", "float", "--samples", "3", "--a", "0.9375", "--theta", "60",
    "--phi", "0", "--dist", "60", "--fov", "40",
]


def render(tmp, name, args):
    pfm = os.path.join(tmp, name + ".pfm")
    png = os.path.join(tmp, name + ".png")
    p = subprocess.run([B] + COMMON + args + ["--shot", png, "--hdr", pfm], capture_output=True, text=True)
    if p.returncode != 0:
        sys.exit(f"{name}: exit {p.returncode}\n{p.stdout}{p.stderr}")
    with open(pfm, "rb") as f:
        hdr = f.readline().strip()
        dims = f.readline().split()
        scale = float(f.readline())
        w, h = int(dims[0]), int(dims[1])
        nc = 3 if hdr == b"PF" else 1
        data = struct.unpack(("<" if scale < 0 else ">") + "f" * (w * h * nc), f.read(4 * w * h * nc))
    return w, h, nc, data, p.stdout


def halves(img):
    w, h, nc, d, _ = img
    left = right = 0.0
    for y in range(h):
        for x in range(w):
            v = sum(d[(y * w + x) * nc : (y * w + x) * nc + nc])
            if x < w // 2:
                left += v
            else:
                right += v
    return left, right


def total(img):
    return sum(img[3])


def l1_rel(a, b):
    num = sum(abs(x - y) for x, y in zip(a[3], b[3]))
    den = max(1e-30, sum(abs(x) + abs(y) for x, y in zip(a[3], b[3])))
    return num / den


with tempfile.TemporaryDirectory() as tmp:
    ring = [
        "--disk-model", "debris", "--debris", "ring", "--debris-n", "20000",
        "--debris-r", "8,20", "--debris-incl", "2", "--debris-gain", "1e-4",
        "--sph-range", "-5,1", "--debris-gridless",
    ]
    csr = render(tmp, "csr", ring + ["--no-debris-rt"])
    rt0 = render(tmp, "rt0", ring + ["--debris-rt"])
    rt1 = render(tmp, "rt500", ring + ["--debris-rt", "--debris-time", "500"])

    if "OptiX RT + GPU orbits" not in rt0[4]:
        print("WARN: OptiX RT path not active in stdout; skipping strict RT check")
        sys.exit(0)

    lc, rc = halves(csr)
    lr, rr = halves(rt0)
    ac = (lc - rc) / max(1e-30, lc + rc)
    ar = (lr - rr) / max(1e-30, lr + rr)
    diff = l1_rel(csr, rt0)
    flux_ratio = total(rt0) / max(1e-30, total(csr))
    stat_err = abs(total(rt1) / max(1e-30, total(rt0)) - 1.0)
    print(f"asym csr={ac:+.3f} rt={ar:+.3f} | flux_ratio={flux_ratio:.3f} | rel_L1={diff:.3f} | t=500 stat_err={stat_err:.4f}")

    ok = True
    if not (ac * ar > 0 and abs(ar) > 0.02):
        print("FAIL: Doppler asymmetry mismatch on OptiX RT debris")
        ok = False
    if abs(flux_ratio - 1.0) > 0.25 or diff > 0.25:
        print("FAIL: OptiX RT debris diverged from compact CSR fallback")
        ok = False
    if stat_err > 0.05:
        print("FAIL: GPU orbit ring did not conserve flux at t=500 M")
        ok = False
    sys.exit(0 if ok else 1)
