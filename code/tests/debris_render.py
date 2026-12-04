#!/usr/bin/env python3
"""Level A: the debris cloud renderer (--disk-model debris) against physics it must respect.

  debris_render.py BINARY

1. DOPPLER SIDE: a prograde ring (a = 0.9375) is brighter on the same side of the image as the prograde thin Novikov-Thorne disk (the side whose gas moves toward the camera),
   and a retrograde ring flips the asymmetry: the gas velocity read from the grid (mean covariant 4-velocity) and the gas-frame energy E = -g^{mu nu} k_mu u_nu have the right sign.
2. THE RING SURVIVES ITS OWN EVOLUTION: the same ring advanced to t = 700 M (several orbits at r ~ 8-20) has the same total brightness within 4 % (the cloud is stationary: no particle is lost or blown away).
3. A TIDAL STREAM CHANGES: a stream at t = 0 and at t = 4000 M gives different images (it falls, precesses and spreads) and both are finite and non-empty.
Pure Python (no numpy/PIL): the images are read from the PFM the renderer writes (--hdr).
"""
import os
import struct
import subprocess
import sys
import tempfile

B = sys.argv[1]
W, H = 192, 108
COMMON = ["--nohud", "--nosky", "--runs", "1", "--w", str(W), "--h", str(H), "--prec", "float", "--samples", "3", "--a", "0.9375", "--theta", "60", "--phi", "0", "--dist", "60", "--fov", "40"]


def render(tmp, name, args):
    path = os.path.join(tmp, name + ".pfm")
    p = subprocess.run([B] + COMMON + args + ["--shot", os.path.join(tmp, name + ".png"), "--hdr", path], capture_output=True, text=True)
    if p.returncode != 0:
        sys.exit(f"{name}: exit {p.returncode}\n{p.stdout}{p.stderr}")
    with open(path, "rb") as f:
        hdr = f.readline().strip(); dims = f.readline().split(); scale = float(f.readline())
        w, h = int(dims[0]), int(dims[1]); nc = 3 if hdr == b"PF" else 1
        data = struct.unpack(("<" if scale < 0 else ">") + "f" * (w * h * nc), f.read(4 * w * h * nc))
    return w, h, nc, data


def halves(img):
    w, h, nc, d = img
    left = right = 0.0
    for y in range(h):
        for x in range(w):
            v = sum(d[(y * w + x) * nc: (y * w + x) * nc + nc])
            if x < w // 2: left += v
            else: right += v
    return left, right


def total(img):
    return sum(img[3])


def l1(a, b):
    return sum(abs(x - y) for x, y in zip(a[3], b[3])) / max(1e-30, sum(a[3]) + sum(b[3]))


tmp = tempfile.mkdtemp()
RING = ["--disk-model", "debris", "--debris", "ring", "--debris-n", "40000", "--debris-r", "8,20", "--debris-incl", "2", "--debris-gain", "1e-4", "--sph-range", "-5,1"]
pro = render(tmp, "pro", RING)
retro = render(tmp, "retro", RING + ["--debris-retro"])
thin = render(tmp, "thin", ["--rout", "20"])
lp, rp = halves(pro); lr, rr = halves(retro); lt, rt = halves(thin)
asym = lambda l, r: (l - r) / (l + r)
ap, ar, at = asym(lp, rp), asym(lr, rr), asym(lt, rt)
print(f"left-right asymmetry: debris prograde {ap:+.3f}, debris retrograde {ar:+.3f}, thin disk {at:+.3f}")
ok = True
if not (ap * at > 0 and abs(ap) > 0.02):
    print("FAIL: the prograde ring must be bright on the same side as the thin disk"); ok = False
if not (ar * ap < 0):
    print("FAIL: the retrograde ring must flip the asymmetry"); ok = False

late = render(tmp, "late", RING[:] + ["--debris-time", "700"])
dt = abs(total(late) / total(pro) - 1.0)
print(f"ring flux at t = 700 M relative to t = 0: {total(late) / total(pro):.4f}")
if dt > 0.04:
    print("FAIL: the ring changed its total brightness by more than 4 % (particles lost?)"); ok = False

STREAM = ["--disk-model", "debris", "--debris", "stream", "--debris-n", "6000", "--debris-stream", "12,150,500", "--a", "0", "--phi", "180", "--debris-gain", "1e-3", "--sph-range", "-6,0"]
s0 = render(tmp, "s0", STREAM)
s1 = render(tmp, "s1", STREAM + ["--debris-time", "4000"])
d = l1(s0, s1)
print(f"stream: flux t = 0 {total(s0):.4g}, t = 4000 {total(s1):.4g}, relative L1 difference {d:.3f}")
if not (total(s0) > 0 and total(s1) > 0 and d > 0.1):
    print("FAIL: the stream must be non-empty and evolve"); ok = False
CL = ["--disk-model", "debris", "--debris", "cluster", "--debris-n", "2000", "--debris-r", "15,60", "--debris-gain", "2e-4", "--sph-range", "-6,-1", "--dist", "150", "--debris-grid", "96,48,192"]
c0 = render(tmp, "c0", CL)
c1 = render(tmp, "c1", CL + ["--debris-time", "1500"])
dc = l1(c0, c1)
print(f"cluster: flux t = 0 {total(c0):.4g}, t = 1500 {total(c1):.4g}, relative L1 difference {dc:.3f}")
if not (total(c0) > 0 and total(c1) > 0 and 0.01 < dc < 1.5):
    print("FAIL: the cluster must be visible and move"); ok = False

RING_GL = RING + ["--debris-gridless"]
probe = subprocess.run([B] + COMMON + RING_GL + ["--shot", os.path.join(tmp, "pro_gl.png")], capture_output=True, text=True)
if probe.returncode != 0 and "CUDA-only" in (probe.stdout + probe.stderr):
    print("gridless ring: skipped (CUDA-only)")
else:
    pro_gl = render(tmp, "pro_gl", RING_GL)
    retro_gl = render(tmp, "retro_gl", RING_GL + ["--debris-retro"])
    late_gl = render(tmp, "late_gl", RING_GL + ["--debris-time", "700"])
    ap_gl = asym(*halves(pro_gl))
    ar_gl = asym(*halves(retro_gl))
    dt_gl = abs(total(late_gl) / total(pro_gl) - 1.0)
    print(f"gridless ring: asym pro={ap_gl:+.3f}, retro={ar_gl:+.3f}, flux(700)/flux(0)={total(late_gl)/total(pro_gl):.4f}")
    if not (ap_gl * at > 0 and abs(ap_gl) > 0.02):
        print("FAIL: gridless prograde ring asymmetry mismatch"); ok = False
    if not (ar_gl * ap_gl < 0):
        print("FAIL: gridless retrograde ring must flip asymmetry"); ok = False
    if dt_gl > 0.04:
        print("FAIL: gridless ring changed total brightness by more than 4 %"); ok = False
sys.exit(0 if ok else 1)
