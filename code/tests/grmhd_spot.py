#!/usr/bin/env python3
"""Level B: the hot spot in GRMHD mode (--spot r,phi,size,amp with --disk-model grmhd): a Gaussian density bump orbiting at the Keplerian rate of its radius.

  grmhd_spot.py BINARY DUMP.bgm

1. the spot adds flux (it is extra emission), 2. after one orbital period 2 pi (r^1.5 + a) the image is the same as at t = 0 (the phase advances at Omega_K, flux equal to 1e-4),
3. half a period later the flux differs (the spot is on the other side, the Doppler beaming changes).
"""
import re
import subprocess
import sys

B, DUMP = sys.argv[1], sys.argv[2]
A, R = 0.9375, 8.0
T = 2.0 * 3.141592653589793 * (R ** 1.5 + A)
BASE = ["--nohud", "--nosky", "--runs", "1", "--w", "128", "--h", "72", "--prec", "float", "--samples", "2", "--dist", "150", "--fov", "11", "--theta", "17", "--phi", "0", "--nu-ghz", "230",
        "--mbh", "6.5e9", "--disk-model", "grmhd", "--grmhd", DUMP, "--electrons", "rhigh", "--rhigh", "20", "--munit", "8.589e24", "--emission", "leung", "--radio-cal", "--d-pc", "16.8e6"]


def flux(extra):
    p = subprocess.run([B] + BASE + extra, capture_output=True, text=True)
    m = re.search(r"total flux\s*=\s*([0-9.eE+-]+) Jy", p.stdout)
    if p.returncode != 0 or not m:
        sys.exit(f"render failed: {p.stdout[-300:]}{p.stderr[-300:]}")
    return float(m.group(1))


f0 = flux([])
SP = ["--spot", f"{R},0,1.5,20"]
fs0 = flux(SP + ["--time", "0"])
fsT = flux(SP + ["--time", f"{T:.6f}"])
fsH = flux(SP + ["--time", f"{T / 2:.6f}"])
print(f"flux without spot {f0:.5f} Jy; spot at t = 0 {fs0:.5f}; after one period ({T:.2f} M) {fsT:.5f}; after half a period {fsH:.5f}")
ok = True
if not fs0 > 1.01 * f0:
    print("FAIL: the spot must add flux"); ok = False
if abs(fsT / fs0 - 1.0) > 1e-4:
    print("FAIL: one orbital period must bring the spot back"); ok = False
if abs(fsH / fs0 - 1.0) < 3e-3:
    print("FAIL: half a period later the flux must differ (Doppler)"); ok = False
sys.exit(0 if ok else 1)
