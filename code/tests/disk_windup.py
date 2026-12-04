#!/usr/bin/env python3
"""Thin-disk surface pattern against shear wind-up (differential rotation stretching it into rings as the disk time grows).

Face-on view with a uniform temperature and no frequency shift, so that only the pattern is left. The annulus is unwrapped to (radius, azimuth) and the test
compares the RMS gradient along the radius with the one along the azimuth: threads that wind into rings raise the radial/azimuthal ratio.
It also checks that the pattern still moves and does not loop back to the t = 0 image. Usage: disk_windup.py <v4_0-metric-api binary>
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

BASE = ["--nohud", "--nosky", "--w", "720", "--h", "720", "--samples", "16", "--seed", "7", "--a", "0.9", "--theta", "0.5", "--dist", "60",
        "--fov", "36", "--rout", "16", "--profile", "newtonian", "--disk-temp", "uniform", "--noshift"]
CASES = {
    "default pattern, float": ["--prec", "float", "--tol", "2e-5"],
    "default pattern, double": ["--prec", "double"],
    "default pattern, wavefront": ["--prec", "float", "--tol", "2e-5", "--wavefront"],
    "filament texture (--disk-tex), float": ["--prec", "float", "--tol", "2e-5", "--disk-tex", "0.9,12,6,3"],
}
TIMES = [0, 7, 28, 100, 280, 507, 2000]  # M; 7 and 507 are half way through a cross-fade; 28 and 280 are whole cycles of shear.hpp, where a looping scheme repeats t = 0
MAX_GROWTH = 1.35               # allowed growth of the radial/azimuthal gradient ratio with respect to t = 0
MIN_CONTRAST = 0.85             # allowed loss of contrast (std of the unwrapped pattern) with respect to t = 0


def unwrap(img):
    h, w = img.shape
    cy, cx = (h - 1) / 2, (w - 1) / 2
    lit = np.argwhere(img > 0.02)
    rad = np.hypot(lit[:, 0] - cy, lit[:, 1] - cx)
    outer = np.percentile(rad, 99)
    r = np.arange(0.45 * outer, 0.92 * outer, 1.0)  # inside the outer edge, outside the shadow and the higher-order images
    nphi = int(2 * np.pi * r.mean())
    phi = np.linspace(0, 2 * np.pi, nphi, endpoint=False)
    rr, pp = np.meshgrid(r, phi, indexing="ij")
    return map_coordinates(img, [cy + rr * np.sin(pp), cx + rr * np.cos(pp)], order=1), r


def measure(img):
    u, r = unwrap(img)
    u = u - u.mean(axis=1, keepdims=False).mean()
    dr = np.diff(u, axis=0)
    arc = (r[:, None] * (2 * np.pi / u.shape[1]))
    dphi = (np.roll(u, -1, axis=1) - u) / arc
    return np.sqrt(np.mean(dr ** 2)) / np.sqrt(np.mean(dphi ** 2)), float(u.std())


def main():
    exe, fails = sys.argv[1], 0
    with tempfile.TemporaryDirectory() as tmp:
        for name, extra in CASES.items():
            ref, first = None, None
            for t in TIMES:
                png = Path(tmp) / "d.png"
                subprocess.run([exe, *BASE, *extra, "--time", str(t), "--shot", str(png)], check=True, capture_output=True)
                img = np.asarray(Image.open(png).convert("L"), dtype=np.float64) / 255
                ratio, std = measure(img)
                if t == 0:
                    ref, first = (ratio, std), img
                    print(f"{name}: t = 0    ratio {ratio:6.2f}  contrast {std:.4f}")
                    continue
                moved = float(np.abs(img - first).mean())
                ok = ratio <= MAX_GROWTH * ref[0] and std >= MIN_CONTRAST * ref[1] and moved > 0.002
                fails += not ok
                print(f"{name}: t = {t:<4} ratio {ratio:6.2f} (x{ratio / ref[0]:.2f})  contrast x{std / ref[1]:.2f}  moved {moved:.4f}  {'ok' if ok else 'FAIL'}")
    print(f"disk wind-up: {fails} failures")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
