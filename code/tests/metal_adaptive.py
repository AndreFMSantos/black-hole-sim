#!/usr/bin/env python3
"""Adaptive sampling (--adaptive: 4 samples everywhere, the rest only in the 2x2 quads that need them) on Metal, against full supersampling.

  metal_adaptive.py BINARY

  exact    with a tolerance so small that every quad that is not flat gets all the samples, the image equals full supersampling (this checks the quad list)
  quality  with the default tolerance, PSNR against full supersampling >= 40 dB
  speed    with the default tolerance, a frame takes at most 1/MIN_SPEEDUP of the full one: 1.5 for the smooth disks (9 % of the quads refined). For
           interstellar3d only "not slower": the filaments make 39 % of the quads need all the samples and those are the expensive rays; measured
           1.13-1.28x on 2026-11-30 (first guessed 1.5, before that fraction was known; sorting the quad list for SIMD coherence did not change it)
  bounds   a route frame with --adaptive under Metal GPU validation: no invalid memory access
"""
import os
import pathlib
import re
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

MIN_SPEEDUP = {"interstellar3d": 1.0, "thin-disk": 1.5, "thick-layer": 1.5}
COMMON = ["--nohud", "--w", "640", "--h", "360", "--nosky", "--prec", "float", "--tol", "2e-5", "--samples", "16", "--runs", "3"]
SCENES = {
    "interstellar3d": ["--preset", "interstellar3d", "--theta", "80.5", "--dist", "43"],
    "thin-disk": ["--a", "0.9", "--theta", "80", "--dist", "40"],
    "thick-layer": ["--a", "0.9", "--theta", "80", "--dist", "40", "--hr", "0.06", "--tau", "4"],
}


def main():
    app, fails = sys.argv[1], 0
    with tempfile.TemporaryDirectory() as tmp:
        def render(tag, args):
            out = pathlib.Path(tmp) / f"{tag}.png"
            p = subprocess.run([app, *COMMON, *args, "--shot", str(out)], capture_output=True, text=True, check=True, timeout=900)
            ms = float(re.search(r"mean of \d+: ([0-9.]+) ms/frame", p.stdout).group(1))
            return np.asarray(Image.open(out).convert("RGB"), float), ms

        for name, args in SCENES.items():
            full, t_full = render(f"{name}_full", args)
            every, _ = render(f"{name}_every", [*args, "--adaptive", "--adaptive-tol", "1e-5"])
            fast, t_fast = render(f"{name}_fast", [*args, "--adaptive"])
            d = np.abs(every - full)
            psnr = 10 * np.log10(255 ** 2 / max(((fast - full) ** 2).mean(), 1e-12))
            for what, ok, detail in [("exact", d.mean() < 0.01 and d.max() <= 2, f"MAE {d.mean():.4f}, largest {d.max():.0f}"),
                                     ("quality", psnr >= 40.0, f"PSNR {psnr:.2f} dB"),
                                     ("speed", t_full / t_fast >= MIN_SPEEDUP[name], f"{t_full:.1f} -> {t_fast:.1f} ms = {t_full / t_fast:.2f}x")]:
                fails += not ok
                print(f"{'ok  ' if ok else 'FAIL'} {name:14s} {what:7s} {detail}")
        # routes, videos and the interactive window add samples one by one (never adaptively): with --adaptive set they must not touch the adaptive buffers
        route = pathlib.Path(__file__).resolve().parents[1] / "routes" / "demo-waypoints.json"
        env = {**os.environ, "MTL_DEBUG_LAYER": "1", "MTL_SHADER_VALIDATION": "1", "MTL_SHADER_VALIDATION_REPORT_TO_STDERR": "1"}
        q = subprocess.run([app, "--nohud", "--nosky", "--w", "640", "--h", "360", "--samples", "2", "--adaptive", "--route", str(route), "--route-frame", "10", "--route-shot", f"{tmp}/route.png"],
                           capture_output=True, text=True, check=False, timeout=900, env=env)
        bad = [x for x in (q.stdout + q.stderr).splitlines() if "Invalid" in x]
        ok = q.returncode == 0 and not bad
        fails += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {'route frame':14s} bounds  GPU validation: {bad[0].split('Invalid Metal usage: ')[-1][:130] if bad else 'clean'}")
    print(f"metal adaptive sampling: {fails} failures")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
