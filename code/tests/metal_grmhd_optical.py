#!/usr/bin/env python3
"""GRMHD in visible light on Metal.

  metal_grmhd_optical.py BINARY SNAPSHOT.bgm

The image is compared with CUDA by tests/metal_features.py check grmhd_optical; these are the physical checks on top of it:
  content  the optical image is not black and is not the radio false-colour image
  sky      gas is translucent: with the sky on, the lensed sky changes pixels (the radio mode shows no sky)
  parity   float and double (df64) integrations agree
"""
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image


def main():
    app, snap = sys.argv[1], sys.argv[2]
    base = ["--nohud", "--w", "320", "--h", "180", "--samples", "2", "--seed", "7", "--grmhd", snap, "--disk-model", "grmhd", "--theta", "75", "--dist", "150", "--fov", "25",
            "--tau", "0.002", "--tpeak", "12000", "--exposure", "3.2"]  # the default tau makes this snapshot opaque everywhere (a flat wash)
    flt = ["--prec", "float", "--tol", "2e-5"]
    fails = 0

    def check(name, ok, detail):
        nonlocal fails
        fails += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name:8s} {detail}")

    with tempfile.TemporaryDirectory() as tmp:
        def render(tag, args):
            out = pathlib.Path(tmp) / f"{tag}.png"
            p = subprocess.run([app, *base, *args, "--shot", str(out)], capture_output=True, text=True, check=False, timeout=600)
            return p, (np.asarray(Image.open(out).convert("RGB"), float) if out.exists() else None)

        (_, opt), (_, radio) = render("opt", ["--nosky", *flt, "--grmhd-optical"]), render("radio", ["--nosky", *flt])
        if opt is None or radio is None:
            check("content", False, "no image")
            print(f"grmhd optical: {fails} failures")
            return 1
        lit = (opt.max(2) > 8).mean()
        check("content", lit > 0.02 and np.abs(opt - radio).mean() > 1.0, f"lit pixels {100 * lit:.1f} %, mean difference from radio {np.abs(opt - radio).mean():.2f}")
        _, sky = render("sky", [*flt, "--grmhd-optical"])
        changed = (np.abs(sky - opt).max(2) > 8).mean()
        check("sky", changed > 0.001, f"{100 * changed:.2f} % of the pixels change with the sky on")
        _, dbl = render("dbl", ["--nosky", "--prec", "double", "--grmhd-optical"])
        d = np.abs(dbl - opt)
        check("parity", d.mean() <= 1.5 and (d.max(2) > 8).mean() < 0.02, f"float vs df64: MAE {d.mean():.3f}, {100 * (d.max(2) > 8).mean():.2f} % of the pixels > 8 levels")
    print(f"grmhd optical: {fails} failures")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
