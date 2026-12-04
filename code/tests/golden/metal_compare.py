#!/usr/bin/env python3
"""Metal backend against the CUDA golden images (the physical oracle of the v4.0 refactor).

  metal_compare.py BINARY [--only SUBSTR] [--keep DIR]

Renders every case of golden.py with the Metal binary (256x144, 1 sample, fixed seed) and compares it with the golden PNG of the CUDA app (images_v4/ for the cases whose physics
v4.0 changed on purpose). Metal float is not bit-identical to CUDA (different FMA contraction, df64 instead of FP64), so the criterion is statistical:
  OK      mean abs diff <= 0.35 levels and < 1 % of the pixels differ by more than 8 levels
  CLOSE   mean abs diff <= 1.5 levels (sub-pixel edge shifts, noise)
  DIFF    anything else (a real difference)
  N/A     the backend refuses the case (prints why): not implemented yet
Exit code 0 when no case is DIFF.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import golden

HERE = Path(__file__).resolve().parent


def main():
    binary = Path(sys.argv[1]).resolve()
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else ""
    keep = Path(sys.argv[sys.argv.index("--keep") + 1]) if "--keep" in sys.argv else None
    golden.V4_BINARY = True
    tmp = keep or (HERE / "_metal_check")
    tmp.mkdir(exist_ok=True, parents=True)
    counts = {"OK": 0, "CLOSE": 0, "DIFF": 0, "N/A": 0}
    for n in golden.CASES:
        if only and only not in n:
            continue
        out = tmp / f"{n}.png"
        cmd = [str(binary)] + golden.BASE + golden.CASES[n] + ["--shot", str(out)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if r.returncode != 0 or not out.exists():
            why = (r.stderr.strip().splitlines() or ["?"])[-1][:110]
            counts["N/A"] += 1
            print(f"N/A   {n:34s} {why}")
            continue
        ref = golden.ref_dir(n, HERE / "images") / f"{n}.png"
        a = np.asarray(Image.open(ref).convert("RGB"), float)
        b = np.asarray(Image.open(out).convert("RGB"), float)
        d = np.abs(a - b)
        mae, frac, mx = d.mean(), (d.max(2) > 8).mean(), d.max()
        st = "OK" if mae <= 0.35 and frac < 0.01 else "CLOSE" if mae <= 1.5 else "DIFF"
        counts[st] += 1
        print(f"{st:5s} {n:34s} MAE {mae:6.3f}  >8 levels: {100 * frac:5.2f} % px  max {mx:3.0f}")
        if not keep:
            out.unlink()
    if not keep:
        try:
            tmp.rmdir()
        except OSError:
            pass
    print("  ".join(f"{k} {v}" for k, v in counts.items()))
    return 1 if counts["DIFF"] else 0


if __name__ == "__main__":
    sys.exit(main())
