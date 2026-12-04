#!/usr/bin/env python3
"""Thick layer with 3D filaments: no renewal of the whole disk at once, no loop, no wind-up into rings.

Face-on view. BEAT: mean squared change between the images at t and t + 0.5 M, for t over 56 M. With one clock for all radii this series rises and falls
in step with the clock (measured: 0.67 .. 1.33 of its mean, period 14 M, the same inside and outside): the whole disk is renewed in a rhythm. The test takes
the amplitude of that series at the periods 14 and 28 M, relative to its mean. LOOP: t = 14 k must not give the t = 0 image.
WIND-UP: at large times the radial/azimuthal gradient ratio and the contrast (disk_windup.measure) stay near their t = 0 values.
Brightness is deliberately not a criterion: a non-uniform rotating disk varies in brightness. Usage: disk_filaments_anim.py <v4_0-metric-api binary>
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from disk_windup import measure  # noqa: E402

BASE = ["--nohud", "--nosky", "--w", "480", "--h", "480", "--samples", "4", "--seed", "7", "--prec", "float", "--tol", "2e-5", "--a", "0.9", "--theta", "0.5",
        "--dist", "60", "--fov", "36", "--rout", "16", "--hr", "0.016", "--tau", "2.3", "--flare", "0.1", "--vol-sub", "6", "--profile", "nt",
        "--disk-filaments", "1.25"]
STARTS = range(0, 56)          # M
DT = 0.5                       # M
MAX_BEAT = 0.10                # amplitude / mean at 14 or 28 M (the two-copy global clock of 9274fe7b has a swing of +-0.33)
MIN_MOVED = 0.5                # grey levels of 255
LONG_TIMES = [507, 2000]       # M
RATIO_GROWTH, MIN_CONTRAST = 1.35, 0.85


def main():
    exe, fails = sys.argv[1], 0
    with tempfile.TemporaryDirectory() as tmp:
        def shot(t):
            png = Path(tmp) / "d.png"
            subprocess.run([exe, *BASE, "--time", str(t), "--shot", str(png)], check=True, capture_output=True)
            return np.asarray(Image.open(png).convert("L"), dtype=np.float64)

        ref = shot(0)
        lit = ref > 3
        change = np.array([np.mean((shot(t + DT)[lit] - shot(t)[lit]) ** 2) for t in STARTS])
        spectrum = np.abs(np.fft.rfft(change - change.mean())) * 2 / len(change) / change.mean()
        beat = max(spectrum[len(change) // 14], spectrum[len(change) // 28])
        ok = beat <= MAX_BEAT
        fails += not ok
        print(f"renewal beat at 14 / 28 M: {100 * beat:.1f} %  {'ok' if ok else 'FAIL'}  (spread p98 - p2: {100 * (np.percentile(change, 98) - np.percentile(change, 2)) / change.mean():.1f} %)")
        moved = min(np.abs(shot(14 * k) - ref).mean() for k in (1, 2, 4, 8))
        ok = moved >= MIN_MOVED
        fails += not ok
        print(f"closest to t = 0 among t = 14, 28, 56, 112: {moved:.3f}  {'ok' if ok else 'FAIL (loop)'}")
        r0, s0 = measure(ref / 255)
        for t in LONG_TIMES:
            r, s = measure(shot(t) / 255)
            ok = r <= RATIO_GROWTH * r0 and s >= MIN_CONTRAST * s0
            fails += not ok
            print(f"t = {t:<5} ratio x{r / r0:.2f}  contrast x{s / s0:.2f}  {'ok' if ok else 'FAIL (wind-up)'}")
    print(f"filament animation: {fails} failures")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
