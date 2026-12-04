#!/usr/bin/env python3
"""Tile-by-tile comparison of two `--ui-scenarios` contact sheets (480x270 tiles, 4 columns): a candidate renderer (Metal) against the CUDA one.

  sheet_compare.py REFERENCE.png CANDIDATE.png

Prints, per tile, the mean absolute difference (8-bit levels), the share of pixels differing by more than 8 levels, and 'blank' for tiles the candidate does not draw
(refused scenarios). Exit code 0 always: it is a progress report, the pass/fail oracle for the thin-disk cases is metal_compare.py.
"""
import sys

import numpy as np
from PIL import Image

TW, TH, COLS = 480, 270, 4

a = np.asarray(Image.open(sys.argv[1]).convert("RGB"), float)
b = np.asarray(Image.open(sys.argv[2]).convert("RGB"), float)
rows = a.shape[0] // TH
for i in range(rows * COLS):
    x, y = (i % COLS) * TW, (i // COLS) * TH
    ta, tb = a[y:y + TH, x:x + TW], b[y:y + TH, x:x + TW]
    if ta.max() == 0 and tb.max() == 0:
        continue
    if tb.max() == 0:
        print(f"[{i:2d}] blank (not drawn)")
        continue
    d = np.abs(ta - tb)
    print(f"[{i:2d}] MAE {d.mean():7.3f}  >8 levels {100 * (d.max(2) > 8).mean():6.2f} %  max {d.max():3.0f}")
