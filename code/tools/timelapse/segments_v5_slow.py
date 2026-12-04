"""Segments of the slow version of video 2: the clips of segments_v5, longer where the slower speeds (slowmotion.py) need it, captions with the slow numbers."""
from dataclasses import replace

import segments_v5 as N
from segments import FPS, OVERLAP  # noqa: F401

DURATIONS = {"t02": 30, "t03": 20, "t04": 15, "t05": 40, "t05d": 15, "t05e": 20, "t06": 28, "t07": 22, "t08": 26}
CAPTIONS = {
    "t02": {"key": "Sgr A* scale, 230 GHz, i = 70° · 2 M per second (60 M), interpolated between snapshots 20 M apart · R_high = 5 · M_unit kept from the i = 17°, R_high = 20 fit: the flux is not recalibrated for this view"},
    "t03": {"title": "Lense–Thirring: a tilted torus (SANE run tilted by 15°)",
            "key": "i = 70°, R_high = 5 · 240 M per second (4800 M in 20 s), interpolated between snapshots 20 M apart · gas shells precess at a common rate: about 119° here (period about 14 500 M, extrapolated from about 200° measured; 4.3e6 Msun: 3.6 days)"},
    "t05d": {"key": "gridless: every particle is a point source, no binning · circular geodesics from 6 to 22 M, a = 0.9375 · 2 M per second · gravity only"},
}

SEGMENTS = [replace(s, dur=DURATIONS.get(s.id, s.dur), **CAPTIONS.get(s.id, {})) for s in N.SEGMENTS]


def starts():
    t = 0.0
    out = {}
    for s in SEGMENTS:
        out[s.id] = t
        t += s.dur
    return out, t
