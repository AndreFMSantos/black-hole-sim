"""Segments of video 2: only the clips of the new versions and variants, 4K HDR10, no narration.

Camera: none shared; every segment carries its own (tool "clip2" in render.py), except the true-scale descent which is a ship route.
Order: title card, own SANE GRMHD, tilted torus (Lense-Thirring precession), debris ring and stream, wormhole curved entry (crossing, bounce),
scripted free fly, true scale, closing card.
"""
from segments import Seg, FPS, OVERLAP  # noqa: F401

SEGMENTS = [
    Seg("t01", "clip2", 4, "What is new since the first video", "own GRMHD runs · tilted disk · debris · wormhole entry · free fly · true scale", {"kind": "card"}),
    Seg("t02", "clip2", 20, "Our own SANE GRMHD (AthenaK, a = 0.9375)",
        "Sgr A* scale, 230 GHz, i = 70° · 600 M, interpolated between snapshots · R_high = 5 · M_unit kept from the i = 17°, R_high = 20 fit: the flux is not recalibrated for this view", {"kind": "sane"}),
    Seg("t03", "clip2", 15, "Lense–Thirring: a tilted torus precesses at a common rate",
        "SANE run tilted by 15° · i = 70°, R_high = 5 · one frame per snapshot, 20 M apart · gas shells precess at a common rate: period about 14 500 M, extrapolated from about 200° measured (4.3e6 Msun: 3.6 days)", {"kind": "lt"}),
    Seg("t04", "clip2", 8, "Debris: a ring of 60 000 test particles", "exact Kerr geodesics, a = 0.9375 · gravity only, no pressure", {"kind": "debris", "clip": 0}),
    Seg("t05", "clip2", 10, "Debris: a tidal stream falls in", "120 000 particles, gridless · bound orbits precess and spread · gravity only: streams cross where gas would shock", {"kind": "debris", "clip": 1}),
    Seg("t05d", "clip2", 10, "Debris: a disk of one million test particles", "gridless: every particle is a point source, no binning · circular geodesics from 6 to 22 M, a = 0.9375 · 400 M in 10 s · gravity only", {"kind": "debdisk"}),
    Seg("t05e", "clip2", 15, "Interstellar 3D: domain-warped filaments & dust lanes",
        "ARTISTIC: 3D volumetric ray-marched disk · bounded Keplerian shear · dust absorption · slow orbit, a = 0.6", {"kind": "interstellar3d"}),
    Seg("t06", "clip2", 14, "Wormhole: free fall that crosses the throat", "0.6 c inwards, 0.04 c sideways · conserved E and L · the camera looks along its velocity", {"kind": "wh", "clip": 0}),
    Seg("t07", "clip2", 12, "Wormhole: a little more angular momentum, no crossing", "0.056 c sideways instead of 0.04: E² − 1 < L²/r² at the throat · the path turns back 1.19 throat radii from the centre", {"kind": "wh", "clip": 1}),
    Seg("t08", "clip2", 12, "Free fly: no gravity, only x, y, z", "scripted path · the same rule as the UI: approach, then circle the hole with the view locked on it", {"kind": "fly"}),
    Seg("t09", "route", 40, "True scale: descent through circular orbits",
        "Sgr A* (4.297e6 Msun): 1 M = 21.16 s = 6.345e6 km · the HUD quotes the real distance and orbital period", {"kind": "truescale", "flags": ["--profile", "nt"], "samples": 16, "spin": 0.9375, "hud": True}),
    Seg("t10", "clip2", 4, "black-hole-sim", "open source · every number in this video comes from a test or a measured run", {"kind": "card"}),
]


def starts():
    t = 0.0
    out = {}
    for s in SEGMENTS:
        out[s.id] = t
        t += s.dur
    return out, t
