"""The final cut of video 2 (author's review of 2026-11-28): clips of the normal (segments_v5) and the slow (segments_v5_slow) versions in one video.
The true-scale descent (t09) is left out. compose_final.py builds the work folder from the frames of both versions; then
  BHS_SEGMENTS=segments_v5_final assemble.py --hdr --workdir data/video2_final
"""
import math
from dataclasses import replace

import segments_v5 as N
import segments_v5_slow as S
from segments import FPS, OVERLAP

CUT = (("t01", "slow"), ("t02", "normal"), ("t03", "slow"), ("t04", "slow"), ("t05d", "slow"), ("t05", "normal"), ("t05e", "slow"), ("t06", "slow"),
       ("t07", "slow"), ("t08", "normal"), ("t10", "slow"))
SOURCE = dict(CUT)
_VERSIONS = {"normal": {s.id: s for s in N.SEGMENTS}, "slow": {s.id: s for s in S.SEGMENTS}}

SEGMENTS = [_VERSIONS[version][sid] for sid, version in CUT]
SEGMENTS[0] = replace(SEGMENTS[0], key=SEGMENTS[0].key.replace(" · true scale", ""))


def starts():
    t = 0.0
    out = {}
    for s in SEGMENTS:
        out[s.id] = t
        t += s.dur
    return out, t


def frames_needed(sid):
    """a clip carries the cross-fade into the next one, except the last"""
    seg = next(s for s in SEGMENTS if s.id == sid)
    return math.ceil((seg.dur + (0.0 if seg is SEGMENTS[-1] else OVERLAP)) * FPS)
