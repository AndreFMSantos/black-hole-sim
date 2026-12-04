"""Speeds of the slow version of video 2 (render.py --slow), as functions of the time s in seconds from the start of a clip.

The author's choice (2026-11-27): the speeds of the app. Disks advance 1 or 2 M of disk time per second, GRMHD 2 M per second (except the tilted run: 240 M per
second, so that its precession shows), camera orbits turn 1 degree per second; the clips are as long as their story needs (durations in segments_v5_slow.py).
"""
import math

ORBIT_DEG_PER_S = 1.0        # the app's auto-orbit default
TRUESCALE_DEG_PER_S = ORBIT_DEG_PER_S
DISK_M_PER_S = 1.0           # continuous disks (app default): Interstellar 3D, the free-fly disk
PARTICLE_DISK_M_PER_S = 2.0  # the particle ring and the particle disk
STREAM_M_PER_S = 40.0        # the app's debris default: the tidal stream needs ~1600 M to fall, loop and cross itself
GRMHD_M_PER_S = 2.0
LT_M_PER_S = 240.0           # the tilted run only: at 2 M per second its precession (0.025 deg/M) cannot be seen
DUMP_M = 20.0                # M between two snapshots of run_d (SANE) and run_tilt15
SANE_FIRST_DUMP = 300
LT_FIRST_DUMP = 120
WH_TAU_PER_S = 1.0           # proper time per second (app default)
DEBRIS_PHI0 = (0.0, 120.0)   # camera azimuth at the start: ring, stream (debris_clip.CLIPS)
# free fly (--fly "dur:fwd,right,up,yaw,pitch,roll;..."): the same approach as the normal version at half the speed (6 s), then a circle at about
# 1 degree per second (the normal circle controls -0.1, 1, 0.1 turned about 34 degrees per second)
FLY_PATH = "6:0.225,0,0.02,0,0,0;22:-0.0027,0.0292,0.0026,0,0,0"


def debris(clip, s):
    """(camera azimuth in degrees, coordinate time in M) of the ring (clip 0) or the tidal stream (clip 1)"""
    rate = PARTICLE_DISK_M_PER_S if clip == 0 else STREAM_M_PER_S
    return DEBRIS_PHI0[clip] + ORBIT_DEG_PER_S * s, rate * s


def debdisk_time(s):
    return PARTICLE_DISK_M_PER_S * s


def fly_disk_time(s):
    return DISK_M_PER_S * s


def interstellar(s, dur):
    """(phi, theta, distance, disk time); the tilt and the distance dip of the normal version, spread over the clip"""
    x = s / dur
    theta = 83.0 - 5.0 * (0.5 - 0.5 * math.cos(math.pi * min(1.0, x)))
    dist = 48.0 - 5.0 * math.sin(math.pi * min(1.0, x))
    return ORBIT_DEG_PER_S * s, theta, dist, DISK_M_PER_S * s


def _dump(first, rate, s):
    u = first + rate * s / DUMP_M
    i0 = int(u + 1e-9)
    return i0, max(0.0, u - i0)


def sane_dump(s):
    """(snapshot, fraction towards the next one) of the SANE run"""
    return _dump(SANE_FIRST_DUMP, GRMHD_M_PER_S, s)


def lt_dump(s):
    """(snapshot, fraction towards the next one) of the tilted run"""
    return _dump(LT_FIRST_DUMP, LT_M_PER_S, s)


def wh_tau(s):
    return WH_TAU_PER_S * s
