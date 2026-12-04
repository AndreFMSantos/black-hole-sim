#!/usr/bin/env python3
"""Standalone clip of the debris model (level A): a ring of test particles turning around the hole, then a tidal stream falling in.

  debris_clip.py [--draft] [--w 1920 --h 1080] [--workdir DIR] [--out FILE]

One v4_0 process per frame (the cloud is rebuilt and advanced to the frame's coordinate time, ~2 s at 1080p), frames in WORKDIR/{ring,stream}/, resumable;
then ffmpeg (H.264, with a caption). The clips are standalone: they are not part of segments_v4 (the finished video v4); a future video can append them as segments of tool "view".
"""
import argparse
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
DATA = pathlib.Path(os.environ.get("BHS_DATA", ROOT / "data"))
BIN = ROOT / "code" / "build" / "apps" / "v4_0-metric-api" / "v4_0-metric-api"
FPS = 30
CLIPS = [
    # name, seconds, caption, t0, t1 (coordinate time in M), camera phi0 -> phi1, extra args
    ("ring", 8, "v4.0 · Debris: a ring of 60 000 test particles on exact Kerr geodesics (a = 0.9375)", 0.0, 1200.0, 0.0, 50.0,
     ["--a", "0.9375", "--theta", "62", "--dist", "60", "--fov", "40", "--disk-model", "debris", "--nosky", "--debris", "ring", "--debris-n", "60000", "--debris-r", "8,20", "--debris-incl", "2", "--debris-gain", "1e-4", "--sph-range", "-5,1"]),
    ("stream", 10, "v4.0 · Debris: a tidal stream falls in, precesses and spreads (gravity only, no gas)", 0.0, 6000.0, 120.0, 175.0,
     ["--a", "0.9", "--theta", "50", "--dist", "300", "--fov", "45", "--disk-model", "debris", "--nosky", "--debris", "stream", "--debris-n", "40000", "--debris-stream", "10,60,200", "--debris-gain", "2.25e-3", "--sph-range", "-6,-1"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--w", type=int, default=1920)
    ap.add_argument("--h", type=int, default=1080)
    ap.add_argument("--workdir", default=str(DATA / "debris_clip"))
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    W, H = (a.w // 4, a.h // 4) if a.draft else (a.w, a.h)
    work = pathlib.Path(a.workdir) / ("draft" if a.draft else "full")
    vids = []
    for name, secs, caption, t0, t1, p0, p1, extra in CLIPS:
        d = work / name
        d.mkdir(parents=True, exist_ok=True)
        n = secs * FPS
        for k in range(n):
            f = d / f"frame_{k:05d}.png"
            if f.exists():
                continue
            x = k / max(1, n - 1)
            cmd = [str(BIN), "--nohud", "--runs", "1", "--w", str(W), "--h", str(H), "--prec", "float", "--samples", "2" if a.draft else "6", "--phi", f"{p0 + (p1 - p0) * x:.4f}",
                   "--debris-time", f"{t0 + (t1 - t0) * x:.3f}", "--debris-grid", "192,64,512", "--shot", str(f)] + extra
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                sys.exit(f"frame {k} of {name} failed:\n{r.stdout[-500:]}{r.stderr[-500:]}")
        mp4 = work / f"{name}.mp4"
        cap = d / "caption.txt"
        cap.write_text(caption)
        fs = max(14, H // 30)
        vf = f"drawtext=fontfile=/usr/share/fonts/noto/NotoSans-Regular.ttf:textfile={cap}:expansion=none:fontcolor=white:fontsize={fs}:x={H // 25}:y=h-{H // 12}:box=1:boxcolor=black@0.45:boxborderw={H // 80},format=yuv420p"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(d / "frame_%05d.png"), "-vf", vf, "-c:v", "libx264", "-crf", "16", "-preset", "slow", str(mp4)], check=True)
        vids.append(mp4)
        print(name, "ok", mp4, flush=True)
    out = pathlib.Path(a.out) if a.out else work / "debris_clip.mp4"
    lst = work / "list.txt"
    lst.write_text("".join(f"file '{v}'\n" for v in vids))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(out)], check=True)
    print("ready", out)


if __name__ == "__main__":
    main()
