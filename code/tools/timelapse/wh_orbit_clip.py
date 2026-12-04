#!/usr/bin/env python3
"""Standalone clip: free-fall paths through the wormhole (Interstellar profile), the camera looking along its velocity (aberration from the velocity).

  wh_orbit_clip.py [--draft] [--w 1920 --h 1080] [--workdir DIR] [--out FILE]

Two clips: a path with a little angular momentum that crosses the throat to the other sky, and one with more angular momentum (E^2 - 1 < L^2 / r^2 at the throat) that turns back. One v4_0 process per frame (`--wh-orbit l0,beta_l,beta_perp --wh-tau T`), resumable, then ffmpeg with a caption.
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
SKY2 = str(ROOT / "assets" / "sky" / "wise" / "wise_8k.exr")
CLIPS = [
    # name, seconds, caption, proper time 0 -> T, extra args (the path: start at l = 12 rho on the equator, velocity relative to the static observer there)
    ("cross", 14, "v4.0 · Wormhole: free fall with a little angular momentum (beta 0.6 inwards, 0.04 sideways): the path crosses the throat into the other sky", 26.0,
     ["--wh-orbit", "12,-0.6,0.04"]),
    ("bounce", 12, "v4.0 · Wormhole: a little more angular momentum (beta 0.056 sideways): no crossing, the path turns back at r = 1.19 rho", 40.0,
     ["--wh-orbit", "12,-0.6,0.056"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--w", type=int, default=1920)
    ap.add_argument("--h", type=int, default=1080)
    ap.add_argument("--workdir", default=str(DATA / "wh_orbit_clip"))
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    W, H = (a.w // 4, a.h // 4) if a.draft else (a.w, a.h)
    work = pathlib.Path(a.workdir) / ("draft" if a.draft else "full")
    vids = []
    for name, secs, caption, tau1, extra in CLIPS:
        d = work / name
        d.mkdir(parents=True, exist_ok=True)
        n = secs * FPS
        for k in range(n):
            f = d / f"frame_{k:05d}.png"
            if f.exists():
                continue
            x = k / max(1, n - 1)
            cmd = [str(BIN), "--nohud", "--runs", "1", "--w", str(W), "--h", str(H), "--prec", "float", "--samples", "2" if a.draft else "6", "--wormhole", "interstellar", "--theta", "90", "--phi", "0",
                   "--fov", "70", "--sky2", SKY2, "--exposure", "2", "--sky-exposure", "3", "--wh-tau", f"{tau1 * x:.4f}", "--shot", str(f)] + extra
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
    out = pathlib.Path(a.out) if a.out else work / "wh_orbit_clip.mp4"
    lst = work / "list.txt"
    lst.write_text("".join(f"file '{v}'\n" for v in vids))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(out)], check=True)
    print("ready", out)


if __name__ == "__main__":
    main()
