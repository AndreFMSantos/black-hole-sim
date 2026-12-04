#!/usr/bin/env python3
"""Render a 1080p@30fps H.264 showcase video demonstrating all RTX 5080 hardware-acceleration
evolutions in v4_0-metric-api (Priorities #1-#8 & UI/CLI integrations).

Usage:
  python3 code/tools/timelapse/rtx5080_showcase.py [--draft] [--workers 4] [--out FILE]
"""
import argparse
import os
import pathlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = pathlib.Path(__file__).resolve().parents[3]
DATA = pathlib.Path(os.environ.get("BHS_DATA", ROOT / "data"))
BIN = ROOT / "code" / "build" / "apps" / "v4_0-metric-api" / "v4_0-metric-api"
SKY2 = ROOT / "assets" / "sky" / "wise" / "wise_8k.exr"
GRMHD_BGM = ROOT / "data" / "bgm" / "SANE_own_a+0.94_t8000.bgm"
FONT = "/usr/share/fonts/noto/NotoSans-Regular.ttf"
FPS = 30


def build_segments(draft: bool):
    def s(n):
        return max(1, n // 2) if draft else n

    def lerp(a, b, x):
        return a + (b - a) * x

    def seg_01(x):
        return [
            "--prec", "df64-mixed", "--wavefront", "--tol", "1e-8", "--samples", str(s(4)),
            "--a", "0.998", "--theta", "84", "--dist", "40", "--cinematic",
            "--fov", f"{lerp(32.0, 7.0, x):.4f}", "--phi", f"{lerp(0.0, 45.0, x):.4f}",
        ]

    def seg_02(x):
        cmd = [
            "--prec", "float", "--samples", str(s(4)), "--wormhole", "interstellar",
            "--theta", "90", "--phi", "0", "--fov", "70",
            "--exposure", "2", "--sky-exposure", "3",
            "--wh-orbit", "12,-0.6,0.04,10", "--wh-tau", f"{lerp(0.0, 25.0, x):.4f}",
        ]
        if SKY2.exists():
            cmd += ["--sky2", str(SKY2)]
        return cmd

    def seg_03(x):
        return [
            "--preset", "cinematic2", "--prec", "float", "--adaptive", "--samples", str(s(16)),
            "--theta", f"{lerp(76.0, 84.0, x):.4f}", "--phi", f"{lerp(0.0, 60.0, x):.4f}",
            "--time", f"{lerp(0.0, 80.0, x):.4f}",
        ]

    def seg_04(x):
        return [
            "--disk-model", "debris", "--debris", "cluster", "--debris-n", "4000",
            "--debris-r", "12,50", "--debris-gridless", "--debris-radius", "0.14",
            "--debris-gain", "2.5e-4", "--sph-range", "-6,-1", "--a", "0.9375",
            "--theta", "70", "--dist", "120", "--fov", "40", "--prec", "float",
            "--adaptive", "--samples", str(s(6)), "--nosky",
            "--debris-time", f"{lerp(0.0, 1200.0, x):.3f}", "--phi", f"{lerp(0.0, 45.0, x):.4f}",
        ]

    def seg_05(x):
        return [
            "--disk-model", "debris", "--debris", "stream", "--debris-n", "25000",
            "--debris-stream", "10,60,200", "--debris-gridless", "--debris-radius", "0.18",
            "--debris-gain", "1.8e-3", "--sph-range", "-6,-1", "--a", "0.9",
            "--theta", "50", "--dist", "280", "--fov", "45", "--prec", "float",
            "--adaptive", "--samples", str(s(6)), "--nosky",
            "--debris-time", f"{lerp(800.0, 5600.0, x):.3f}", "--phi", f"{lerp(120.0, 175.0, x):.4f}",
        ]

    def seg_06(x):
        return [
            "--disk-model", "grmhd", "--grmhd", str(GRMHD_BGM), "--nosky",
            "--electrons", "rhigh", "--rhigh", "20", "--emission", "dexter",
            "--theta-e-min", "0", "--grmhd-sigma-cut", "1", "--grmhd-rcap", "60",
            "--mbh", "4.3e6", "--munit", "1.43335e20", "--fov", "16", "--dist", "100",
            "--prec", "float", "--adaptive", "--samples", str(s(8)),
            "--theta", f"{lerp(25.0, 75.0, x):.4f}", "--phi", f"{lerp(0.0, 90.0, x):.4f}",
        ]

    return [
        ("01_df64_wavefront", 4,
         "RTX 5080 · Priority #1 & #3: df64-mixed EFT + Split-Phase Wavefront (48-bit mantissa on FP32 FMA, 10x vs FP64)",
         seg_01),
        ("02_wormhole_tmu", 4,
         "RTX 5080 · Priority #2: Curvature-Certified TMU Wormhole LUT (283 fps at 1080p, 7.94x speedup)",
         seg_02),
        ("03_adaptive_cinematic", 4,
         "RTX 5080 · Priority #4: Adaptive 2x2 Quad Refinement (16 spp caustic quality, 3.3x speedup, PSNR > 51 dB)",
         seg_03),
        ("04_debris_gridless_cluster", 4,
         "RTX 5080 · Priority #6 Evolution: Gridless 3D Star Cluster (sharp individual stars & lensed rings, L2-pinned CSR)",
         seg_04),
        ("05_debris_gridless_stream", 4,
         "RTX 5080 · Gridless Tidal Stream: Exact Per-Particle Covariant 4-Velocity Doppler at Stream Crossings",
         seg_05),
        ("06_grmhd_adaptive", 4,
         "RTX 5080 · Own AthenaK SANE GRMHD (a = 0.9375, 230 GHz) with Adaptive 2x2 Multi-Sample Ray Tracing",
         seg_06),
    ]


def render_frame(args):
    W, H, out_png, extra = args
    if out_png.exists():
        return
    cmd = [str(BIN), "--nohud", "--runs", "1", "--w", str(W), "--h", str(H), "--shot", str(out_png)] + extra
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Failed {out_png}: {r.stdout[-400:]}{r.stderr[-400:]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--w", type=int, default=3840)
    ap.add_argument("--h", type=int, default=2160)
    ap.add_argument("--hdr", action="store_true", help="Encode 10-bit H.265 HDR10 (BT.2020 / SMPTE 2084 PQ)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--workdir", default=str(DATA / "rtx5080_showcase"))
    ap.add_argument("--out", default="")
    ap.add_argument("--only", default="", help="Comma-separated segment prefixes to render/assemble")
    a = ap.parse_args()

    if not BIN.exists():
        sys.exit(f"Binary not found: {BIN}")
    if not GRMHD_BGM.exists():
        sys.exit(f"GRMHD snapshot not found: {GRMHD_BGM}")

    W, H = (a.w // 4, a.h // 4) if a.draft else (a.w, a.h)
    work = pathlib.Path(a.workdir) / ("draft" if a.draft else f"{W}x{H}")
    work.mkdir(parents=True, exist_ok=True)
    segs = build_segments(a.draft)
    if a.only:
        prefixes = [p.strip() for p in a.only.split(",") if p.strip()]
        segs = [sg for sg in segs if any(sg[0].startswith(p) for p in prefixes)]

    vids = []
    for name, secs, caption, fn in segs:
        seg_dir = work / name
        seg_dir.mkdir(parents=True, exist_ok=True)
        n = secs * FPS
        tasks = []
        for k in range(n):
            x = k / max(1, n - 1)
            f = seg_dir / f"frame_{k:05d}.png"
            if not f.exists():
                tasks.append((W, H, f, fn(x)))
        if tasks:
            print(f"[{name}] rendering {len(tasks)}/{n} frames ({W}x{H}, {a.workers} workers)...", flush=True)
            with ThreadPoolExecutor(max_workers=a.workers) as pool:
                futs = [pool.submit(render_frame, t) for t in tasks]
                done = 0
                for fut in as_completed(futs):
                    fut.result()
                    done += 1
                    if done % 30 == 0 or done == len(tasks):
                        print(f"  [{name}] {done}/{len(tasks)} frames", flush=True)
        else:
            print(f"[{name}] all {n} frames cached.", flush=True)

        mp4 = work / (f"{name}_hdr.mp4" if a.hdr else f"{name}.mp4")
        cap = seg_dir / "caption.txt"
        cap.write_text(caption)
        fs = max(14, H // 36)
        if a.hdr:
            fc = "0x949494"
            pre = "zscale=rin=full:min=gbr:tin=bt470m:pin=bt709:r=tv:m=2020_ncl:t=smpte2084:p=bt2020:npl=203,format=yuv444p10le,"
            vf = (
                f"{pre}drawtext=fontfile={FONT}:textfile={cap}:expansion=none:"
                f"fontcolor={fc}:fontsize={fs}:x={H // 25}:y=h-{H // 12}:"
                f"box=1:boxcolor=black@0.5:boxborderw={H // 90},format=yuv420p10le"
            )
            x265p = (
                "pools=8:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:range=limited:"
                "hdr10=1:hdr10-opt=1:repeat-headers=1:"
                "master-display=G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,50):max-cll=1500,35"
            )
            enc = [
                "-c:v", "libx265", "-preset", "medium" if a.draft else "slow",
                "-crf", "20" if a.draft else "14", "-pix_fmt", "yuv420p10le",
                "-x265-params", x265p, "-tag:v", "hvc1",
                "-colorspace", "bt2020nc", "-color_primaries", "bt2020",
                "-color_trc", "smpte2084", "-color_range", "tv",
            ]
        else:
            vf = (
                f"drawtext=fontfile={FONT}:textfile={cap}:expansion=none:"
                f"fontcolor=white:fontsize={fs}:x={H // 25}:y=h-{H // 12}:"
                f"box=1:boxcolor=black@0.5:boxborderw={H // 90},format=yuv420p"
            )
            enc = ["-c:v", "libx264", "-crf", "16", "-preset", "slow"]
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS),
             "-i", str(seg_dir / "frame_%05d.png"), "-vf", vf, *enc, str(mp4)],
            check=True,
        )
        vids.append(mp4)
        print(f"[{name}] encoded -> {mp4}", flush=True)

    default_name = ("rtx5080_showcase_4k_hdr.mp4" if (W >= 3840 and a.hdr)
                    else "rtx5080_showcase_hdr.mp4" if a.hdr
                    else "rtx5080_showcase_draft.mp4" if a.draft
                    else "rtx5080_showcase.mp4")
    out_mp4 = pathlib.Path(a.out) if a.out else pathlib.Path(a.workdir) / default_name
    lst = work / ("concat_hdr.txt" if a.hdr else "concat.txt")
    lst.write_text("".join(f"file '{v.resolve()}'\n" for v in vids))
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(out_mp4)],
        check=True,
    )
    print(f"SHOWCASE READY: {out_mp4}", flush=True)


if __name__ == "__main__":
    main()
