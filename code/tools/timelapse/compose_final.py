#!/usr/bin/env python3
"""Work folder of the final cut: hard links to the frames of the normal and slow versions (no copies, the originals are never written).

  compose_final.py [DATA]        DATA holds video2/full, video2_slow/full; writes DATA/video2_final/full/<clip>/
Each clip folder gets its own captions and caches when assembled. A clip without enough frames stops everything.
"""
import os
import pathlib
import shutil
import sys

import segments_v5_final as F

SOURCES = {"normal": "video2/full", "slow": "video2_slow/full"}


def clip_frames(src, need):
    """the first `need` frames of a clip: the renderer numbers from 0, the title cards made by ffmpeg from 1; any gap stops everything"""
    first = 0 if (src / "frame_00000.png").exists() else 1
    frames = [src / f"frame_{k:05d}.png" for k in range(first, first + need)]
    missing = [f for f in frames if not f.exists()]
    if missing:
        sys.exit(f"{src}: {len(missing)} of {need} frames missing (first: {missing[0].name})")
    return frames


def main():
    data = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[3] / "data")
    for seg in F.SEGMENTS:
        src = data / SOURCES[F.SOURCE[seg.id]] / seg.id
        dst = data / "video2_final" / "full" / seg.id
        need = F.frames_needed(seg.id)
        frames = clip_frames(src, need)
        shutil.rmtree(dst, ignore_errors=True)  # only links and caches live here
        dst.mkdir(parents=True)
        for f in frames:
            os.link(f, dst / f.name)
        if (src / "meta.json").exists():
            shutil.copy(src / "meta.json", dst / "meta.json")
        print(f"{seg.id}: {need} frames from {SOURCES[F.SOURCE[seg.id]]}")


if __name__ == "__main__":
    main()
