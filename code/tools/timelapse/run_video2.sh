#!/bin/bash
# video 2: renders every segment at 4K (resumable), then assembles the HDR10 video; log in WORK/full.log
# assemble.py needs Pillow to measure the caption widths: without it the captions wrap too early (and nothing warns)
# GPU: do not run in parallel with another render. ~6 h on an RTX 5080.
cd "$(dirname "$0")"
export BHS_SEGMENTS=segments_v5 BHS_CAMERA=camera_v4
W=${1:-${BHS_DATA:-$(cd "$(dirname "$0")/../../.." && pwd)/data}/video2}
mkdir -p "$W"
{ python3 render.py --hdr --workdir "$W" && uv run --with pillow python assemble.py --hdr --workdir "$W"; echo "rc=$? $(date)"; } > "$W/full.log" 2>&1
