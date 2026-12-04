#!/bin/bash
# video 2, slow version (speeds in slowmotion.py, durations in segments_v5_slow.py): renders every segment at 4K (resumable), then assembles the
# HDR10 video; log in WORK/full.log. assemble.py needs Pillow (see run_video2.sh). GPU: do not run in parallel with another render. ~13 h on an RTX 5080.
cd "$(dirname "$0")"
export BHS_SEGMENTS=segments_v5_slow BHS_CAMERA=camera_v4
W=${1:-${BHS_DATA:-$(cd "$(dirname "$0")/../../.." && pwd)/data}/video2_slow}
mkdir -p "$W"
{ python3 render.py --slow --hdr --workdir "$W" && uv run --with pillow python assemble.py --hdr --workdir "$W"; echo "rc=$? $(date)"; } > "$W/full.log" 2>&1
