#!/bin/bash
# final cut of video 2 (segments_v5_final.py): links the frames of the normal and slow versions, then assembles the HDR10 video. No GPU.
cd "$(dirname "$0")"
export BHS_SEGMENTS=segments_v5_final
D=${1:-${BHS_DATA:-$(cd "$(dirname "$0")/../../.." && pwd)/data}}
mkdir -p "$D/video2_final"
{ python3 compose_final.py "$D" && uv run --with pillow python assemble.py --hdr --workdir "$D/video2_final"; echo "rc=$? $(date)"; } > "$D/video2_final/full.log" 2>&1
