#!/usr/bin/env bash
# Runs the MAD torus (default) or the SANE torus (FLUX=sane) to t = 10 000 M: MAD about 18 h, SANE about 11 h in double on an RTX 5080. Output in $BHS_DATA/athenak/run (run_sane for SANE).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
DATA=${BHS_DATA:-$HERE/../data}
SRC=${ATHENAK:-$DATA/athenak}
FLUX=${FLUX:-mad}
RUN=$DATA/athenak/run; [ "$FLUX" = sane ] && RUN=$DATA/athenak/run_sane; mkdir -p "$RUN"; cd "$RUN"
if [ "$FLUX" = sane ]; then  # stock SANE mesh (16^3 blocks), dumps every 20 M
  "$SRC/build_d/src/athena" -i "$HERE/sane_10k.athinput" -d "$RUN" 2>&1 | tee "$RUN/run.log"
else
  "$SRC/build_d/src/athena" -i "$HERE/mad_10k.athinput" meshblock/nx1=16 meshblock/nx2=16 meshblock/nx3=16 \
    time/tlim=10000 time/nlim=-1 output1/dt=10 output2/dt=50 -d "$RUN" 2>&1 | tee "$RUN/run.log"
fi
