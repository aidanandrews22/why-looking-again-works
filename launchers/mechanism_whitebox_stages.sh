#!/usr/bin/env bash
# Study 3 Part B end to end on GPU 1: smoke -> gate -> calibration -> select -> evaluation, per budget. Resumable.
O=/home/aidansa/Research/vlm-reasoning/output
R=$O/mechanism_whitebox_run_20261111
export WHITEBOX_DIGEST=81e25188899108ee384d81daf1c54c97ef46ad8f999d75aa032c2f9616da56ab
mkdir -p $R/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $R/logs/stages.log; }
step() { log "$* start"; $O/mechanism_whitebox.sh "$@" >> $R/logs/$1.log 2>&1; local status=$?; log "$* exit $status"; return $status; }
step run --phase smoke && step gate || exit 1
for b in low high; do
  step run --phase calibration --budget $b || exit 1
  [ -f $R/selection_$b.json ] || step select --budget $b || exit 1
  step run --phase evaluation --budget $b || exit 1
done
log "part B done; GPU 1 free"
