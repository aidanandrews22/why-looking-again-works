#!/usr/bin/env bash
# Study 3 Part A Luna arm (API only): mechanism_luna.sh smoke|main (resumable: rerun to continue).
O=/home/aidansa/Research/vlm-reasoning/output
R=$O/mechanism_run_20261111
mkdir -p $R/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $R/logs/stages.log; }
log "luna $1 start"
cd $O/.. && infisical run --env=dev -- $O/mechanism_pa.sh run --arm luna $([ $1 = smoke ] && echo --smoke) >> $R/logs/$1_luna.log 2>&1; log "luna $1 exit $?"
