#!/usr/bin/env bash
# Luna main on lock 1ce867fd (resumable: rerun to continue). Planner is the API; grounding uses GPU 1,
# which the Gemma stage also grounds on, so each grounder pass waits for GPU 1 to be free.
# Superseded after the qwen25 pass by paper_audit_luna_qwen3vl.sh (2026-11-10); do not rerun.
O=/home/aidansa/Research/vlm-reasoning/output
R=$O/paper_audit_run_20261105
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $R/logs/stages.log; }
gpu1_free() { [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1)" -lt 1000 ]; }
luna() { cd $O/.. && infisical run --env=dev -- $O/paper_audit_pa.sh run --planner luna --grounder $1 >> $R/logs/main_luna.log 2>&1; log "luna main ($1) exit $?"; }
until [ "$(ls $R/main/gemma/localization | wc -l)" -ge 1181 ] && gpu1_free; do sleep 60; done
log "luna main (qwen25) start"
luna qwen25
until grep -q "gemma main exit" $R/logs/stages.log && gpu1_free; do sleep 60; done
log "luna main (qwen3vl) start"
luna qwen3vl
