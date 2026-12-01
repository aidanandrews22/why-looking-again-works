#!/usr/bin/env bash
# Gemma main resumed on lock 19a510b3 (Gemma cap 90 -> 150 GPU-h, approved 2026-11-08). Resumable: rerun to continue.
O=/home/aidansa/Research/vlm-reasoning/output
R=$O/paper_audit_run_20261105
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $R/logs/stages.log; }
curl -sf localhost:1234/v1/models >/dev/null || { log "gemma server down; not resuming"; exit 1; }
log "gemma main resume (lock 19a510b3)"
$O/paper_audit_pa.sh run --planner gemma >> $R/logs/main_gemma.log 2>&1; log "gemma main exit $?"
