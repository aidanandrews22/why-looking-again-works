#!/usr/bin/env bash
# Luna qwen3vl pass on lock 1ce867fd (replaces the tail of paper_audit_luna.sh): also waits for a working Infisical login.
O=/home/aidansa/Research/vlm-reasoning/output
R=$O/paper_audit_run_20261105
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $R/logs/stages.log; }
gpu1_free() { [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1)" -lt 1000 ]; }
infisical_ok() { cd $O/.. && timeout 60 infisical run --env=dev -- sh -c 'test -n "$OPENAI_API_KEY"' >/dev/null 2>&1; }
until grep -q "gemma main exit" $R/logs/stages.log && gpu1_free; do sleep 60; done
infisical_ok || log "luna qwen3vl waiting: infisical login expired"
until infisical_ok; do sleep 300; done
log "luna main (qwen3vl) start"
cd $O/.. && infisical run --env=dev -- $O/paper_audit_pa.sh run --planner luna --grounder qwen3vl >> $R/logs/main_luna.log 2>&1; log "luna main (qwen3vl) exit $?"
