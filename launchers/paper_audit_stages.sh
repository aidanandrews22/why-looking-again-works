#!/usr/bin/env bash
# Study 2 main stages on lock 1ce867fd (resumable: rerun to continue). Planner servers share GPU 0 in turn.
# Superseded for Gemma on 2026-11-08 by paper_audit_gemma_resume.sh (lock 19a510b3); do not rerun this script.
O=/home/aidansa/Research/vlm-reasoning/output
R=$O/paper_audit_run_20261105
A=/home/aidansa/Research/vlm-reasoning/aidan_vision
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $R/logs/stages.log; }
serve() {  # serve <window> <port> <command>
  tmux kill-window -t vlm-paper:qwen38-server 2>/dev/null; tmux kill-window -t vlm-paper:gemma-server 2>/dev/null
  until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)" -lt 1000 ]; do sleep 2; done
  tmux new-window -d -t vlm-paper -n "$1" -c $A "$3"
  until curl -sf localhost:$2/v1/models >/dev/null; do sleep 5; done
}
log "qwen38 main start"
curl -sf localhost:1235/v1/models >/dev/null || serve qwen38-server 1235 "CUDA_VISIBLE_DEVICES=0 QWEN_MAX_SEQ_LEN=32768 env -u PYTHONPATH /home/aidansa/.conda/envs/qwen38/bin/python qwen_server.py --port 1235 --audit-dir $R/request_audit 2>&1 | tee -a $R/logs/qwen38_server.log"
$O/paper_audit_pa.sh run --planner qwen38 >> $R/logs/main_qwen38.log 2>&1; log "qwen38 main exit $?"
$O/paper_audit_pa.sh run --grounder-alone >> $R/logs/main_grounder_alone.log 2>&1; log "grounder_alone exit $?"
serve gemma-server 1234 "CUDA_VISIBLE_DEVICES=0 GEMMA_MAX_SEQ_LEN=16384 TORCH_CUDA_ARCH_LIST=12.0 env -u PYTHONPATH /home/aidansa/.conda/envs/gemma/bin/python gemma_server.py --port 1234 --audit-dir $R/request_audit 2>&1 | tee -a $R/logs/gemma_server.log"
log "gemma main start"
$O/paper_audit_pa.sh run --planner gemma >> $R/logs/main_gemma.log 2>&1; log "gemma main exit $?"
