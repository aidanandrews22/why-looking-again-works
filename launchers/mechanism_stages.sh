#!/usr/bin/env bash
# Study 3 Part A GPU arms on GPU 0, one server at a time: mechanism_stages.sh smoke|main [arms...] (resumable: rerun to continue).
# Luna runs separately (mechanism_luna.sh). GPU 1 is not used.
O=/home/aidansa/Research/vlm-reasoning/output
R=$O/mechanism_run_20261111
A=/home/aidansa/Research/vlm-reasoning/aidan_vision
G=/home/aidansa/.conda/envs/gemma/bin/python
HUB=$O/models/gemma1120_hub
GEMMA="CUDA_VISIBLE_DEVICES=0 GEMMA_MAX_SEQ_LEN=16384 TORCH_CUDA_ARCH_LIST=12.0 env -u PYTHONPATH $G gemma_server.py"
QWEN="CUDA_VISIBLE_DEVICES=0 QWEN_MAX_SEQ_LEN=32768 env -u PYTHONPATH /home/aidansa/.conda/envs/qwen38/bin/python qwen_server.py"
mkdir -p $R/logs $R/server_preflight
cd $A  # gemma_server.py and the preflight import aidan_vision from here
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $R/logs/stages.log; }
stop_servers() {
  for w in gemma-server gemma1120-server qwen38-server; do tmux kill-window -t vlm-paper:$w 2>/dev/null; done
  until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)" -lt 1000 ]; do sleep 2; done
}
serve() {  # serve <window> <port> <command>
  stop_servers
  tmux new-window -d -t vlm-paper -n "$1" -c $A "$3"
  until curl -sf localhost:$2/v1/models >/dev/null; do sleep 5; done
}
preflight() {  # preflight <arm> [hf hub cache]: the soft-token budget gemma_server.py will load
  env ${2:+HF_HUB_CACHE=$2} CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 env -u PYTHONPATH $G -c "
import json
from huggingface_hub import snapshot_download
from exllamav3 import Config
from aidan_vision.model_lock import AGENT_REPOSITORY, AGENT_REVISION
d = snapshot_download(AGENT_REPOSITORY, revision=AGENT_REVISION, local_files_only=True)
print(json.dumps({'model_dir': d, 'max_soft_tokens': Config.from_directory(d).vision_pp.max_soft_tokens}))" > $R/server_preflight/$1.json
}
arm() {  # arm <name> <phase> [--smoke]
  case $1 in
    gemma) preflight gemma; serve gemma-server 1234 "$GEMMA --port 1234 --audit-dir $R/request_audit 2>&1 | tee -a $R/logs/gemma_server.log" ;;
    gemma1120) preflight gemma1120 $HUB; serve gemma1120-server 1236 "HF_HUB_CACHE=$HUB $GEMMA --port 1236 --audit-dir $R/request_audit 2>&1 | tee -a $R/logs/gemma1120_server.log" ;;
    qwen38) serve qwen38-server 1235 "$QWEN --port 1235 --audit-dir $R/request_audit 2>&1 | tee -a $R/logs/qwen38_server.log" ;;
  esac
  log "$1 $2 start"
  $O/mechanism_pa.sh run --arm $1 $3 >> $R/logs/$2_$1.log 2>&1; log "$1 $2 exit $?"
}
phase=$1; shift; arms=${*:-gemma gemma1120 qwen38}
for a in $arms; do arm $a $phase $([ $phase = smoke ] && echo --smoke); done
stop_servers
log "gpu arms $phase done; GPU 0 free"
