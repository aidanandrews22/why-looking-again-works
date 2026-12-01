#!/usr/bin/env bash
# Part (a′) feasibility gate on GPU 1: serve Qwen3.8 (Study 2 snapshot, 32,768 context), run the smoke item, sample peak VRAM.
O=/home/aidansa/Research/vlm-reasoning/output
R=$O/study2b_run_20261111
mkdir -p $R/a2/request_audit $R/logs
cd /home/aidansa/Research/vlm-reasoning/aidan_vision
CUDA_VISIBLE_DEVICES=1 QWEN_MAX_SEQ_LEN=32768 env -u PYTHONPATH /home/aidansa/.conda/envs/qwen38/bin/python qwen_server.py --port 1235 --audit-dir $R/a2/request_audit >> $R/logs/a2_qwen_server.log 2>&1 &
SERVER=$!
until curl -sf localhost:1235/v1/models >/dev/null; do kill -0 $SERVER 2>/dev/null || { echo "server died"; exit 1; }; sleep 5; done
echo "server up; idle VRAM: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader -i 1)"
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1 -lms 500 > $R/logs/a2_gate_vram.log &
SAMPLER=$!
STARTED=$(date +%s)
cd /home/aidansa/Research/vlm-reasoning && output/study2b_a2.sh run --part a2 --smoke >> $R/logs/a2_gate.log 2>&1
echo "smoke exit $? in $(( $(date +%s) - STARTED )) s"
kill $SAMPLER
echo "peak VRAM MiB: $(sort -n $R/logs/a2_gate_vram.log | tail -1) of $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 1)"
output/study2b_a2.sh gate --part a2
echo "server pid $SERVER left running for the main phase if the gate passed"
