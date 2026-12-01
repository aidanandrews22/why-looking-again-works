#!/usr/bin/env bash
# Study 3 Part A runner on the locked plan: mechanism_pa.sh <command> [flags]. No GPU in this process.
cd /home/aidansa/Research/vlm-reasoning/aidan_vision
O=/home/aidansa/Research/vlm-reasoning/output
cmd=$1; shift
[ "$cmd" = analyze ] || $O/code_snapshot.sh $O/mechanism_run_20261111/code_snapshots "${cmd}_$(date -u +%Y%m%dT%H%M%SZ)" >> $O/mechanism_run_20261111/code_snapshots/index.log 2>&1  # code provenance (research-a2, 2026-11-11)
CUDA_VISIBLE_DEVICES= exec env -u PYTHONPATH /home/aidansa/.conda/envs/argus/bin/python -m aidan_vision.benchmarks.mechanism_audit "$cmd" \
  --lock-dir $O/mechanism_lock_20261111 \
  --lock-digest 22ba6bf93f19484cddee858b29d30d48dac0696e73e773a90c2f379063664692 \
  --output-dir $O/mechanism_run_20261111 "$@"
