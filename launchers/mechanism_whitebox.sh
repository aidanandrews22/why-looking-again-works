#!/usr/bin/env bash
# Study 3 Part B (white box): mechanism_whitebox.sh lock | <run|gate|select|analyze> [flags]. GPU 1 (research-a2's queue).
cd /home/aidansa/Research/vlm-reasoning/aidan_vision
O=/home/aidansa/Research/vlm-reasoning/output
L=$O/mechanism_whitebox_lock_20261111
R=$O/mechanism_whitebox_run_20261111
P=/home/aidansa/Research/vlm-reasoning/TEMP-context-visual-reasoning-prereg
PY="env -u PYTHONPATH HF_HUB_OFFLINE=1 /home/aidansa/.conda/envs/argus/bin/python -m aidan_vision.benchmarks.mechanism_whitebox"
cmd=$1; shift
mkdir -p $R/code_snapshots
[ "$cmd" = analyze ] || $O/code_snapshot.sh $R/code_snapshots "${cmd}_$(date -u +%Y%m%dT%H%M%SZ)" >> $R/code_snapshots/index.log 2>&1  # code provenance (research-a2, 2026-11-11)
if [ "$cmd" = lock ]; then
  CUDA_VISIBLE_DEVICES= exec $PY lock --output-dir $L \
    --study2-lock-dir $O/paper_audit_lock_20261108 \
    --study2-lock-digest 19a510b3516fde5e7f3971f8ca2dab84570ce36d9e6208d735a8a1dccc0115f0 \
    --study1-manifest $O/frozen_replay_dry_20261025/manifest.json \
    --vstar-root /home/aidansa/.cache/huggingface/hub/datasets--craigwu--vstar_bench/snapshots/d9ae62c903da0c98336e85c5ee89cd863b04b4da \
    --prereg $P/pre-registration-mechanism.md --prereg $P/pre-registration-mechanism-partB.md
fi
CUDA_VISIBLE_DEVICES=1 exec $PY "$cmd" --lock-dir $L --lock-digest "${WHITEBOX_DIGEST:?set WHITEBOX_DIGEST to the lock digest}" --output-dir $R "$@"
