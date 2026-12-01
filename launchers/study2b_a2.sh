#!/usr/bin/env bash
# Study 2b runner on its lock: study2b.sh <run|gate|analyze> [flags]. Part (b) grounds on GPU 1 (slot from research-a2).
cd /home/aidansa/Research/vlm-reasoning/aidan_vision
O=/home/aidansa/Research/vlm-reasoning/output
cmd=$1; shift
[ "$cmd" = analyze ] || $O/code_snapshot.sh $O/study2b_run_20261111/code_snapshots "${cmd}_$(date -u +%Y%m%dT%H%M%SZ)" >> $O/study2b_run_20261111/code_snapshots/index.log 2>&1  # code provenance (research-a2, 2026-11-11)
CUDA_VISIBLE_DEVICES=${STUDY2B_GPU:-} exec env -u PYTHONPATH SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt /home/aidansa/.conda/envs/argus/bin/python -m aidan_vision.benchmarks.study2b "$cmd" \
  --lock-dir $O/study2b_lock_20261111 \
  --lock-digest 446133aed1d414704948879a02c75445ba74201feedd404f7ce5092f3af26d73 \
  --amendment-dir $O/study2b_a2_lock_20261111 --amendment-digest 6d6676e308a7af324b3ddb6def0ba1de67d83d735a4b9cac767f65e6e3306655 \
  --output-dir $O/study2b_run_20261111 "$@"
