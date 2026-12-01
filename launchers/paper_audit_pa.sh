#!/usr/bin/env bash
# Study 2 runner on the locked plan: paper_audit_pa.sh <command> [flags]. Grounders use GPU 1.
cd /home/aidansa/Research/vlm-reasoning/aidan_vision
O=/home/aidansa/Research/vlm-reasoning/output
cmd=$1; shift
CUDA_VISIBLE_DEVICES=1 exec env -u PYTHONPATH /home/aidansa/.conda/envs/argus/bin/python -m aidan_vision.benchmarks.paper_audit "$cmd" \
  --lock-dir $O/paper_audit_lock_20261108 \
  --lock-digest 19a510b3516fde5e7f3971f8ca2dab84570ce36d9e6208d735a8a1dccc0115f0 \
  --output-dir $O/paper_audit_run_20261105 "$@"
