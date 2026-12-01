#!/usr/bin/env bash
# Study 3 Part A dry lock (CPU only): geometry, evidence images and hashes. No model access.
O=/home/aidansa/Research/vlm-reasoning/output
cd /home/aidansa/Research/vlm-reasoning/aidan_vision
CUDA_VISIBLE_DEVICES= env -u PYTHONPATH /home/aidansa/.conda/envs/argus/bin/python -m aidan_vision.benchmarks.mechanism_audit lock \
  --study2-lock-dir $O/paper_audit_lock_20261108 \
  --study2-lock-digest 19a510b3516fde5e7f3971f8ca2dab84570ce36d9e6208d735a8a1dccc0115f0 \
  --study2-run-root $O/paper_audit_run_20261105 \
  --arms $O/mechanism_arms.json \
  --prereg /home/aidansa/Research/vlm-reasoning/TEMP-context-visual-reasoning-prereg/pre-registration-mechanism.md \
  --output-dir $O/mechanism_lock_20261111 2>&1 | tee $O/mechanism_lock_20261111.log
