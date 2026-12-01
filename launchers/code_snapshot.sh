#!/usr/bin/env bash
# code_snapshot.sh <dest_dir> <label>: tarball of aidan_vision/ plus a per-file sha256 manifest; prints the tarball's sha256.
set -euo pipefail
dest=$1 label=$2
cd /home/aidansa/Research/vlm-reasoning
mkdir -p "$dest"
files=$(find aidan_vision -type f -not -path '*/__pycache__/*' -not -path '*/.pytest_cache/*' -not -path 'aidan_vision/output/*' -not -path '*/.ruff_cache/*' -not -path '*/build/*' -not -path '*.egg-info*' | LC_ALL=C sort)
tar -cf - --mtime=@0 --owner=0 --group=0 --numeric-owner $files | gzip -n > "$dest/code_snapshot_$label.tar.gz"
sha256sum $files > "$dest/code_snapshot_$label.sha256"
sha256sum "$dest/code_snapshot_$label.tar.gz"
