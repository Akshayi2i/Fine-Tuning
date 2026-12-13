#!/usr/bin/env bash
# Speed test part 2 (stacking): workers 4 kept; then + vit off; then + batch 2 / accum 4. Config restored on exit.
set -o pipefail
cd /workspace/Fine-Tuning || exit 1
PY=/workspace/venv/bin/python
CFG=configs/training/unified.yaml
OUT=/workspace/bench-20261213; mkdir -p $OUT
[ "${FIDEON_STORAGE:-}" = local ] || { echo "REFUSED: FIDEON_STORAGE is not local"; exit 1; }
[ -z "$(git status --porcelain)" ] || { echo "REFUSED: repo not clean"; exit 1; }
trap 'git checkout -- $CFG; echo "config restored"' EXIT
setkey() { sed -i -E "s/^(  $1:) .*/\1 $2/" $CFG; grep -E "^  $1:" $CFG; }
run() {
  echo "=== run $1 $(date -u +%H:%M:%S) UTC"; git diff -U0 -- $CFG | grep '^[-+] ' 
  FIDEON_DETACHED=1 $PY -m training.train --corpus v0.5 --out-version bench-$1 --tenant vmsmoke3 --benchmark-steps 30 \
     > $OUT/$1.log 2>&1; echo "exit $? $(date -u +%H:%M:%S) UTC"
}
setkey dataloader_num_workers 4
setkey vit_gradient_checkpointing false; run r6-w4-vitoff
setkey vit_gradient_checkpointing null
setkey per_device_train_batch_size 2; setkey gradient_accumulation_steps 4; run r7-w4-batch2
echo "BENCH2 DONE $(date -u +%H:%M:%S) UTC"
