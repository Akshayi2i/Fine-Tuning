#!/usr/bin/env bash
# Speed test: 30 timed steps per run on corpus v0.5 (tenant vmsmoke3), one lever added at a time.
# A lever is kept only if the median step falls by more than the kept run's p90-median spread
# and peak memory stays under 90% of the card (configs/training/unified.yaml:157-166).
set -o pipefail
cd /workspace/Fine-Tuning || exit 1
PY=/workspace/venv/bin/python
CFG=configs/training/unified.yaml
OUT=/workspace/bench-20261213; mkdir -p $OUT
[ "${FIDEON_STORAGE:-}" = local ] || { echo "REFUSED: FIDEON_STORAGE is not local"; exit 1; }
[ -z "$(git status --porcelain)" ] || { echo "REFUSED: repo not clean"; exit 1; }
trap 'git checkout -- $CFG; echo "config restored"' EXIT
setkey() { sed -i -E "s/^(  $1:) .*/\1 $2/" $CFG; grep -E "^  $1:" $CFG; }
run() {  # name
  echo "=== run $1 $(date -u +%H:%M:%S) UTC"; git diff --stat -- $CFG
  FIDEON_DETACHED=1 $PY -m training.train --corpus v0.5 --out-version bench-$1 --tenant vmsmoke3 --benchmark-steps 30 \
     > $OUT/$1.log 2>&1; echo "exit $? $(date -u +%H:%M:%S) UTC"
  f=$(ls -t /workspace/staging/benchmarks/*/bench-$1/benchmark.json 2>/dev/null | head -1)
  [ -n "$f" ] && cp "$f" $OUT/$1.json && $PY -c "import json;d=json.load(open('$OUT/$1.json'));print('RESULT $1', d['step_seconds'], 'peak', d['peak_memory_gib'], 'gpu', d['gpu_memory_gib'], d['levers'])"
}
keep() {  # candidate kept  -> prints yes/no
  $PY - "$OUT/$1.json" "$OUT/$2.json" <<'PY'
import json, sys
try:
    c, k = (json.load(open(p)) for p in sys.argv[1:3])
except Exception as e:
    print('no'); sys.exit()
cm, km, kp = c['step_seconds']['median'], k['step_seconds']['median'], k['step_seconds']['p90']
cap = 0.9 * (c.get('gpu_memory_gib') or 140)
ok = cm is not None and km is not None and cm < km - max(0.0, kp - km) and (c['peak_memory_gib'] or 0) < cap
print('yes' if ok else 'no')
PY
}
run r1-baseline; best=r1-baseline
setkey vit_gradient_checkpointing false; run r2-vit-off
[ "$(keep r2-vit-off $best)" = yes ] && best=r2-vit-off || setkey vit_gradient_checkpointing null
echo "kept so far: $best"
setkey per_device_train_batch_size 2; run r3-batch2
[ "$(keep r3-batch2 $best)" = yes ] && best=r3-batch2 || setkey per_device_train_batch_size 1
echo "kept so far: $best"
setkey dataloader_num_workers 4; run r4-workers4
if [ "$(keep r4-workers4 $best)" = yes ]; then best=r4-workers4
  setkey dataloader_num_workers 8; run r5-workers8
  [ "$(keep r5-workers8 $best)" = yes ] && best=r5-workers8
else
  setkey dataloader_num_workers 8; run r5-workers8
  [ "$(keep r5-workers8 $best)" = yes ] && best=r5-workers8
fi
echo "BENCH DONE best=$best $(date -u +%H:%M:%S) UTC"
