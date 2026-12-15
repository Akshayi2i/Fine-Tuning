#!/usr/bin/env bash
# A whole cycle on the pod in one command, from the documents already imported to the packaged release:
#
#   bash scripts/pod_run.sh start cycle -- bash scripts/full_cycle.sh [--after RUN]... [--built V] [--tenant T] [-- FINETUNE_OPTIONS]
#
#   e.g. bash scripts/pod_run.sh start cycle2 -- bash scripts/full_cycle.sh --after importc2 --after ocrloop -- --skip-ingest --fresh
#
#   --built V: the corpus of version V was built already, on a machine that costs less (decision 2026-12-15), and its
#              store copied here. Nothing is built: the cycle starts at training, under that version.
#
# 1. Waits for each --after run (a pod_run.sh name: the import, an OCR pass) to finish, and stops if one did not
#    exit 0 - a cycle trained on half an import is not the cycle that was asked for.
# 2. Stops the MinerU servers: training needs the GPUs. The OCR stage starts them again itself, for its length,
#    if any document is still unread.
# 3. Takes the next version and runs `finetune --version V` with the options given (the OCR stage, the corpus
#    build, training, checkpoint selection).
# 4. Freezes V's test split as the tenant's eval set when none is frozen (the gate scores the frozen set; nothing
#    in the build makes it), and copies the frozen golds' review records (the gate refuses a gold without one).
# 5. Runs `package --version V --keep-staging` (calibration, the gate on every GPU, the release, left gated).
# 6. With the stages' data on this machine's disk (FIDEON_STORAGE=local): saves the trained adapter to Azure as soon
#    as it is selected, and adapter, reports and release again at the end. That the save CAN be made is checked before
#    anything is trained. A last save that fails leaves the pod up, whatever FULL_CYCLE_STOP_POD says.
#
# It stops at the first step that fails and says how to resume from there; nothing after a failed step runs.
#   FIDEON_PYTHON     /workspace/venv/bin/python   the interpreter the steps run with
#   FIDEON_LOG_DIR    /workspace/logs              where pod_run.sh keeps each run's .exit marker
#   FULL_CYCLE_POLL_S 60                           seconds between looks at an --after run
#   FULL_CYCLE_SAVE_HOURS 120                      the Azure login must last at least this long from the start
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${FIDEON_PYTHON:-/workspace/venv/bin/python}"
LOG_DIR="${FIDEON_LOG_DIR:-/workspace/logs}"
# Already in tmux (pod_run.sh): every step runs in place, never in a tmux session of its own.
export FIDEON_DETACHED=1

after=()
tenant=""
built=""
while [ $# -gt 0 ]; do
  case "$1" in
    --after) [ $# -ge 2 ] || { echo "full_cycle: --after needs a run name" >&2; exit 2; }; after+=("$2"); shift 2 ;;
    --built) [ $# -ge 2 ] || { echo "full_cycle: --built needs a version" >&2; exit 2; }; built="$2"; shift 2 ;;
    --tenant) [ $# -ge 2 ] || { echo "full_cycle: --tenant needs a name" >&2; exit 2; }; tenant="$2"; shift 2 ;;
    --) shift; break ;;
    *) echo "full_cycle: unknown option $1 (finetune's options go after --)" >&2; exit 2 ;;
  esac
done
tenant_args=()
[ -n "$tenant" ] && tenant_args=(--tenant "$tenant")

say() { echo "$(date -u '+%Y-%m-%d %H:%M:%S') UTC full_cycle: $*"; }
# The value a short Python expression prints last (anything a library logs on stdout before it is ignored).
value() { "$PY" -c "$1" "$tenant" | tail -1; }

# A pod left running after the work ends still bills $21/h (speed/cost review finding 1). When the
# cycle finishes, stop the pod - unless told not to. FULL_CYCLE_STOP_POD:
#   success  (default) stop only on a clean finish; leave it up on failure so it can be debugged
#   always             stop whatever the outcome
#   never              never stop (run the stages piecemeal yourself)
# Best-effort: a stop that cannot run never changes the cycle's own exit code.
STOP_POD="${FULL_CYCLE_STOP_POD:-success}"
stop_pod() {
  local rc="$1"
  case "$STOP_POD" in
    never) return ;;
    success)
      if [ "$rc" != "0" ]; then
        say "ended with exit $rc: leaving the pod up to debug (FULL_CYCLE_STOP_POD=always stops anyway)"
        return
      fi ;;
  esac
  if [ -z "${RUNPOD_POD_ID:-}" ]; then
    say "would stop the pod but RUNPOD_POD_ID is not set; stop it by hand so it does not bill idle"; return
  fi
  if command -v runpodctl >/dev/null 2>&1; then
    say "stopping the pod (runpodctl stop pod $RUNPOD_POD_ID) so it does not bill idle"
    runpodctl stop pod "$RUNPOD_POD_ID" || say "runpodctl stop failed; stop the pod by hand"
  else
    say "runpodctl not found; stop the pod by hand so it does not bill idle"
  fi
}
trap 'stop_pod $?' EXIT

# 1. What must be finished first.
for name in ${after[@]+"${after[@]}"}; do
  say "waiting for '$name' to finish"
  # A line every 10 minutes: a log silent for 15 is mailed as "may be stuck" (pod_run.sh), and waiting is not stuck.
  waited=0
  until [ -f "$LOG_DIR/$name.exit" ]; do
    sleep "${FULL_CYCLE_POLL_S:-60}"
    waited=$((waited + ${FULL_CYCLE_POLL_S:-60}))
    if [ $((waited % 600)) -lt "${FULL_CYCLE_POLL_S:-60}" ]; then say "still waiting for '$name' ($((waited / 60)) min)"; fi
  done
  code="$(tr -d '[:space:]' < "$LOG_DIR/$name.exit")"
  if [ "$code" != "0" ]; then
    say "'$name' ended with '$code', not 0: stopping before any training. Read it: bash scripts/pod_run.sh status $name"
    exit 1
  fi
  say "'$name' finished, exit 0"
done

# 2. The GPUs, free for training.
say "stopping the MinerU servers: training needs the GPUs"
bash scripts/mineru_server.sh stop

# 3. The cycle.
if [ -n "$built" ]; then
  version="$built"
else
  version="$(value 'import sys
from artifact_registry.blob_client import BlobClient
from registry_utils.releases import next_cycle_version
print(next_cycle_version(BlobClient(), sys.argv[1] or None))')"
fi
case "$version" in
  v[0-9]*) ;;
  *) say "could not work out the next version (got '$version'): stopping"; exit 1 ;;
esac
if [ -n "$built" ]; then
  say "this cycle is $version, its corpus already built: finetune $* (freeze beside training, then train)"
else
  say "this cycle is $version: finetune $* (build the corpus, freeze beside training, then train)"
fi

# The stages' data stays on this disk: the trained adapter must reach Azure before the pod stops. Asked now, not
# after days of training: a login that ends before the run does, or a version name Azure already holds.
local_store="$(value 'from artifact_registry.blob_client import uses_local_storage
print(uses_local_storage())')"
push_args=()
case "$local_store" in
  True)
    push_args=(--push-adapters)
    if ! "$PY" -m scripts.save_to_azure --version "$version" --check --needs-hours "${FULL_CYCLE_SAVE_HOURS:-120}"; then
      say "the trained model could not be saved to Azure at the end: stopping before any work"
      exit 1
    fi ;;
  False) ;;
  *) say "could not tell where the stages keep their data (got '$local_store'): stopping"; exit 1 ;;
esac
save_to_azure() { "$PY" -m scripts.save_to_azure --version "$version" ${tenant_args[@]+"${tenant_args[@]}"}; }

# 3a. Build the corpus (ingest through dataset_build): the test split must exist before it can freeze.
if [ -n "$built" ]; then
  say "not building a corpus: training reads the one built as $version"
elif ! "$PY" -m orchestration.run finetune --version "$version" --to-stage dataset_build \
      ${tenant_args[@]+"${tenant_args[@]}"} "$@"; then
  say "the corpus build stopped. Resume it: bash scripts/pod_run.sh start ${version}r -- $PY -m" \
      "orchestration.run finetune --version $version --from-stage <the stage that failed> $*   then package as below"
  exit 1
fi

# 3b. Freeze V's test split as the eval set now, in the BACKGROUND, so it copies while the GPUs train
#     (the freeze needs only the corpus, not the trained model: it used to run after selection and
#     leave the GPUs idle). --mark-reviewed copies the review records the gate needs and runs only if
#     the freeze itself succeeds.
freeze_pid=""
freeze_log="$LOG_DIR/${version}-freeze.log"
frozen="$(value 'import sys
from artifact_registry.blob_client import BlobClient
from evaluation.freeze_eval_set import is_frozen
print(is_frozen(BlobClient(), tenant_id=sys.argv[1] or None))')"
if [ "$frozen" = "False" ]; then
  say "freezing $version's test split as the eval set, beside training (log: $freeze_log)"
  ( "$PY" -m orchestration.run freeze-eval-set --corpus "$version" ${tenant_args[@]+"${tenant_args[@]}"} \
      && "$PY" -m orchestration.run freeze-eval-set --mark-reviewed ${tenant_args[@]+"${tenant_args[@]}"} ) \
      >"$freeze_log" 2>&1 &
  freeze_pid=$!
elif [ "$frozen" = "True" ]; then
  say "the eval set is already frozen: the gate scores it as it is"
else
  say "could not tell whether the eval set is frozen (got '$frozen'): stopping before training"
  exit 1
fi

# 3c. Train and select on the freed GPUs (stages training through checkpoint selection).
say "training and checkpoint selection for $version"
train_rc=0
"$PY" -m orchestration.run finetune --version "$version" --from-stage training \
    ${push_args[@]+"${push_args[@]}"} ${tenant_args[@]+"${tenant_args[@]}"} "$@" || train_rc=$?

# The selected adapter is in the store (--push-adapters): saved now, before the hours of calibration and testing.
if [ "$train_rc" = "0" ] && [ "$local_store" = "True" ]; then
  say "saving the trained adapter of $version to Azure"
  save_to_azure || say "this save failed; it is tried again at the end, and the pod stays up if that fails too"
fi

# 3d. The background freeze must have finished AND succeeded before the gate reads the set.
if [ -n "$freeze_pid" ]; then
  say "waiting for the eval-set freeze to finish"
  freeze_rc=0
  wait "$freeze_pid" || freeze_rc=$?
  if [ "$freeze_rc" != "0" ]; then
    say "the eval-set freeze failed (exit $freeze_rc), so the gate would have no set: stopping before package." \
        "Read $freeze_log; re-freeze: $PY -m orchestration.run freeze-eval-set --corpus $version (then --mark-reviewed)"
    [ "$train_rc" = "0" ] && exit 1
  else
    say "eval set frozen and review records copied"
  fi
fi

if [ "$train_rc" != "0" ]; then
  say "finetune stopped. Resume it: bash scripts/pod_run.sh start ${version}r -- $PY -m orchestration.run" \
      "finetune --version $version --from-stage <the stage that failed> $*   then package as below"
  exit 1
fi

# 3e. A set already frozen (True above) still needs its review records copied each cycle; the
#     parallel path did this in the background.
if [ "$frozen" = "True" ]; then
  say "copying the frozen golds' review records"
  if ! "$PY" -m orchestration.run freeze-eval-set --mark-reviewed ${tenant_args[@]+"${tenant_args[@]}"}; then
    say "a frozen gold has no review record, so the gate would refuse the set: stopping before package"
    exit 1
  fi
fi

# 5. Calibration, the gate, the release.
say "package $version"
if ! "$PY" -m orchestration.run package --version "$version" --keep-staging ${tenant_args[@]+"${tenant_args[@]}"}; then
  say "package stopped. Resume it: bash scripts/pod_run.sh start ${version}p -- $PY -m orchestration.run package" \
      "--version $version --from-stage <calibrate|evaluation_gate|package> --keep-staging"
  exit 1
fi
if [ "$local_store" = "True" ]; then
  say "saving $version to Azure: adapter, reports, release"
  if ! save_to_azure; then
    STOP_POD=never
    say "$version is trained and packaged but NOT saved to Azure: the pod is left up, and bills. Save it, then stop" \
        "the pod by hand: $PY -m scripts.save_to_azure --version $version"
    exit 1
  fi
fi
say "done: $version is packaged and gated, not promoted (shadow, then promote, decide that)"
if [ "$STOP_POD" != "never" ]; then
  say "note: this pod stops on success (FULL_CYCLE_STOP_POD=$STOP_POD), so shadow/promote will need it back." \
      "Keep it up with FULL_CYCLE_STOP_POD=never, or restart it before you shadow."
fi
