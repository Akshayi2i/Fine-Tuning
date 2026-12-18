# Cycle 3 pod session — copy‑paste command sequence

Companion to `POD_SESSION_CHECKLIST_cycle3.md` (that one explains *why*; this one is the *commands*).
Written 2026-11-30. Qwen3‑VL‑8B, fresh‑from‑base, fast format.

**How to read this:**
- `<...>` is a placeholder you fill in (version, run name, a chosen number).
- 🛑 **STOP** = do not run past here without the named decision / confirmation.
- Times are IST; the pod clock is UTC.
- Run everything with `/workspace/venv/bin/python` (a fresh container may not have `python` on PATH).

```bash
# Every session starts here
cd /workspace/fine-tuning && git pull
/workspace/venv/bin/python --version
```

---

## 0. GPU health (never run on a hot card)

```bash
nvidia-smi --query-gpu=index,temperature.gpu,power.draw,clocks.sm --format=csv
```
Preflight (step 1b below) also fails on a throttled card automatically. If a card is hot/throttled, use
another machine or exclude it: `export CUDA_VISIBLE_DEVICES=0,1,2` (drop the bad index).

---

## 1. 🛑 The split fix + re‑freeze (the blocker — do this WITH Akshay/Claude)

**The fix itself is already done for the current data** (5 user‑approved moves in `data/split_overrides.csv`,
2026‑11‑23: US Underwriters boppr, Main Street America autob, ShelterPoint health). `scripts.split_leaks`
confirms *no insured has real documents in more than one split*. What remains is: confirm it on the FINAL
cycle‑3 data, make sure the overrides reach the pod, decide the two yardstick settings, and re‑freeze.

**Step A — confirm the split is clean on the final data (laptop or pod; golds only, no PDF/storage):**
```bash
python -m scripts.split_leaks --input <cycle3-data-dir>
#   expect: "No insured has real documents in more than one split."
#   if it lists leaks, let it propose moves:  --write data/split_overrides.csv  then review (keep approved only)
```

**Step B — ⚠ the overrides file is GITIGNORED** (`data/split_overrides.csv`), so `git pull` does NOT bring
it to the pod. Copy it to the pod, or regenerate it on the pod with the `--write` command above and
re‑confirm it matches the approved moves. `prepare_bundles` reads it from `data/split_overrides.csv`.

**Step C — the yardstick settings, decided 2026-12-15** (`Documentation/decisions/2026-12-15-lean-training-plan.md`):
- copies per real policy in the test and validation sets: **0**, real policies alone (#8);
- `golden_noisy_share` **0.25**, `run_to_run_share` 1.0 (#9).
- since 2026-12-18 (time change 13, part only, after the review of the 16 changes): every mode read, `golden_ocr_share` **0.25** (text+picture on a quarter), `run_to_run_check` **true** on every policy (`golden_modes` unset).

**Step D — build the corpus (applies the overrides) then re‑freeze (pod; needs PyMuPDF; 🛑 confirm with
Claude before freezing — it sets the permanent yardstick):**
```bash
# corpus build up to the split is the finetune stages 1-4 (prepare_bundles applies data/split_overrides.csv):
/workspace/venv/bin/python -m orchestration.run finetune --version <vN> --to-stage dataset_build --fresh
# then re-freeze the new test split as the eval set:
/workspace/venv/bin/python -m orchestration.run freeze-eval-set --corpus <vN>
/workspace/venv/bin/python -m orchestration.run freeze-eval-set --mark-reviewed
```

---

## 1b. Preflight (checks GPU health, env, data, the corpus — minutes, no long GPU)

```bash
/workspace/venv/bin/python -m orchestration.preflight
```
- [ ] All checks PASS (or known WARN). A FAIL says what to do; fix before the long run.

---

## 2. OCR — done in data prep, NOT on the pod

From cycle 3, OCR is delivered with the data, not run on the paid pod. In data prep, your team produces
per document: the page images (`page_N.png`) + per‑page MinerU markdown (`page_N.md`) + the gold JSON,
from the **same MinerU version production serves** (pinned in `configs/shared/ocr.yaml`; 4.2.3 per §3c).
Import it BEFORE the pod cycle:

```bash
python -m data_pipeline.ingestion.import_prepared \
  --input <dir-of-prepared-docs> --doc-type policy --mineru-version <the pin, e.g. 4.2.3> \
  --read-every-page-by-ocr yes
```

The pod cycle then has **no OCR stage**. Parity is enforced: `import_prepared` requires the MinerU
version, and the serving endpoint refuses to start if its OCR version does not match the corpus pin.
`--read-every-page-by-ocr yes` states that MinerU read every page from its image, hybrid PDFs too
(confirmed for the cycle-3 delivery, 2026-12-13). Without it the corpus build refuses every imported
document, because `configs/shared/ocr.yaml` has `read_every_page_by_ocr: true`.

---

## 3. Benchmark, then tune the three throughput settings (review #4)

**Self‑guiding loop** — each benchmark prints `next experiment: <the one setting to change>` and writes
it to `benchmark.json`. Accuracy is untouched (same training, just less idle GPU); the "~15%" is a guess
the benchmark replaces with a number.

```bash
/workspace/venv/bin/python -m training.train --corpus <vN> --out-version <vN> --benchmark-steps 30
# prints: median / p90 s-per-step, tokens/s, peak memory, and  next experiment: <change this>
```

The loop:
1. Run the benchmark above. Note the **median s/step** and the **p90 − median spread**.
2. Do what `next experiment:` says — change that **one** setting in `configs/training/unified.yaml`
   under `batch:` (order it walks: `vit_gradient_checkpointing: false` →
   `per_device_train_batch_size: 2` if memory allows → `dataloader_num_workers: 4` → `8`).
3. Re‑run the benchmark. **Keep** the setting only if the median step time dropped by more than the
   previous p90 − median spread; otherwise set it back.
4. Repeat until it prints "every lever of the measurement plan is set".

- [ ] Record the settings you kept and the before/after median s/step.

**On a 4‑GPU pod: share the work evenly between the GPUs.** A GPU with short pages waits for the one
with long pages. `balance_rows_across_gpus` puts long and short rows together. It is off until this test
has been run. Calculated gain on the cycle‑3 rows: about 10% less time per step (waiting 17% → 6%).

1. With `balance_rows_across_gpus: false`, run the benchmark above and note the **mean** s/step.
2. Set `balance_rows_across_gpus: true` under `batch:` in `configs/training/unified.yaml`, run it again.
   `benchmark.json` → `gpu_balance` shows the waiting calculated with and without it.
3. Keep `true` if the mean step time fell. Compare means, not medians: the gain is in the slow steps.
   Set it **before** the full run starts; a run cannot be resumed with the other value.

- [ ] Record both means and the value kept.

**Read each window's pages once.** Today the model reads the same pages again for each question (decl,
arrays, forms). `share_page_reading` reads them once and asks the questions after them, each hidden from the
others. Questions, answers and corpus stay the same. **On in the config since 2026-12-17** (user decision);
both checks below must still be done before the full run. Calculated on the cycle‑3 rows: 66% of the tokens,
so about 41–45 h on 1 GPU and 13–15 h on 4.

1. Run the benchmark above once as configured (`share_page_reading: true`) and once with it set to `false`.
   Note `training_hours_estimated` and `seconds_per_question` from both.
   **Do not compare s/step:** a step holds a different number of questions.
2. Check on this GPU that every question gives the same result both ways (one GPU, six windows):

```bash
/workspace/venv/bin/python scripts/check_shared_pages.py \
  --data <staging>/benchmarks/policy/<vN>/data/train
# must end with PASS; FAIL = set share_page_reading back to false
```

3. Keep `true` only if the check says PASS **and** `training_hours_estimated` fell. Look at the peak memory
   too: the longest sequences are as long as before, but more of them are long.
4. The pages are read faster, so the loader may become the slow part: try `dataloader_num_workers: 8` once.
   Set everything **before** the full run starts; a run cannot be resumed with another value.

- [ ] Record the check's numbers, both hour estimates and the values kept.

**Time changes 7, 8, 9, 10 and 11: on since 2026-12-18 (user decision), each with its check.** Built on
the laptop and tested there; never run on a GPU. Each check must PASS before the full run. A FAIL sets that
one switch to `false` (or `1` for 11) and the run goes on without it. The bootstrap installs the new
package (Liger, change 9) by itself: it rebuilds the environment when `requirements-train.lock` changes.

| # | What it does, in plain words | Switch in `configs/training/unified.yaml` |
|---|---|---|
| 7 | Feeds the small trained layers their numbers at 16 bits, as the rest of the model already is | `speed.lora_inputs_16bit` |
| 8 | Recomputes, during the backward pass, only as many layers as memory needs, not all of them | `speed.recompute_only_what_memory_needs` (`memory_limit_share: 0.85`) |
| 9 | Faster ready-made pieces (Liger) for two small steps of each layer: position turning, normalising | `speed.liger_kernel` |
| 10 | Keeps the page-position tables for each page size instead of rebuilding them for every page | `speed.cache_vision_positions` |
| 11 | Three reading engines on each GPU for selection, calibration and the test | `evaluation.engines_per_gpu: 3` |

Changes 7, 8 and 9: five benchmarks of **200 steps** (raised from 30 on 2026-12-18, after the review of the
16 changes), compared by a script. Every run uses the same seed (`seed: 42` in the training config) and the
same rows in the same order. Copy each `benchmark.json` aside before the next run (they all write to one
folder). Time: 200 steps x 20.28 s = about 68 min a run, 5 runs = about 5.6 h on one H200; on four H200s,
one run a card, about 2.3 h (two rounds). Calculated from the one measured step time, not measured.

```bash
B=<staging>/benchmarks/policy/<vN>/benchmark.json
# today's setup, twice: all four speed switches false
/workspace/venv/bin/python -m training.train --corpus <vN> --out-version <vN> --benchmark-steps 200 && cp $B /workspace/logs/today-1.json
/workspace/venv/bin/python -m training.train --corpus <vN> --out-version <vN> --benchmark-steps 200 && cp $B /workspace/logs/today-2.json
# then ONE switch true at a time (7, then 9, then 8), --benchmark-steps 200, each copied aside as above, then:
/workspace/venv/bin/python scripts/compare_benchmarks.py --base /workspace/logs/today-1.json \
  --base /workspace/logs/today-2.json --candidate /workspace/logs/lora16.json
# change 8 also must stay under 88% of the card's memory:
/workspace/venv/bin/python scripts/compare_benchmarks.py --base /workspace/logs/today-1.json \
  --base /workspace/logs/today-2.json --candidate /workspace/logs/recompute.json --peak-share 0.88
# PASS = the loss stays inside today's normal gap AND shows no steady drift (its average difference from
# today's, signed, within 3 standard errors of 0, the error read from 10 blocks of 20 steps in a row, OR
# within 0.2% of today's average loss: catches a loss always a little higher, or lower) AND the steps are
# faster (AND under 88% for 8). FAIL = false. Today's two runs identical at every step: judged by the 0.2%
# alone (a chosen margin, not a measurement). Exit 2 = cannot compare: fewer than 200 steps, or runs of
# different corpora or batch sizes.
```

Not covered by this check: answers on validation documents (a benchmark run saves no adapter). The review
asked for a short evaluation slice too; it is not built.

Each run's log also says what it applied: lines starting `[fideon speed]`. Change 7 prints how many casts it
skipped; change 9 prints the Liger pieces it switched on. No such line = the switch did not reach the trainer.

Change 10 needs no GPU of its own: its test (the cached table equals a rebuilt one, bit for bit) passed on
the laptop. On the pod, run it once on the real model code:

```bash
/workspace/venv/bin/python -m pytest tests/test_speed_model.py -q -o addopts=""
# must end with: passed (no failures). A failure in a vision_positions test = set cache_vision_positions: false
```

Change 11: read checkpoint selection's 400-question sample of one finished checkpoint three times, with one
engine a GPU, three, and one again (one command since 18 Dec, `scripts/check_engine_counts.py`; it uses the
code selection reads with). Run it after training, before checkpoint selection, on any finished checkpoint:

```bash
/workspace/venv/bin/python -m scripts.check_engine_counts --checkpoint <run>/checkpoint-NNNN \
    --val-path <the corpus's validation split key> --images-root <the corpus's train images dir> \
    --work-dir /workspace/engine_check
# reads on all four cards, as selection, calibration and the gate do (it prints "reading on 4 card(s)");
# --gpus 0,1 would name others. exit 0 = PASS: keep engines_per_gpu: 3. exit 1 = FAIL: set evaluation.engines_per_gpu: 1. exit 2 = cannot compare
```

PASS = three engines give no more new answers than the two one-engine runs differ on between themselves (two
one-engine runs that agree on every answer: three engines must too), a field score no lower and a made-up rate
no higher than the one-engine runs' normal difference allows, and a time under the faster one-engine run's.
The verdict and every pass's numbers are in `/workspace/engine_check/verdict.json`. Engines of one card start
one at a time (logs: `engine slots:`). On a card under 141 GB this was not checked: set `1` there until it is.
Time: three passes of 400 questions; not measured.

- [ ] Record each check's verdict, its numbers, and every switch set to false.

---

## 4. Verify the built work on the pod (code‑complete, never run on hardware)

```bash
# Train/serve parity spikes (review §1a) — must pass on the CURRENT ms-swift pin
/workspace/venv/bin/python scripts/phase0_spike.py --skip-mineru --out /workspace/logs/phase0
#   look for: check_swift_row_format PASS, swift_image_budget PASS

# Served accuracy check on the current model (B2 — data-vs-model read on the 95% gap)
bash scripts/pod_run.sh start servedcheck -- env CUDA_VISIBLE_DEVICES=0 \
  /workspace/venv/bin/python -m scripts.check_served_fixes \
  --adapter adapters/scope/policy/v4 --out /workspace/logs/served_check_v4.json
#   read: v4 served accuracy on the 9 real test docs vs 0.7778 / 0.8089 (>=0.90 data, 0.83-0.90 both, <0.83 design)
```
Gate batching, corpus‑copy (no re‑download), freeze‑in‑parallel and the shared queue are verified by
watching the cycle run (step 5) — see checklist §2 for what "working" looks like.

---

## 5. Run cycle 3 (fresh from base, unattended, auto‑stops the pod)

```bash
bash scripts/pod_run.sh start cycle3 -- bash scripts/full_cycle.sh \
  --after <import-run-name> --after <ocr-run-name> -- --fresh
```
- `--fresh` = train a new adapter on the base (cycle 3 must be fresh — prompt changed).
- `full_cycle.sh` runs ingest → corpus → train → (freeze in parallel) → calibrate → gate → package,
  then **stops the pod** (`FULL_CYCLE_STOP_POD=success`). To keep it up for debugging:
  `FULL_CYCLE_STOP_POD=never bash scripts/full_cycle.sh ...`.
- **Corpus built beforehand on another machine** (decision 2026-12-15: prepare everything before renting). There:
  `orchestration.run finetune --version <vN> --to-stage dataset_build --fresh` with `FIDEON_STORAGE=local`, then copy
  its store folder (`/workspace/store`) to the pod's `/workspace/store`. On the pod:
  `bash scripts/pod_run.sh start cycle3 -- bash scripts/full_cycle.sh --built <vN> -- --fresh`.
  `<vN>` must be a version Azure does not hold yet (v4 is cycle 2's).
- **The model is saved to Azure before the pod stops** when `FIDEON_STORAGE=local`: once when the adapter is selected,
  again after packaging. The Azure login is checked first and must last 120 h (`FULL_CYCLE_SAVE_HOURS`). If the last
  save fails the pod stays up. Not yet run on a pod.
- Watch it: `bash scripts/pod_run.sh status cycle3` and `bash scripts/cycle_status.sh`.

**During the run — decide the 2.7‑pass stop (#3):** when checkpoint selection runs, compare the last
checkpoint with the one before it; keep the 3‑pass schedule but stop at the 2.7 checkpoint if the last
tenth gained nothing (cycle 2: 68.2% vs 68.1%).

---

## 6. After it finishes

- [ ] The pod stopped itself (or stop it: `runpodctl stop pod $RUNPOD_POD_ID`).
- [ ] Read the gate report from Blob; the adapter is packaged **not promoted** (shadow, then promote — a
      person decides).
- [ ] Each stage's `gpu_hours` / `cost_usd` are now in the run report (review #14).

---

## Not pod work (parallel, someone else)
- Coverage‑meaning corrections — your coverage expert (reviewer brief in `Review Docs/`).
- OCR + prepared‑data import (§2) — done in data prep before the pod cycle, not on the pod.
- The copy/continue training A/Bs — after cycle 3, once the real test set is bigger.
