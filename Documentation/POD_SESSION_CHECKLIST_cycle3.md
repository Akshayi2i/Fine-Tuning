# Cycle 3 checklist — laptop side and pod side

What to do before running cycle 3, split by **laptop side** (no GPU needed) and **pod side** (needs the GPUs /
PyMuPDF / real hardware). Written 2026-11-27, **updated 2026-12-07**. Times are in IST; the pod clock is UTC.

Nearly all the code is built and pushed. This session is mostly about **proving it works on real hardware** and
making **one split decision**.

**Landed since the first draft — also prove on the pod (never run through a full cycle yet):** LOB detection is
now ON (the line is detected when none is sent); the **fallback lines** (commercial_package + mobile_homeowners
/ cpl / life / other) train, score and serve against `_fallback.json`; **common model 1.7.0**; the suite now
runs in parallel by default (`pytest` = `-n 4`; use `-n0` for a single file).

---

# LAPTOP SIDE (no GPU)

## L0. Code and config readiness — DONE and verified 2026-12-07 (HEAD 5069556)

- [x] **Full suite green** — 6723 passed (the one failure was the load-flaky signal test, green in isolation;
      de-flaked 2026-12-07).
- [x] **Prompt 8.1.0** (`common/prompts.py`); **OCR pin 4.2.3 / standard** (`configs/shared/ocr.yaml`, with the
      v4 serve-time exception); **fallback lines** present (`configs/shared/fallback_lines.yaml`);
      **fresh-from-base** (the run uses `--fresh`); **common model 1.7.0** (`_fallback.json`, bopgl, boppr).
      `auto.json` sits at 1.6.0 on purpose — `test_schema_contract` passes.
- Re-run `pytest` after any pull, since the tree changes often (other sessions).

## L1. When the cycle-3 data arrives (golds only — these run fine on the laptop)

- [ ] **Split-leak check:** `python -m scripts.split_leaks --input <cycle3-data-dir>` → must print
      "No insured has real documents in more than one split." If it lists leaks, `--write data/split_overrides.csv`
      and keep only the approved moves.
- [ ] **Import:** `python -m data_pipeline.ingestion.import_prepared --input <dir> --doc-type policy --mineru-version 4.2.3 --read-every-page-by-ocr yes`
      (OCR is delivered with the data; parity is enforced).
- [ ] **`check_golds`** → the reviewer checklist for any gold fixes.
- [ ] Carry the gitignored `data/split_overrides.csv` to the pod (a `git pull` does NOT bring it).

## L2. Decisions to lock (yours — none block the run)

- [ ] Schema 1.7.0: the 858 gold values moved into real fields in `additional_fields` — confirm intended.
- [ ] FT-03 (hallucination ceiling, run-to-run floor) and FT-02 (real-policy floor) numbers — leave off, or set
      after a measured run.
- [ ] Known open issues: auto's invented-value ceiling at 0.77; the 33 gl duplicate forms.

---

# POD SIDE (needs GPUs / PyMuPDF / real hardware)

**Every session starts the same way:**

```bash
cd /workspace/fine-tuning && git pull
/workspace/venv/bin/python --version   # a fresh container may not have python on PATH
```

---

## 0. Before any long work — check the GPUs are healthy

A card that is hot but running slow (cycle 2: GPU 0 at 88 °C / 615 MHz) will drag
a whole run and cost money. Check first; if one is bad, use another machine or
leave that card out.

```bash
nvidia-smi --query-gpu=index,temperature.gpu,power.draw,clocks.sm --format=csv
```

- [ ] All GPUs: reasonable temperature, full power, full clocks, no thermal slowdown.

**Now automated (review #2):** `orchestration/preflight.py` runs this check itself and **fails** on an
active thermal throttle or a card over 90 °C (warns at ≥ 82 °C), so a run will not start on a bad card.
The manual command above is a backstop.

---

## 1. The split decision (correctness — do NOT skip)

**The problem:** in cycle 2, three insureds had documents on both sides of the
train/test line (U.S. Underwriters boppr, ShelterPoint, Main Street America
autob). That makes some "unseen" test docs not really unseen, and makes the
gate score look better than it is.

**What the code now does:** at the split step it will **refuse** any split that
puts one insured (same name, policy number, or mailing address) in two splits
(`assert_no_insured_across_splits`). You fix it by moving those documents so each
insured sits in one split (cycle‑3 rehearsal needed 5 such moves).

**Two things to watch:**
- [ ] Re‑splitting **changes the frozen test set** → this is a major call.
      **Confirm with Akshay before re‑freezing.**
- [ ] Preparation must run **on the pod**, not the laptop — Windows blocks the
      PyMuPDF library there, so the text checks silently do nothing.

---

## 1a. Confirm the train/serve parity spikes (correctness — before training)

A 2026-11-30 deep review found no bug in the training pipeline, but two things the
accuracy of the whole cycle rests on are proven only by Phase-0 spikes, not by a
runtime guard. If the pinned **ms-swift** version changed since the spikes last ran,
the model could train on a slightly different prompt or image than it is served —
a systematic accuracy ceiling no amount of training removes. Re-run both spikes
against the **current** ms-swift pin before cycle 3 trains.

- [ ] **Prompt-row parity** (`check_swift_row_format`) — the corpus→ms-swift row
      conversion (`training/stage_data.py`) renders the same prompt the model is
      served. Must pass on the current ms-swift.
- [ ] **Image-budget parity** (`swift_image_budget`) — ms-swift resizes page images
      to the same raster vLLM serves (`training/train.py` `_pixel_budget`, 1.25 MP).
      Must pass on the current ms-swift.
- [ ] **Scoring spot-check (low risk):** the scorer's `common.normalize.values_match`
      normalizes case (casefold) and numbers (float) — so the cycle-3 title-case and
      whole-amount label rules do not cause misses — EXCEPT a numeric value stored as a
      string on a plain-`text` field (`"1250"` vs `"1250.0"`). On the real cycle-3
      targets, confirm no whole-amount/number field is typed `text` with a string value;
      if one is, either type it (currency/number) or the scorer undercounts it.

---

## 2. Prove the built speed/parallel work on the pod

All of this is code‑complete and pushed but **never run on real hardware.** Verify
before trusting it in a `$21/h` cycle.

- [ ] **Eval‑set freeze in parallel with training** (`5248e28`). The orchestration
      (`scripts/full_cycle.sh`) passes local tests only. Do a dry check of the
      sequence — corpus build → background freeze → train → wait‑for‑freeze →
      package — before relying on it in a real run.
- [ ] **Training reads the pod's own corpus copy** instead of re‑downloading
      (`487da19`) — confirm training start‑up no longer re‑downloads the corpus.
- [ ] **Gate speedups + window batching** (`55b56f3`) — confirm the gate reads
      several documents per call (cycle 2 read one doc at a time, ~17 page
      groups/min/GPU) and starts up without the ~1 h idle re‑download.
- [ ] **Shared work queue** (`0c635b0`) — confirm a free GPU takes the next batch
      in checkpoint selection, calibration, and the gate (no GPU idle for hours
      behind a slow one).
- [ ] **Status screen** (`d08afe8`) — `scripts/cycle_status.sh` reads the worker
      logs and shows a "still waiting" line; confirm it no longer falsely says
      "may be stuck".

---

## 2a. Prove the new code (landed after the first draft — never run through a cycle)

LOB detection, the fallback lines and common model 1.7.0 all shipped since 2026-11-27 and pass the test suite,
but have **never run end-to-end through a training cycle on real hardware.** Watch for:

- [ ] **LOB detection (now ON)** — a policy sent with no line is routed to the detected line; confirm the
      gate's per-line scores are sane (no line silently empty because detection mis-routed documents).
- [ ] **Fallback lines** — commercial_package + mobile_homeowners / cpl / life / other each train, get their
      **own** per-line gate score, and are served by the adapter (read against `_fallback.json`). Confirm each
      shows as its own line in the gate report.
- [ ] **Common model 1.7.0** — the corpus builds and the gate scores against 1.7.0 with no schema mismatch;
      the 858 gold values now in real fields are scored as those fields, not as `additional_fields`.

---

## 3. Measurements (code built, numbers not yet taken)

### 3a. Served accuracy check — the go/no‑go for the 95% target (B2)

Two GPUs side by side, ~30–60 min, ~$6–12 (one GPU = run them one after the other).

```bash
bash scripts/pod_run.sh start servednow -- env CUDA_VISIBLE_DEVICES=0 \
    /workspace/venv/bin/python -m scripts.check_served_fixes \
    --adapter adapters/scope/policy/v4 --out /workspace/logs/served_check_v4.json

bash scripts/pod_run.sh start servedsharp -- env CUDA_VISIBLE_DEVICES=1 \
    /workspace/venv/bin/python -m scripts.check_served_fixes \
    --adapter adapters/scope/policy/v4 --max-pixels 2483200 \
    --out /workspace/logs/served_check_v4_sharp.json
```

Read from the results:
- [ ] Run 1 (1.25 MP): v4 served accuracy on the 9 real test docs vs official
      0.7778 and offline estimate 0.8089.
      **≥0.90 = mostly data; 0.83–0.90 = data + model; <0.83 = design.**
- [ ] Merchants dates read correctly (07/11/25 → 07/11/2025, not 2555).
- [ ] Run 2 (2.48 MP): fewer misreads (WW534→WWS34, WCAI→WCA1)? how much slower?

### 3b. OCR — 2 servers per GPU — NOT NEEDED for cycle 3

Decision 2026-11-30: from cycle 3 Akshay's team delivers the OCR page files, so the
pod no longer reads the training corpus by OCR and this speed-up has nothing to
speed up. Kept for the record:

Placement code is built (`i % gpu_count`); the expected ~1.5× speed‑up is
**unmeasured.** Measure 4 vs 8 servers on the same documents before the cycle‑3
OCR run (cycle 2: 4 servers gave ~4.7 pages/s with GPU and CPU mostly idle).

- [ ] Measure pages/s with `MINERU_SERVERS=4` vs `MINERU_SERVERS=8`; keep the
      faster one only if it actually helps.

### 3c. OCR — the switch to MinerU 4.2.3 "standard" (decision 2026-11-30)

Akshay decided (no comparison test): training and production move from MinerU
4.0.12 "basic" to **4.2.3 "standard"**. From cycle 3 his team delivers the OCR
page files (one per page) with the PDFs and answer keys.

**The pin moved on 2026-12-02** (Akshay: "4.2.3 standard everywhere"):
`configs/shared/ocr.yaml` says `version: "4.2.3"`, `tier: standard`. Production
refuses a model trained on another OCR version or tier, so **v4 (4.0.12 basic)
can no longer be redeployed against this code**; the running production service
is untouched until it is redeployed. The scripts below install and run 4.2.3
because the pin says so.

On the pod (the 4.1+ path is from MinerU's docs and runs here first):
- [x] Laptop: `configs/shared/ocr.yaml` → `version: "4.2.3"`, `tier: standard`
      (done 2026-12-02).
- [ ] Pod: `git pull`, then `bash scripts/pod_bootstrap.sh` — installs
      `/workspace/venv-mineru-4.2.3` (`mineru[full]`, its own torch + vLLM) and the
      standard models (`mineru-kit models download/verify`). The 4.0.12 environment
      is left as it is.
- [ ] Pod: `bash scripts/mineru_server.sh start`, then
      `bash scripts/mineru_server.sh check --pdf <a small PDF>` — must report
      version 4.2.3, tier standard. If the read fails, its answer as it came is in
      `/workspace/mineru-server/check-raw`.
- [ ] Speed: note the seconds per page from `check`. Production's target is a
      200-page scan in 2 minutes on one H100 beside the model; if standard is far
      off it, the fallback is 4.2.3 `basic` (one line in the pin).
- [ ] ~~On the day the cycle 3 model goes live~~ **NOW, with v4** (Akshay 2026-12-02,
      "B, switch now without the check"): production moves to 4.2.3 standard
      before cycle 3. v4 (trained on 4.0.12 basic) is served at 4.2.3 standard by
      a recorded exception in `configs/shared/ocr.yaml`
      (`serve_releases_trained_on_other_ocr`: v4 only, that reading only, this pin
      only; training corpora are still held to the pin). The team, together:
      1. production's MinerU server on RunPod → MinerU 4.2.3, tier standard
         (`mineru[full]==4.2.3`, `mineru-kit models download --tier standard ...`,
         `mineru-kit api-server ... --tier standard`);
      2. redeploy the Azure service from this code (it now speaks MinerU's 4.1
         Tasks API and expects the server to report 4.2.3 / standard);
      3. the cold start logs "served ... by the recorded exception" for v4 - that
         line is expected; a refusal naming MinerU means the server or code is not
         at 4.2.3 standard yet.
      NOT measured before the switch (user's choice): v4's accuracy with the
      4.2.3 text in the printed-values check, the 200-page / 2-minute speed, and
      GPU memory beside the model (the pod vLLM uses 80%, ~16 GB left).

---

## 4. Training corpus round trip — BUILT, just verify (optimization)

The ~9.6 GB "download the epoch files straight back from Blob" that cost ~20 min
each at cycle 2 is **already fixed in code**: the corpus build saves a local copy
on the pod's volume (`keep_corpus_copy`, pipeline_dag.py:1359-1362) and training
reads that copy when its bytes match the blob (`_corpus_text`, stage_data.py:439).
The upload to Blob stays — the corpus has to persist there. Nothing to build.

- [ ] Confirm it works on the pod: during training start-up, look for the log line
      `read <key> from this pod's copy`. If instead it downloads from Blob, the
      MD5 check failed or the staging volume is not mounted — check
      `paths.staging_root()` is on the volume.

---

## 5. Speed/cost review items (2026-11-30)

From the speed‑and‑cost review. The safe code changes are built; these are the pod steps and the
decisions held for later.

**Benchmark, then tune (review #4) — before the long run:**

```bash
/workspace/venv/bin/python -m training.train --corpus v<N> --out-version v<N> --benchmark-steps 30
```

- [ ] Read `benchmark.json` (median/p90 step time, tokens/s, peak memory) — this is the first real
      measure of whether the GPUs are busy or waiting.
- [ ] Then try the three `batch:` settings in `unified.yaml` **one at a time**
      (`vit_gradient_checkpointing`, `per_device_train_batch_size`, `dataloader_num_workers`); keep a
      setting only if the median step time drops by more than the p90 − median spread. Plan on ~15%.

**Confirm the plumbing fixes (review #5–#7) — one retest each (already built):**

- [ ] Gate reads several documents per call, not one at a time (§2).
- [ ] Training reads the pod's own corpus copy, no re‑download (§4).

**Now automatic — no action, just know:**

- **Idle pod (review #1):** `full_cycle.sh` stops the pod when the cycle finishes.
      `FULL_CYCLE_STOP_POD=success` (default) stops on a clean finish and leaves it up on failure to
      debug; `always` stops either way; `never` keeps it up (use when running stages piecemeal).
- **GPU health (review #2):** in `preflight` now (see §0).
- **Cost (review #14):** each stage records `gpu_hours` and `cost_usd` in its run report
      (rate `FIDEON_GPU_HOUR_USD`, default 5.25). Next cost review is a lookup.

**Held for a decision (NOT now):**

- [ ] **Stop at 2.7 passes (review #3):** keep the 3‑pass schedule; decide from this run's checkpoints
      whether the last tenth was again worth nothing.
- [ ] **Fewer test‑set copies / fewer reads (review #8, #9):** decided at the re‑freeze, with the full
      data, together with the split decision (§1).
- [ ] **The gambles (copies per epoch, continue, 4B):** a call after these fixes, after cycle 3.

---

## 6. Regenerate the alias registry (diagnostics — quick, propagates the Policy ID fix)

`schemas/aliases/policy.aliases.json` is DERIVED from the per-line schemas and the
528 original documents (`training data/original data/`). A 2026-12-09 review found it
had silently gone stale — stuck at `_common` 1.4.0 while the schemas are now at 1.5.0 —
with **no test guarding it**. It can only be rebuilt faithfully **on the pod**: the
original documents are not on the laptop, and a schema-only rebuild there would drop
the document evidence and strip real labels from **544 of 1,510 fields**.

This file is diagnostics only — it is **never read at inference**
(`tests/test_no_runtime_aliases.py`) — so it does **not** block training. Do it when
convenient. It also propagates the 2026-12-09 "Policy ID" alias removal (which changed
7 per-line schemas: bopgl, boppr, commercial_fire, dwelling_fire, homeowners,
inland_marine, property) into this file.

```bash
cd /workspace/fine-tuning && git pull
/workspace/venv/bin/python -m scripts.derive_aliases_from_canonical --write   # mines the 528 docs
```

- [ ] Confirm the output: `documents_scanned` back to ~528 (not 0) and `_common` now 1.5.0.
- [ ] **Enable the drift guard** (it is corpus-independent, so it keeps watching this file
      in ordinary CI from then on): delete the `pytestmark = pytest.mark.skip(...)` line at
      the top of `tests/test_policy_aliases_drift.py`, then
      `pytest tests/test_policy_aliases_drift.py -n0` — must pass.
- [ ] Commit both the regenerated `policy.aliases.json` and the un-skipped test.

---

## 7. Step 0 — is the model already schema-following? (read-only; no accuracy risk)

Decision: `Documentation/decisions/2026-12-10-new-fields-without-retrain.md`. Objective: the model
should follow the schema in the prompt, not reproduce memorized keys. This probe measures whether the
**current v4** already does that. It is **read-only** — loads v4 and reads documents; it does not
retrain, repackage or change the served model, so it cannot affect accuracy. It only tells us whether
the training-side steps (dropout) are even needed.

**Primary test — rename a known field (the clean follow-vs-memorize measure).**
Pick 3 fields v4 already extracts reliably, with objective values and a *free* answer key from the
golds (measured 2026-12-10 over the 625 originals):
- `naic_code` — populated in 41 golds (e.g. `14788`, `30104`)
- `producer_code` — 323 golds (e.g. `031068100`)
- `web_address` — 161 golds (e.g. `www.preferredmutual.com`)

On a **throwaway branch**, rename each key in the schema, keeping an equivalent gloss, and remove the
originals:
- `naic_code` -> `carrier_naic_identifier`
- `producer_code` -> `agency_office_identifier`
- `web_address` -> `carrier_website_url`

Run v4 offline on ~20 golds that populate these fields, with the normal schema-constrained decoding (as
production uses), so the probe reflects real serving:

```bash
bash scripts/pod_run.sh start schemafollow -- env CUDA_VISIBLE_DEVICES=0 \
    /workspace/venv/bin/python -m testing.run_extraction \
    --adapter adapters/scope/policy/v4 \
    --docs <the ~20 probe docs> \
    --out /workspace/logs/schema_follow_probe.json
```

(If `testing.run_extraction`'s prompt/corpus guard refuses the renamed schema, relax it **for the probe
only** — a measurement, not a release.)

Read, per renamed field — compare v4's output under the NEW key to the gold's value:
- [ ] **Follow rate:** of the docs where the gold has a value, how often did v4 put that value under
      the **new** key name?
- [ ] **Failure mode:** new key left empty (memorizing — it only knew the old key) vs value misfiled
      elsewhere.

**Optional secondary test — a genuinely new, unmodelled field.**
Add one printed-but-unmodelled field (candidate `bill_plan`, ~19 docs; or `agent_code`, ~6) with a
gloss; read its answer by eye from the page. Measures generalization to a new *concept*, not just a new
*name*.

Decide (per the decision doc):
- [ ] **High follow rate** → v4 is largely schema-following; the training changes (Steps 2–3) may be
      unnecessary — rely on gloss quality + few-shot.
- [ ] **Low follow rate** → v4 is memorizing; the schema-dropout pilot (Step 2) is justified — but
      adopt it ONLY if it proves zero loss on known-field accuracy; else add new fields by a retrain.
- [ ] Throw away the probe branch; nothing from it is merged.

---

## Reminders that keep costing money if forgotten

- [ ] Always add `--keep-staging` to `package` — otherwise it deletes the pod's
      adapter copy (cost 3 checkpoints on 2026-11-02).
- [ ] Read a command's re‑run behaviour in the code **before** advising a
      stop/restart — the pod is ~$21/h.
- [ ] MinerU models may need re‑downloading on a new container —
      `bash scripts/mineru_server.sh check --pdf <small.pdf>` (the plain check
      misses it).

---

## Order to work in

1. GPU health (§0).
2. Served check §3a — this tells you whether cycle 3 should change data, model,
   or both. Do it early.
3. The parallel/speed verifications §2 as part of a small dry run.
4. The switch to MinerU 4.2.3 §3c when cycle 3 training starts (§3b not needed).
5. At split time: the split decision §1 — **stop and confirm with Akshay** before
   re‑freezing.
6. Any time (quick, diagnostics only): regenerate the alias registry §6 and enable its
   drift guard.
7. Any time (read-only, no accuracy risk): the schema-following probe §7 — renames known fields and
   measures whether the model follows the prompt's keys or memorizes trained ones.
