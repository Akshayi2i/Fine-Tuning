# Pod session checklist — before cycle 3

What to do on the next pod before running cycle 3. Written 2026-11-27.

Nearly all the code is already built and pushed. This session is mostly about
**proving it works on real hardware** and making **one split decision**. Times
are in IST; the pod clock is UTC, so convert.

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

### 3b. OCR — 2 servers per GPU

Placement code is built (`i % gpu_count`); the expected ~1.5× speed‑up is
**unmeasured.** Measure 4 vs 8 servers on the same documents before the cycle‑3
OCR run (cycle 2: 4 servers gave ~4.7 pages/s with GPU and CPU mostly idle).

- [ ] Measure pages/s with `MINERU_SERVERS=4` vs `MINERU_SERVERS=8`; keep the
      faster one only if it actually helps.

### 3c. OCR — MinerU 4.2.3 "standard" vs 4.0.12 "basic" (decision 2026-11-30)

Akshay agreed to move training and production to **MinerU 4.2.3 "standard"**
if it is fast enough for production (a 200-page scan in 2 minutes on one H100,
beside the model). This test decides it. Two GPUs, ~1–1.5 h with the install
(the install is a first on a pod: unproven). Nothing in the pin changes.

The set (laptop, 169 MB, gitignored): `data/ocr_compare_set.zip` — the 9 v4 test
policies + 2 long scans (~170 pages each), each PDF with its newest answer key.
Copy it to `/workspace/` (e.g. `runpodctl send` / `scp`), then:

```bash
cd /workspace && unzip -q ocr_compare_set.zip && cd /workspace/fine-tuning && git pull
# The pinned 4.0.12 basic, one server on GPU 0, port 18001:
MINERU_SERVERS=1 bash scripts/mineru_server.sh start
# 4.2.3 standard in its own environment, GPU 1, port 18101:
bash scripts/mineru_compare_server.sh install
bash scripts/mineru_compare_server.sh start
bash scripts/mineru_server.sh check --pdf /workspace/ocr_compare_set/policy_0081__hartford_wc_endo_4.pdf
bash scripts/mineru_compare_server.sh check --pdf /workspace/ocr_compare_set/policy_0081__hartford_wc_endo_4.pdf
# The comparison (detaches into tmux by itself):
/workspace/venv/bin/python -m scripts.compare_ocr --set /workspace/ocr_compare_set --out /workspace/logs/ocr_compare \
  --reader name=old,url=http://localhost:18001,version=4.0.12,tier=basic,gpu=0,token_file=/workspace/mineru-server/token.txt \
  --reader name=new,url=http://localhost:18101,version=4.2.3,tier=standard,gpu=1,token_file=/workspace/mineru-423/token.txt
# Afterwards, before training: both servers off.
bash scripts/mineru_compare_server.sh stop && bash scripts/mineru_server.sh stop
```

Read from the table it prints (`/workspace/logs/ocr_compare/summary.json`):
- [ ] **Quality:** "kept by the printed check" and "found on their page" — the
      share of answer-key values each server's text holds on their pages. Higher wins.
- [ ] **Speed:** "200-page scan, minutes" for `new`. Over ~2 min alone on the GPU
      means it cannot fit production's target beside the model -> 4.2.3 **basic**
      (the table fixes, today's speed).
- [ ] **GPU memory peak** for `new`: what is left for the model on one H100 (80 GB).
      MinerU's vLLM may reserve a share up front, so this can be its reservation,
      not its need.
- [ ] If `check` fails on the 4.2.3 server, read `/workspace/mineru-423/check-raw`
      (its answer as it came): the 4.1 Tasks API client was built from the docs and
      is run here for the first time.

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
4. OCR measurement §3b before the real OCR pass; the 4.2.3 comparison §3c
   before Akshay's team makes the cycle 3 page files.
5. At split time: the split decision §1 — **stop and confirm with Akshay** before
   re‑freezing.
