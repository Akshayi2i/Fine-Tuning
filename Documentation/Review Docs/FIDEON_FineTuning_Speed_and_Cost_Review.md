# Fideon L3 fine-tuning: speed and cost review

**Subject:** `fine-tuning-main` (Qwen3-VL-8B-Instruct + LoRA, insurance policy extraction)
**Scope:** how to make a training cycle faster and cheaper. Standards and compliance are out of scope.
**Date:** 30 November 2026
**Basis:** the repository as delivered: configs, code, the Cycle 1 and Cycle 2 training reports, architecture v2.9, the decision log and the cycle 3 pod checklist.

Every figure carries one of three labels:

- **Recorded**: written in the repository's own records. The source is named.
- **Arithmetic**: calculated from recorded figures. The sum is shown.
- **Estimate**: not measured anywhere. The check that would measure it is named.

Nothing here was run on a pod. Where a saving depends on a measurement that does not exist yet, it says so.

---

## 1. Bottom line

1. **Cycle 2 used about 176 GPU-hours of stage time, about $925, and somewhere between $936 and $1,325 was billed** depending on whether the pod stayed on between stages. Training was two thirds of it. (Arithmetic, section 2.)
2. **The biggest loss of calendar time was not a stage at all.** Training ended 16 Nov ~2:05 AM IST and the gate finished 17 Nov 6:03 PM IST: 40 hours, of which the stages account for 15 h 20 min. About 24.5 hours are not explained by any recorded stage time.
3. **Training cost is driven by how many rows are trained, not by GPU settings.** A cycle 2 run is 104,799 rows at 3.85 GPU-seconds each. The three throughput settings in `unified.yaml` have never been measured, and no measurement supports a multiple from them. The row count has three real levers: the last 10% of the run, how many copies train per epoch, and continuing instead of restarting.
4. **The gate spends 91% of its readings on copies, and it will grow fast.** 90 of the 99 frozen test documents are copies, 10 per real policy. The plan to add real test policies multiplies this: 39 real policies with 10 copies each would take about 33 hours on three GPUs at cycle 2's speed.
5. **A safe plan is about 15% off with no decision needed, about 27% off with two decisions that are yours to take, and about half off if one A/B on copies goes well.** (Section 8.)

---

## 2. Where cycle 2's time and money went

Rate: the 4 × H200 pod at **$21 an hour** (Recorded: architecture v2.9 §14.2), so $5.25 per GPU-hour. The 3 × H200 pod's rate is not recorded; the same per-GPU rate is assumed.

| Stage | Wall clock | GPUs | GPU-hours | Cost | Share | Source |
|---|---|---|---|---|---|---|
| OCR (60,247 pages) | 3.6 h | 4 | 14.4 | $76 | 8% | Recorded, v2.9 §14.2 |
| Training (13,100 steps) | 28 h 57 min | 4 | 115.8 | $608 | 66% | Recorded, Cycle 2 report §5 |
| Checkpoint selection | 7 h 28 min | 3 | 22.4 | $118 | 13% | Recorded, v2.9 §14.2 |
| Calibration | 18 min | 3 | 0.9 | $5 | <1% | Recorded, v2.9 §14.2 |
| Gate (396 readings) | 7 h 33 min | 3 | 22.6 | $119 | 13% | Recorded, v2.9 §14.2 |
| Package | 1 min | 3 | ~0 | ~$0 | | Recorded, v2.9 §14.2 |
| **Stages together** | **47.9 h** | | **176** | **$925** | | Arithmetic |

What the bill adds to that:

- **Recorded:** the 4-GPU pod ran about 33 hours from the import to the end of training, about **$695**.
- **Arithmetic:** the three evaluation stages on three GPUs are 15 h 20 min, about **$241**.
- **Not recorded:** whether a pod was running during the other 24.5 hours of that 40-hour window. If it was, the window cost 40 h × $15.75 = **$630**, not $241.
- So cycle 2 cost between **$936** (pod stopped between stages) and **$1,325** (pod left on). The pod's billing page settles which.

Three rates that the rest of this review uses:

| Rate | Value | How it was found |
|---|---|---|
| Training | 3.85 GPU-seconds per row | Arithmetic: 13,100 steps × ~7.7 s (Recorded) × 4 GPUs ÷ 104,799 rows |
| Gate | 17 readings a minute per GPU | Recorded (`inference_core/batching_backend.py`), and it checks out: 23,276 readings ÷ (7 h 33 min × 3 GPUs) = 17.1 |
| Selection | ~30 rows a minute per GPU | Recorded (same docstring) |

Two records disagree and should be reconciled: `unified.yaml` and `batching_backend.py` say the cycle 2 gate took "~10.5 h"; architecture v2.9 §14.2 says 7 h 33 min. The 17-a-minute rate fits 7 h 33 min.

One thing the training stage hides: 28 h 57 min includes data staging. 13,100 steps at 7.7 s is 28.0 h, so about **55 minutes** went on staging before the first step (Arithmetic). The pod checklist names the cause: the epoch files (~9.6 GB) are uploaded to Blob and downloaded straight back.

---

## 3. Findings, ranked by money saved

| # | Finding | Action | Saving per cycle | Label |
|---|---|---|---|---|
| 1 | About 24.5 h between the end of training and the end of the gate has no recorded stage time. Known parts: one overheated GPU reading at half speed and holding two others idle 2–3 h; ~9.6 GB re-downloaded twice per gate with GPUs idle; page texts read one at a time. | Run the whole cycle from `scripts/full_cycle.sh` so nothing waits for a person. Stop the pod when the last stage ends. Put the GPU health check into `preflight`. | Up to **$390** and a day of calendar | Arithmetic for the ceiling ($630 − $241); the real figure is on the billing page |
| 2 | 554 of the 617 documents trained each epoch are copies (Recorded, Cycle 2 report §3). Every copy trains in every epoch (decision 2026-11-14). | One A/B: `data_mix.twins_per_seed_per_epoch: 5`. Each epoch then trains 340 documents instead of 617. | About **45% of training, ~$270**, if accuracy holds | Estimate. Accuracy effect unknown until the A/B |
| 3 | 91% of gate readings are copies (360 of 396). No setting limits copies in the frozen set. | When the eval set is frozen again for cycle 3, keep 2 copies per real policy instead of 10. | About **73% of the gate, ~$85 today**; far more as real test policies are added | Arithmetic |
| 4 | The last 10% of training bought nothing measurable: step 13,100 vs 11,790 scored 68.2% vs 68.1% on the sample and 79.2% vs 79.1% on all validation documents, and the earlier step was released. | Stop at 2.7 passes. | **2.8 h, ~$59** | Recorded scores; Arithmetic saving |
| 5 | The gate read 17 requests a minute per GPU; selection read 30 with the same engine. The fix is built (`golden_batch_documents: true`) and has never run on a pod. | Confirm on the pod, as the checklist already plans. | About **43% of the gate, ~$51** if the gate reaches selection's rate | Arithmetic on two recorded rates |
| 6 | The three throughput settings (`vit_gradient_checkpointing`, `per_device_train_batch_size`, `dataloader_num_workers`) are all at their defaults and have never been benchmarked. | Run the protocol already written in `unified.yaml`: 30 steps, one setting at a time. | Unknown. Plan on **~15%, ~$80** until `benchmark.json` says otherwise | Estimate |
| 7 | ~55 minutes of staging before step 1, on four GPUs. | Confirm the upload-then-download round trip is gone (checklist §4). | **~$19** | Arithmetic |
| 8 | Four OCR servers were 2.8× as fast as one, not 4× (Recorded). Each page cost 46% more on the 4-GPU pod. | OCR on one GPU when time allows, or measure 8 servers on 4 GPUs as planned. | **~$24** on a full re-read; nothing on a cycle that adds few documents | Arithmetic |
| 9 | Every cycle so far started from the base model. Continuing the promoted adapter with fewer passes is designed and never tried. | From cycle 4 (cycle 3 must start fresh: its prompt version changed), run the A/B written in `unified.yaml`. | Up to **two thirds of training** | Estimate |

---

## 4. Training in detail

### 4.1 What the cost is made of

- 104,799 rows over three passes, 617 documents a pass: **56.6 rows per document per pass** (Arithmetic).
- A row is one group of fields read over one window of pages in one reading mode. Every group reads every page (`configs/schema_sections.yaml`), so each page goes through the model once per group, per pass.
- A page is 1,225 image tokens (Recorded, `configs/shared/vision.yaml`, fast profile). Tokens per row are **not recorded** in any run record.

That last gap matters most. Without tokens per second, nobody can say whether the GPUs are busy or waiting. `python -m training.train --corpus <v> --out-version <v> --benchmark-steps 30` writes exactly that to `benchmark.json` (median and p90 step time, tokens per second, peak memory). It needs a few minutes on the pod. **Run it before anything else in this section.**

### 4.2 The three throughput settings

They are in `unified.yaml` under `batch:`, all `null`, with a written protocol: change one, benchmark, keep it only if the median step time falls by more than the p90 − median spread.

| Setting | What it does | What to expect |
|---|---|---|
| `vit_gradient_checkpointing: false` | Stops recomputing the frozen vision tower | The config's own note says "may save 5–10%". Estimate |
| `dataloader_num_workers: 4`, then `8` | Decodes and resizes page images outside the training process | Estimate. Only helps if the GPU is waiting on image loading, which the benchmark shows |
| `per_device_train_batch_size: 2` | Two rows per GPU per step; accumulation halves, the effective batch stays 8 | Estimate. Rows are concatenated, never padded, so the gain is small if the GPU is already full |

No measurement in the repository supports a 2× or 3× gain from these. Plan on about 15% and let the benchmark correct it.

### 4.3 Fewer rows: where the real money is

**Stop at 2.7 passes.** Recorded evidence, Cycle 2 report §4:

| Checkpoint | Passes | Sample accuracy | All validation documents |
|---|---|---|---|
| 8,646 | ~2.0 | 62.6% | not scored |
| 10,480 | 2.4 | 66.9% | not scored |
| 11,790 (released) | 2.7 | 68.1% | 79.1% |
| 13,100 | 3.0 | 68.2% | 79.2% |

The third pass as a whole was worth about 5.5 points, so two passes is too few. The last tenth was worth nothing measurable. One caution: the learning rate follows a cosine curve sized to the whole run, so a run planned for 2.7 passes is not identical to stopping a 3-pass run early. The safe form is to keep the 3-pass schedule and stop the run at the 2.7 checkpoint.

**Copies per epoch.** `data_mix.twins_per_seed_per_epoch` exists and is `null`. Set to 5, each epoch trains 63 real documents and 277 copies instead of 554: 340 documents, 55% of today's (Arithmetic). Over three passes each copy is seen 1.5 times instead of 3. Cycle 2's gain came from adding copies, so this may cost accuracy. It reverses the decision of 2026-11-14 and needs one A/B on the same corpus before it is adopted.

**Windows whose answer is empty.** Every group is asked over every page, so many rows teach "nothing for this group on these pages". Such a row costs a full read of its pages. Their share of the training rows is **not known**: nothing records it. `evaluation.validation_sample.target_state` already classifies a row as `empty` or `stated`; counting it over one epoch file takes minutes and no GPU. If the share is large, training a fraction of the empty rows each pass is a lever of the same size as the copies. The model must still see enough of them to learn to answer "nothing", so this also needs an A/B. Count first.

**Continue instead of restart.** `continued_training:` in `unified.yaml` describes the A/B: a fresh 3-pass run against a continued run with 1 pass at 5.0e-5. Cycle 3 cannot use it, because a new prompt version forces a fresh start. It is the largest lever from cycle 4 on.

### 4.4 Checkpoint writes

A resume checkpoint is ~1.8 GB (Recorded, `unified.yaml`) and goes to the network volume (`artifact_registry/paths.py: staging_root`). On four GPUs the save interval is not the configured 70 steps: `training/train.py: _checkpoint_cadence` multiplies it by the GPU count, and cycle 2 saved every **262 steps** (Recorded, Cycle 2 report §4). That is 50 saves and **about 90 GB** per run (Arithmetic), not several hundred. How long each write takes is not recorded. The benchmark's p90 − median spread on a real run would show it. This is a low priority until measured.

---

## 5. Evaluation in detail

Selection and the gate together are 26% of GPU-hours and 15 hours of wall clock.

### 5.1 The gate reads copies ten times for every real policy

- The frozen set is 99 documents: 9 real, 90 copies (Recorded).
- Each is read four times: three reading modes plus a repeat for run-to-run agreement. 99 × 4 = 396 readings.
- `served_field_match` and `real_ocr_plus_image_accuracy` are scored on the real documents only (`evaluation/gating.py`). The copies feed the mixed three-mode figures, the per-field error table and the consistency check.

Ten copies of one layout tell far less than ten different layouts. Keeping two per real policy still gives the consistency check and most of the per-field table, at 27 documents instead of 99.

This matters much more for what comes next. The decision of 2026-11-25 calls for a floor of real test policies (about 39 for a bound within 5 points, about 107 within 3). At cycle 2's gate speed on three GPUs (Arithmetic):

| Real test policies | With 10 copies each | With 2 copies each |
|---|---|---|
| 9 (today) | 7.5 h | 2.1 h |
| 39 | 33 h | 8.9 h |
| 107 | 90 h | 24.5 h |

There is no setting for this today. It is a choice made when the set is frozen, and cycle 3 is already freezing a new set because of the split fix. Changing the set changes the yardstick, so it should be done once, now.

### 5.2 Two settings that already exist

Both are in `unified.yaml`, both at 1.0, both part of the yardstick, so they too belong at the re-freeze:

- `golden_noisy_share`: the share of the set read in the corrupted-text mode. Production does not read this mode.
- `run_to_run_share`: the share read a second time.

At 0.25 and 0.5 a document is read 2.75 times instead of 4: **31% fewer readings** (Arithmetic).

### 5.3 The engine waits for the slowest answer

Selection, calibration and the gate use vLLM in-process through `LLM.chat` (`inference_core/model_runner.py`). A call ends when its longest answer ends. Recorded in `configs/inference/vllm_serving.yaml`: at 32 rows a call, about one call in four waited ~140 s on one long answer with the GPU nearly idle, about 25% of an earlier run's selection time. The answer so far has been larger calls, longest answer first.

A served vLLM does not have this problem: it starts the next request the moment one finishes. The code already has that path (`OpenAIChatBackend`; `golden_documents_in_flight` is written for it), and the shadow check uses it. Running selection and the gate against one served vLLM per GPU, with a few dozen requests in flight, would remove the waiting and would measure the model exactly the way production serves it. The gain is an Estimate; one gate run on each path measures it.

### 5.4 Selection

- Recorded: 7 h 28 min on three GPUs, 22.4 GPU-hours.
- Arithmetic: it generated about 22,600 rows (5 candidates × 400; 2 finalists × 7,722; the repeat of the image-only third). The 7,722 is taken from the calibration record, which reused all 7,722 answers, so the finalists' pass read every validation row. At 30 rows a minute per GPU that is 12.6 GPU-hours.
- So about **10 GPU-hours of selection were not generation**. The selection record reports what each generation pass cost; that record, which is in Blob and not in this repository, says where the rest went.

The second finalist's full pass is 46% of the rows (Arithmetic). In cycle 2 the two finalists were 0.06 points apart on the sample and 0.1 apart on all validation documents. When finalists are that close, either is a sound release. An option, which changes the decision of 2026-10-24: when the sample cannot separate them, take the one that invents fewer values on the sample and score only that one in full. Calibration then reuses its answers as it does today.

---

## 6. OCR and the pod

**OCR.** Recorded on 2026-11-14: one MinerU server reads ~1.7 pages a second; four servers on four GPUs read ~4.7, which is 2.8×. The checklist adds that GPU and CPU were mostly idle at that rate. So:

- The whole corpus on one GPU: 9.8 h, $52. On four: 3.6 h, $76 (Arithmetic). Four GPUs buy 6 hours for $24.
- Eight servers on four GPUs is built and unmeasured (checklist §3b). Worth measuring before the next full read.
- A document already read is not read again ("a corpus already read starts nothing", README). Relabelling does not need new OCR. On a cycle that adds few documents this stage is nearly free.

**GPU health.** One card at 84–88 °C read at about half speed in cycle 2 (Recorded). The check is an operator step today, not in the code (v2.9 §14.2). Putting `nvidia-smi` temperature, power and clock checks into `orchestration/preflight.py`, failing on a throttled card, costs little and would have saved several GPU-hours and a pod change.

**Idle time.** Nothing stops the pod when work ends. `pod_run.sh` mails when a log is silent for 15 minutes, but the pod keeps billing $21 an hour. Two cheap guards:

- The last line of `full_cycle.sh` stops the pod (for example `runpodctl stop pod $RUNPOD_POD_ID`; confirm it works on your pod image).
- A watchdog: no tmux job and no GPU use for 15 minutes, then notify and stop.

**A budget line.** Each stage already records its wall time (`pipeline_dag._timed`). Multiplying by GPUs and the rate, and writing `gpu_hours` and `cost_usd` into the run manifest, makes the next review a lookup instead of a reconstruction. The cycle 2 training wall clock and loss curve exist only in the pod log (Cycle 2 report §5), so add the benchmark's figures (tokens per second, peak memory) to the manifest too. A `max_gpu_hours` in `orchestration/config/pipeline.yaml` that refuses a run projected over it is a small addition.

**A cheaper card for evaluation.** Training needs the H200's memory: 99 GB peak at the largest cap (Recorded, `sequence.yaml`). Selection, calibration and the gate only serve an 8B model and fit in 80 GB. If evaluation runs on its own pod again, as it did in cycle 2, an H100 SXM has the same compute; RunPod's list prices are $4.39 against $5.29 an hour on Secure Cloud ([runpod.io/pricing](https://www.runpod.io/pricing), read 30 Nov 2026; other RunPod pages show other figures, so check the console). That is 17% off the evaluation stages, about $40 at cycle 2's volume. Not worth a pod change on its own.

---

## 7. Serving speed

Out of the training bill, but it sets what production costs per document.

- Target: a 200-page scan's fields in 120 s on one H100 (decision 2026-10-24).
- Last measurement (Recorded, v2.9 §14.4, v3 on a pod, 2026-11-12/13): a 224-page policy's fields in **485 s** with vLLM's image cache off and **400 s** with it on. The target is missed by more than 3×.
- MinerU is not the cause. Fields first reads at most 40 cited pages (`fields_first.verify_page_budget`), about 24 s at 1.7 pages a second (Arithmetic). The time is the model reading the page images.
- The image cache is off in the shipped settings (`mm_processor_cache_gb: 0`) because of a vLLM 0.11.0 fault that leaves the server answering nothing after one rejected request. That costs about 18% of the time on that document (Arithmetic: 485 vs 400). A vLLM release without the fault gives it back.
- No time budget is set until the speed fixes of 2026-11-20 are measured on a pod (decision 2026-11-25). That measurement is the next step, not more tuning.

If the measured time is still far over, the largest remaining lever is the model's size. The base model has never been compared with a smaller one. One run of Qwen3-VL-4B on the same corpus and the same frozen set would show whether the smaller model holds accuracy. If it does, training, evaluation and serving all get cheaper together; if it does not, the choice of 8B has a measured reason. The cost is one training cycle. This is an experiment for after cycle 3, not a recommendation to switch.

---

## 8. What a cycle can cost

Starting point: 176 GPU-hours, $925, 47.9 h of stage time (cycle 2).

| Plan | What changes | GPU-hours | Cost | Stage time on 4 GPUs |
|---|---|---|---|---|
| Cycle 2 as run | | 176 | $925 | 47.9 h (on 4 then 3 GPUs) |
| **A. No decision needed** | Staging round trip gone; throughput settings at an assumed 15%; gate at selection's rate | 148 | **$777** (−16%) | ~37 h |
| **B. Two yardstick and schedule choices** | A, plus stop at 2.7 passes, plus 2 copies per real policy in the frozen set | 129 | **$677** (−27%) | ~32 h |
| **C. One A/B on copies goes well** | B, plus 5 copies per seed per epoch | 90 | **$470** (−49%) | ~22 h |

How each line is built (Arithmetic on the figures in section 2):

- A: training without staging is 28.0 h × 4 GPUs = 112.1; 112.1 ÷ 1.15 = 97.5; gate 22.6 × 17 ÷ 30 = 12.8; OCR, selection and calibration unchanged.
- B: training 97.5 × 0.9 = 87.7; gate 12.8 × 27 ÷ 99 = 3.5.
- C: training 87.7 × 0.551 = 48.3.

What is not in the table, because nothing measures it yet: selection's 10 GPU-hours of non-generation time, the served-engine path, the empty-window rows and continued training. Each would lower the figures further. The idle window (finding 1) is on top of all of them: a cycle that runs unattended and stops its pod saves that money whatever plan is chosen.

Plan A's 15% is an assumption. One benchmark replaces it with a number.

---

## 9. Checked and not recommended

Ideas that look like savings and are not, with the reason.

| Idea | Why not |
|---|---|
| Lower the 32,768-token limit per task to speed training | The limit is only a ceiling. ms-swift takes one value, and a row over it is refused, not padded up to it (`padding_free: true`, one row per device). A short row already costs its own length. Per-task limits already exist in `configs/shared/sequence.yaml`. A row gets cheaper only if it holds fewer pages or fewer pixels |
| Move checkpoints to local disk to remove hundreds of GB of writes | The writes are about 90 GB a run, not hundreds (section 4.4), and their time cost is unmeasured. Measure before moving them: the container disk is wiped when the pod stops, so local resume points are a risk to weigh against a gain nobody has seen |
| Train 2.5 passes | Step 10,480 (2.4 passes) scored 66.9% against 68.1% at 2.7. The evidence supports dropping the last tenth, not more |
| Give copies their generator's text and skip OCR for them | It reverses the decision of 2026-10-27: the text the model reads is MinerU's reading of the page image, in training and in serving alike. It also saves little, because a document is only read once (section 6) |
| Score the second finalist only when the first is uncertain on the sample | In cycle 2 the sample could not separate them (0.06 points), which is exactly when both are scored today. A saving here needs a change of rule, as in section 5.4, not a different test |
| Community Cloud at $3.59 an hour | Refused by the project's own condition: Secure Cloud only for anything that touches documents, corpora or models (v2.9 §14.1) |
| More GPUs | Four gave four times the step rate (32.7 s to ~7.7 s a step, Recorded), so they shorten the run at the same total cost. They do not make a cycle cheaper |

---

## 10. Not speed, but it decides whether the spend buys anything

Three points, kept short because they are outside the scope, and each is already known to the project.

1. **Cheapest points first.** Cycle 2 cost about $40 per accuracy point (23.8 points for roughly $940 or more). The next points are in a handful of fields at or near 0% (`coverages[].form_refs` at 2.3% over 1,420 scorings, Recorded). Scoring the stored answers again on a laptop, with the serving fixes of 2026-11-20, already moved served accuracy from 0.7778 to 0.8089 with no GPU (Recorded, v2.9 §15). Label rules, scoring and serving fixes should be exhausted before a GPU is rented for the same fields.
2. **Nine real test policies cannot show a 2-point change.** Recorded in the decision of 2026-11-25: served 0.778, one-sided 95% lower bound 0.671, and about 39 real policies are needed for a bound within 5 points. Until then, an A/B that claims "accuracy held" (copies per epoch, empty windows, a smaller model) can only be trusted for large differences. This limits how fast the savings in section 4.3 can be proven.
3. **More real test policies make the gate dearer** unless copies in the frozen set are capped (section 5.1). The two changes should be made together.

---

## 11. Order of work

Before cycle 3 starts (no GPU, or minutes of it):

- [ ] Read the pod billing for 14–17 Nov and write down what cycle 2 really cost.
- [ ] Count empty-answer rows in one cycle 2 epoch file.
- [ ] Decide copies per real policy in the new frozen set, and `golden_noisy_share` / `run_to_run_share`, before freezing.
- [ ] Add the GPU health check to `preflight`; add the pod stop to the end of `full_cycle.sh`.
- [ ] Write `gpu_hours`, `cost_usd` and the benchmark figures into the run manifest.

On the pod, before the long run:

- [ ] `--benchmark-steps 30`, then the three throughput settings one at a time.
- [ ] Confirm the staging round trip, the gate re-download and the one-document-at-a-time gate are gone (checklist §2 and §4).
- [ ] Measure 4 against 8 OCR servers.

During cycle 3:

- [ ] Run it through `full_cycle.sh`, unattended, and let it stop the pod.
- [ ] Keep the 3-pass schedule; decide from this run's checkpoints whether the last tenth is again worth nothing.

After cycle 3:

- [ ] A/B: 5 copies per seed per epoch, same corpus.
- [ ] One gate run through a served vLLM against the in-process engine.
- [ ] Cycle 4: the continued-training A/B already written in `unified.yaml`.
- [ ] Qwen3-VL-4B on the same corpus and frozen set, if the serving-time measurement is still far from 120 s.

---

## Appendix: figures and their sources

| Figure | Value | Source |
|---|---|---|
| Pod rate | $21/h for 4 × H200 | Architecture v2.9 §14.2 |
| Cycle 2 pod time to end of training | ~33 h, ~$695 | Architecture v2.9 §14.2 |
| OCR | 60,247 pages, ~3.6 h; 1.7 pages/s one server, 4.7 four | Architecture v2.9 §14.2 |
| Training | 13,100 steps, ~7.7 s a step, 28 h 57 min with staging | Architecture v2.9 §14.2; Cycle 2 report §5 |
| Selection, calibration, gate, package | 7 h 28, 18 min, 7 h 33 (396 readings), 1 min, on 3 × H200 | Architecture v2.9 §14.2 |
| Cycle finished | 17 Nov 2026, 6:03 PM IST | Architecture v2.9 §14.2 |
| Rows | train 104,799; validation 7,722; test 17,457 | Cycle 2 report §3 |
| Documents per epoch | 617: 63 real, 554 copies | Cycle 2 report §3 |
| Frozen test set | 99 documents, 9 real | Cycle 2 report §2 |
| Checkpoint interval | every 262 steps; ~1.8 GB each | Cycle 2 report §4; `unified.yaml`; `train.py: _checkpoint_cadence` |
| Gate and selection rates | ~17 and ~30 requests a minute per GPU | `inference_core/batching_backend.py` |
| Serving time | 224 pages: 485 s cache off, 400 s on | Architecture v2.9 §14.4 |
| Peak training memory | 99 GB at 32,768 tokens | `configs/shared/sequence.yaml` |
| Lower bound on 9 real policies | 0.671; ~39 / 107 / 241 policies for 5 / 3 / 2 points | Decision 2026-11-25 (real test policies per line) |

**What this review could not check.** The run manifests, selection record, gate reports and pod logs are in Azure Blob and on the pod, not in the repository; figures from them are taken as the reports quote them. The code fixes listed in the pod checklist were read, not run. Every Estimate above stays an estimate until the measurement named beside it is taken.
