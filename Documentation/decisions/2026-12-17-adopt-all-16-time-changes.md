# Adopt all 16 time changes for cycle 3

- **Date:** 2026-12-17
- **Decided by:** the user, after the review of 17 Dec and the explanation of each change's expected negatives
- **Where it is written:** Documentation/Review Docs/Cycle 3 run time - summary 2026-12-17 (all 16 adopted).xlsx
  (each change, its expected negatives, mitigation and saved hours); `batch.share_page_reading: true` in
  configs/training/unified.yaml

## The decision

All 16 changes of the cycle 3 time review are adopted, 12 and 13 in their full versions:

| # | Change | State on 17 Dec (18 Dec: see below) |
|---|---|---|
| 1 | Line-specific question merged into forms (3 questions a window) | Built, on. The main app must ship the same three questions in the same release |
| 2 | Blank-answer rows in 1 of 3 passes | Built, on (`data_mix.blank_rows_every_n_epochs: 3`) |
| 3 | Each copy in 1 of 3 passes | Built, on (`data_mix.twins_every_n_epochs: 3`) |
| 4 | Selection and test on real policies only | Built, on |
| 5 | Damaged-text test on a quarter of the test | Built, on (`golden_noisy_share: 0.25`) |
| 6 | Read each window's pages once | Built, **on since 17 Dec**; the GPU check must still PASS before the full run |
| 7-11 | No FP32 cast, selective checkpointing, Liger kernel, cached position tables, parallel image preparation | To build; each has a check before the run |
| 12 | One finalist, read once, picture only | To build (full version) |
| 13 | Test read once, picture only | To build (full version) |
| 14 | Drop copy windows that repeat the original's answer or hold fewer than 3 values | To build |
| 15 | Remove repeats, author notes and main-details code meanings from the instructions | To build; the main app must ship the same text |
| 16 | H200 SXM instead of NVL | Counted only after a 30-step speed test |

## The risk accepted

A small loss of accuracy is expected from 2, 3, 12, 14 and 15 (12: 0.8 point measured in cycle 2). With 74 real
test policies, the final test shows a drop only above about 3.6 points, so such a loss is not expected to be
visible. With 13 in full, the release's "same answer twice" score and the text-route score are not measured;
how the gate treats the missing consistency figure is to be settled when 13 is built.

This sets aside, for these changes, the standing rule of 2026-11-30 that no step may risk accuracy.

## Time

One full run (training, selection, test), calculated from the one measured speed (20.28 s a step, 1 x H200 NVL):
22.7-29.2 h on 1 x H200, 8.1-11.7 h on 4 x H200; 34.6-41.0 h and 11.1-14.5 h if change 6 fails its GPU check.
Not measured; the workbook's notes give the arithmetic.

## What would reopen it

The made-up-value rate on the 74 real test policies above v4's 1.2%, the score on the seen-layout test policies
below v4's, or the main app unable to ship 1 or 15 in the same release.

## 18 December: the "no impact" changes built

Built on the laptop, in the order of the workbook's "No Impact" rows (4, 5, 7, 8, 9, 10, 11, 13, 16); 4 and 5
were built already, 16 is a GPU choice, not code. Nothing of this has run on a GPU yet.

| # | Built as | Switch | Check before the full run |
|---|---|---|---|
| 7 | `training/swift_plugins/fideon_speed.py`: the LoRA layers keep 16-bit inputs under autocast | `speed.lora_inputs_16bit: true` | 30-step benchmark vs today's setup run twice (`scripts/compare_benchmarks.py`) |
| 8 | Same plugin: each step recomputes only the layers memory needs (limit 85% of the card) | `speed.recompute_only_what_memory_needs: true` | Same, and peak memory under 88% (`--peak-share 0.88`) |
| 9 | Same plugin: Liger 0.6.5 RoPE and RMSNorm for Qwen3-VL (not the fused loss) | `speed.liger_kernel: true` | Same as 7 |
| 10 | Same plugin: page-position tables kept per page size (32 sizes) | `speed.cache_vision_positions: true` | Cached equals rebuilt, bit for bit (tests/test_speed_model.py) |
| 11 | `inference_core/engine_slots.py`: 3 reading engines a GPU for selection, calibration and the gate, each 0.30 of the card, started one at a time | `evaluation.engines_per_gpu: 3` | 400 validation rows read with 1 and with 3: same answers within the normal gap, less time |
| 13 | The test reads image_only once (`evaluation.golden_modes: [image_only]`, `run_to_run_check: false`) | as named | None: it is a choice of what to measure |

**The user's choices (18 Dec):**

- **Ship the switches on** (like change 6). Each check must PASS before the full run; a FAIL sets that switch
  to false (11: to 1). The switches are not part of the run's fingerprint, so changing one does not block a resume.
- **Change 13: keep flagging.** The three scores the test no longer measures (same answer twice, text+picture,
  damaged text) are flagged by the gate on every release (`evaluation/gating.py` `_flag_switched_off`). Without
  that code, two of them would not have been flagged when no earlier release had measured them either: the
  gate counts a score missing on both sides as nothing to compare (same answer twice and text+picture are
  `CONDITIONAL_METRICS`, required only when the previous release measured them: `evaluation/gating.py:137-170, 874`).

The run-time figures above were calculated before any of 7-11 was measured; they change only when the checks
give numbers.

## 18 December, later: changes 2, 3, 14 and 15 taken out

- **Decided by:** the user, after the review "6 LLM And Gemini" (the two parts of that document are the same text).
  It answered "No" to 2, 3, 14 and 15.
- **Why (the review's reasons):**
  - 2 and 3: with 74 real test policies, a loss under about 3.6 points cannot be seen, so both are a bet that cannot be checked.
    2 also touches made-up values, where v4 has the least room to spare (1.2%). 3 cuts the repetition of the copies,
    which are 78% of the questions, and new layouts are the model's weak spot (v4: 0.878 seen, 0.697 unseen).
  - 14: it removes blank examples again, on top of 2.
  - 15: it takes the coverage-code meanings out of the main-details question, and nothing in the decoder stops an invented code.
- **What changed:** `data_mix.twins_every_n_epochs` and `data_mix.blank_rows_every_n_epochs` in
  configs/training/unified.yaml go from 3 to null. Every twin and every blank-answer row trains in every epoch again,
  as decided on 14 Nov. 14 and 15 were never built, so there was nothing to undo.
- **Time:** the workbook's "Recommended release run" row: 78.3-97.3 h on 1 x H200 ($414-515), 25.8-34.0 h on
  4 x H200 ($546-720), calculated, not measured. This assumes 6-11 pass their checks; if 6 fails, about 127-146 h and
  38-46 h.
- **Not changed by this:** the review's other points (keep the second test reading on all 74 policies; stricter checks
  for 7 and 9; SXM only at the NVL price) are not acted on yet.

## 18 December, later still: change 13 in part only; stricter checks for 7 and 9

- **Decided by:** the user ("fix change 13 and the 7 and 9 checks first"), following the same review.
- **Change 13, part only** (configs/training/unified.yaml):
  - `run_to_run_check: true`, on every test policy (`run_to_run_share: 1.0`): the only check that tells a bad
    run from a noisy one (the review). The gate measures `run_to_run_agreement` again.
  - `golden_modes` unset: every mode is read again. The damaged-text reading on a quarter (`golden_noisy_share:
    0.25`, change 5 as adopted) and the text+picture reading on a quarter: new setting `golden_ocr_share: 0.25`
    (evaluation/golden_eval.py `golden_ocr_share`, `reads_in_mode`; part of the yardstick when below 1.0).
  - Nothing is flagged as unmeasured any more (`switched_off_metrics()` is empty). The full version can still be
    set (`golden_modes: [image_only]`, `run_to_run_check: false`) and is then flagged as before.
- **Checks for 7 and 9** (scripts/compare_benchmarks.py, runbook §3): 200 steps a run instead of 30 (fewer
  cannot be judged: exit 2), the same seed (42) and rows; and a steady-drift test besides the gap test: the
  candidate's average signed difference from today's two runs must be within 3 standard errors of 0 (3 is a
  chosen limit). Five 200-step runs: about 5.6 h on one H200, about 2.3 h on four (calculated, not measured).
  Not built: the review's short evaluation slice (a benchmark run saves no adapter).

## 18 December, night: one command for the change-11 check

`scripts/check_engine_counts.py` reads selection's 400-question sample of one finished checkpoint with one engine a GPU,
three, and one again, and gives PASS (exit 0), FAIL (1) or cannot compare (2): no more new answers than the two
one-engine runs differ on, field score and made-up rate inside their normal difference, and faster. It replaces the
runbook's by-hand comparison, whose pass rule had no second run of the same setting to compare with. Tested on
made-up passes (tests/test_check_engine_counts.py); never run on a GPU.
