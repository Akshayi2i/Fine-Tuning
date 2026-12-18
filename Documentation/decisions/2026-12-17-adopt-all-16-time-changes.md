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
