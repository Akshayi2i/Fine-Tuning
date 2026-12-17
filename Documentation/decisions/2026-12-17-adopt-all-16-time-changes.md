# Adopt all 16 time changes for cycle 3

- **Date:** 2026-12-17
- **Decided by:** the user, after the review of 17 Dec and the explanation of each change's expected negatives
- **Where it is written:** Documentation/Review Docs/Cycle 3 run time - summary 2026-12-17 (all 16 adopted).xlsx
  (each change, its expected negatives, mitigation and saved hours); `batch.share_page_reading: true` in
  configs/training/unified.yaml

## The decision

All 16 changes of the cycle 3 time review are adopted, 12 and 13 in their full versions:

| # | Change | State on 17 Dec |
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
