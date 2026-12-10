# A manual command to retrain on exactly what is failing — no automatic trigger

- **Date:** 2026-12-10
- **Decided by:** the user. Requirement: build the mechanism to retrain a checkpoint on
  the fields/lines it is failing, so a poor result does not mean training from scratch —
  but **not automatically**. The user reads the result, decides whether to retrain, and
  runs one command by hand. Clarified same day: the weakness is not always one field or
  one LOB — it can be a whole **section** (business-meaning group, e.g. "coverages",
  "premium"), so a third, section-level lever was added at the user's explicit
  instruction ("I need to build as a precaution, so build it properly") after an initial
  recommendation to wait for real cycle-3 error data.
- **Where it is written:** this file; `training/corpus_view.py` (`_hard_settings`,
  `_rehearsal_settings`, `materialize`, `in_section`, `holds_section`, `section_fields`);
  `training/train.py` (`train`, the CLI flags, `_comma_separated_names`);
  `configs/training/unified.yaml` (`hard_examples.sections`);
  tests in `tests/test_review_rehearsal_and_mix.py`.

## What already existed (built, but hand-edit-the-config only)

Two field/line-targeted retrain levers were already fully wired end to end in the
training config (`configs/training/unified.yaml`), reading a prior run's validation
errors — but reachable only by editing the YAML file before running `--continue-from`,
with no single command and no per-run override:

- **`hard_examples.top_fields`** (field-level) — repeats, every epoch, the training
  windows holding the N fields with the highest validation error rate on a prior run
  (the direct parent when continuing, or the currently promoted release when training
  fresh). Written by checkpoint selection to `validation_errors.json`
  (`artifact_registry/paths.py:473`), read by `training/corpus_view.py` (`hard_fields`,
  `target_fields`).
- **`continued_training.rehearsal_weight_by_line_errors`** (line-level, continued runs
  only) — scales each line's share of rehearsed old documents by that line's
  validation error rate on the parent run, so the lines it got most wrong rehearse more
  (`training/corpus_view.py` `plan_rehearsal`, `_line_shares`).

## What this change adds

Six CLI flags on `training.train`, each a **manual, per-run override** of the above.
The config file on disk is never changed, and nothing above the user's own command
line decides to use them — no gate hook, no script watches a score and retrains on
its own:

```
--retrain-weak-fields N            # override hard_examples.top_fields for this run
--retrain-weak-max-repeat N        # override hard_examples.max_repeat (default 2)
--retrain-weak-min-values N        # override hard_examples.min_values (default 30)
--retrain-weak-sections NAME,NAME  # override hard_examples.sections for this run
--rehearsal-weight-by-line-errors  # override continued_training.rehearsal_weight_by_line_errors
--rehearsal-old-share SHARE        # override continued_training.rehearsal_old_share
```

`--retrain-weak-sections` is the new, third lever: it names whole **sections** by
field-path prefix (e.g. `coverages,premium` — matches `coverages`, `coverages[].limit`,
`coverages.deductible`, but not `coverages_summary`; see `training/corpus_view.in_section`).
Every field under a named section is aggregated into one combined error rate
(`training/corpus_view.section_fields`), so a section that is weak through many mildly
wrong fields, none individually a top offender, is still named and repeated. It shares
`--retrain-weak-max-repeat`/`--retrain-weak-min-values` with `--retrain-weak-fields` (one
budget, not two) and may be combined with it in the same run — a window repeats if it
holds a wanted field **or** a wanted section. A name that matches no field in the
validation-errors record (most likely a typo) is not an error; it is recorded under
`sections_unmatched` and logged, so it is visible rather than silently doing less than
asked.

The last two need `--continue-from` (rehearsal only applies to a run that continues an
adapter); `train()` raises `TrainingError` immediately if they are given without it.
`--rehearsal-weight-by-line-errors` also needs a resolved rehearsal share (this flag's
`--rehearsal-old-share`, or the config's `continued_training.rehearsal_old_share`) —
without one it is refused up front rather than silently training the whole run with no
rehearsal applied (code review finding, fixed same day: see "Found during review" below).

Example — after judging checkpoint `extractor-v5` unsatisfactory on, say, `gl` and
`wc`, retrain weighted toward what it got wrong, continuing from it rather than from
scratch:

```bash
python -m training.train --corpus v6 --out-version v6b \
    --continue-from adapters/scope/policy/v5/checkpoint-best \
    --retrain-weak-fields 5 --retrain-weak-max-repeat 3 \
    --rehearsal-weight-by-line-errors --rehearsal-old-share 0.4
```

## The decision

Build the manual command only. No automatic trigger. The user reads the gate /
`scripts/sort_gate_errors.py` output, decides whether a result is unsatisfactory, and
if so runs one of these flags themselves. The config's shipped defaults are untouched
(both levers still ship off); a run with no overrides is byte-for-byte what it always
was — proven by the full test suite (6993 passed, 0 failed) after this change.

## Found during review, fixed same day

A code review (`/code-review`) found that `--rehearsal-weight-by-line-errors` alone,
with the shipped config's `continued_training.rehearsal_old_share` still `null`,
passed every guard, ran the entire training job, and left `view.rehearsal == {}` with
**no error and no log line** — the flag silently did nothing on a paid GPU run,
contradicting its own documented precondition. Fixed by resolving the effective share
(the CLI override or the config's own value) in `train()`'s guard and refusing up
front when neither is set. Verified with a new test
(`test_train_refuses_weighting_with_no_share_anywhere_rather_than_silently_no_op`);
full suite re-run green (6994 passed, 0 failed).

## Options refused

- **An automatic "if the gate scores under 95%, retrain weak fields" loop** — refused;
  the user explicitly wants to decide and run it by hand, not have it trigger itself.
- **Retraining at the level of individual weights** ("retrain only the failing portion
  of the weights") — not attempted, and not safely buildable: a LoRA/transformer's
  weights are not separable by field or line, so there is no "part of the weights"
  responsible for one field to reopen. The field/line/section levers above are the real
  equivalent — more training attention on what failed, without training from scratch —
  and are what was built.
- **Waiting for real cycle-3 error data before building the section lever** — this was
  the initial recommendation; the user explicitly overrode it ("I need to build as a
  precaution, so build it properly"), so it was built now rather than deferred.
- **A second, independent repeat budget for sections** — refused in favor of one shared
  `max_repeat`/`min_values` and one combined `holds()` check (field OR section); two
  budgets would double the config surface for a lever that is, mechanically, the same
  "repeat the window" trick naming what's weak two different ways.

## What would reopen it

- The user asking for the trigger to become automatic (e.g. wired into the gate or a
  post-training step).
