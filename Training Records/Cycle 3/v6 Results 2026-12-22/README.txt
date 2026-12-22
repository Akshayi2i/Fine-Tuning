FideonSLM - Cycle 3: v5 vs v6, results and error study, 22 Dec 2026
====================================================================

What was compared
    The same 143 real policies (71 validation + 72 test, originals only), read as production reads them
    (page images only, held to the stored page text), scored by the same code, on ace-h200 (4 x H200).
    v5 = checkpoint-22048 (the released v5). v6 = checkpoint-3264 (v6's chosen checkpoint).
    v6 was read with v5's calibrators: v6 had no release of its own when it was read.
    v6_glued4 = v6 read again with the serving switch printed_values.glued_min_chars = 4 (a value stuck to the
    word beside it in the page text counts as printed). The live setting stays off.
    v5 numbers: testing run "v5-629" (21 Dec, commit d8b12a2). v6 numbers: 22 Dec, commit ca3a022.
    Between the two commits only the training-data leave-out list changed; no reading or scoring code.

Files (ids, lines, scores and counts only - no policy value)
    by_split.csv            mean field match per policy, and the gate's error classes, per model and split
    by_split_line.csv       the same per line of business (lines rest on 1-17 policies: indicative)
    per_document.csv        every policy: its score and error counts for each model
    by_group.csv            errors per field group (coverages, forms_and_endorsements, premium, ...)
    top_error_fields.csv    the fields with most errors, per line, with how often each was in the training answers
    error_fields_vs_training_values.csv   errors per field against values of that field in v5 / v6 training
    validation_errors_by_group_mode_line.csv   selection's own window-level validation errors (chosen checkpoints)
    checkpoints.csv         every checkpoint compared in selection, both runs, and the one chosen
    training_rows_by_line.csv / training_rows_by_section.csv   what each model trained on (rows, documents)

Error classes (the gate's own, training/vit_gate.py classify_error)
    omission          nothing written where the answer key has a value
    schema_reasoning  a wrong value; mostly a value read right and put in the wrong field or row
    invented          a value the answer key holds nowhere
    perception        a near-miss on the expected text (a misread character)

Main results
    Test:        v5 92.15%   v6 92.18%   v6 + glued switch 92.75%
    Validation:  v5 91.01%   v6 91.51%   v6 + glued switch 92.32%
    v6 vs v5: 50 policies better, 55 worse, 38 the same. Glued switch vs off: 63 better, 5 worse, 75 the same,
    no line lower, invented values unchanged (test 158 -> 157).

Where it came from
    The raw files (answers with policy values) are on the laptop in data/vm_save_2026-12-22/ (git-ignored,
    never shared). The scripts that made these tables: data/vm_save_2026-12-22/error_study.py and
    build_results_pack.py.

The formal final test (gate), both models (22 Dec 2026, v6 with its own calibrators, glued switch off)
    gate_v5_v6.csv               every gate measure, v5 and v6, with its floor
    gate_by_line_v5_v6.csv       field accuracy per line on the frozen 72 test policies (the worst-line measure)
    gate_error_classes_v5_v6.csv the gate's error classes per reading mode
    served field match: v5 92.13%  v6 92.47%. Both NOT passed (flagged, promotable by a named person) on one
    gate only: worst line, recreational vehicle (2 test policies): v5 69.12%, v6 67.59%, floor 85%.
    v6 is saved to Azure (adapter, reports, release). Nothing was promoted.
