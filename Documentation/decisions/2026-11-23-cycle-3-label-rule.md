# Cycle 3 label rule

- **Date:** 2026-11-23
- **Decided by:** the user (recorded in architecture v2.9 §0e)
- **Where it is written:** Documentation/Architecture/finetuning-architecture-v2.9.docx §0e and the sections it names

## The decision

One shape per value in the training golds’ parsed values: a whole amount or number written whole (1250.0 → 1250), a free-text set value printed in capitals written in title case; raw stays as printed (§7c)

## Changed 2026-12-04: capitals are no longer title-cased

- **Decided by:** the user, in the extraction review of 2026-12-04 (commit cb874b8).
- **What changed:** the second half of the rule is withdrawn. A value printed in capitals keeps its capitals in
  the gold's parsed value ("CORPORATION" stays "CORPORATION").
- **Why:** every field the title-casing reached is shown to the model as text, and the prompt tells the model to
  copy text without changing its capitals. The gold taught the opposite of the prompt.
- **Still in force:** a whole amount or number is written whole (1250.0 -> 1250).
- **Where it is written:** `data_pipeline/ingestion/label_rules.py`, `normalise_value_shapes`.

## Options refused

Not recorded when it was decided.

## What would reopen it

Not recorded when it was decided.
