# Forms keep their building; rating rows with different descriptions stay apart

- **Date:** 2026-12-07
- **Decided by:** the user (went with the recommendation after the boppr perfect-answer trace), implemented without
  changing the client's schema
- **Where it is written:** `common/model_view.py` (`MODEL_ONLY_FIELDS`, `UNIT_NUMBER_LINKS`),
  `data_pipeline/dataset_builder/policy_windows.py` (`with_unit_numbers`), `serving/policy_merge.py`
  (`link_unit_numbers`, `_unit_numbers_differ` in the forms dedupe, `_descriptions_differ` for rating rows),
  IMPL-05, `tests/test_form_building_numbers.py`, `tests/test_premium_vehicle_numbers.py`. It reuses the mechanism
  of [Premium lines keep their vehicle](2026-12-07-premium-lines-keep-their-vehicle.md).

## The decision

1. **Forms.** A form the gold links to one building is taught with the building's printed number
   (`building_number`), a field the model view adds to `Form` on a line whose schema has a buildings table (BOP
   property, BOP GL, dwelling fire, homeowners and the other lines with buildings). The client's schema is not
   changed. In the merge, two copies of the same form number and edition stay apart when both state a building
   number and the numbers differ; the number then becomes the client's `applies_to` link and is removed. A number
   naming no building, or several, links nothing and is reported as a dangling reference. A form for the whole
   policy carries no number and dedupes as before.
2. **Rating rows.** Two `rating_exposures` rows with the same class code, location and rating component stay
   separate only when both state a class description and the two clearly differ (after text normalising, neither
   starts with the other). A missing or cut-short description still joins its row.

## Why

The perfect-answer test (every cycle 3 gold turned into window targets, merged as serving merges, and scored) put
boppr at 0.9716 and traced the loss to two causes:

- **Forms folded across buildings.** The forms group does not read the buildings, so a form's building link is left
  out of its target by design (`common.schemas.cross_group_references`), and the merge then joined copies that
  differ only by building. One policy's 34 forms served as 27 (SF-27A listed for buildings 1, 2 and 3 became one
  row).
- **Rating rows folded across descriptions.** Rows sharing the code, location and component but with different
  class descriptions were joined into one.

Measured on every policy of the cycle 3 preview bundles with the final code, mean per policy (2026-12-07):

| Line | Policies | Before | After |
|---|---|---|---|
| boppr | 154 | 0.9716 | 0.9889 |
| wc | 121 | 0.9274 | 0.9274 |
| bopgl | 88 | 0.9858 | 0.9858 |
| dwelling_fire | 44 | 0.9965 | 0.9965 |
| auto | 77 | 0.9800 | 0.9800 |
| health | 44 | 0.8992 | 0.8992 |
| gl | 473 | 0.9867 | 0.9867 |

The test has no page text on the laptop, so where a forms page does not print the building number the training
data will not teach it, and that part is not measured here.

The prompt hash changes (the new field is part of the prompt text), from `613e98f2` to `7f4ae7d3`; 8 reference
forms prompts were regenerated.

## Options refused

- **Keep rating rows apart whenever their descriptions differ at all** (a missing description counted as
  different): measured in a prototype, wc fell 0.9274 -> 0.9260, because a row read once with and once without its
  description became two rows.
- **Add the field to the client's common model**: needs the common-model owner's release; the model-only field
  gives the same result with no schema change.

## What would reopen it

The common model gaining a printed unit label on `Form`; a measurement on real page text (the pod) showing the forms
pages do not print the building number, so the field is rarely taught; or a served run where two real rating rows
differing only in a description word are wrongly kept apart.
