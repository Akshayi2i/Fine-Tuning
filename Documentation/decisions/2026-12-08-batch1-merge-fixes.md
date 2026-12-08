# Batch 1 merge fixes: form numbers, buildings, premium lines, coverage limits

- **Date:** 2026-12-08
- **Decided by:** the user ("go, fix 1-6", after the causes in the batch 1 commercial delivery were traced)
- **Where it is written:** `serving/policy_merge.py` (`_form_identity`, `_form_identities`, the forms branch of
  `_dedupe`, `_NAMED_ROWS`, `_unit_numbers_differ`, `link_unit_numbers`, `_same_coverage`,
  `join_overlapping_coverages`), `common/model_view.py` (`MODEL_ONLY_FIELDS["Form"]["location_number"]`,
  `UnitNumberLink.parent`), `data_pipeline/dataset_builder/policy_windows.py` (`with_unit_numbers`), IMPL-05,
  IMPL-11, `tests/test_merge_batch1_fixes.py`

## The decision

1. **A form number is not cut when the row's own edition says otherwise.** "PI PR 01 20" with edition "05 24" is
   the form "PI PR 01 20" of 05/24, not "PI PR" of 01/20. Before, every "PI PR" form of one edition became one row.
   A row that states no edition is filed under both readings of its number (cut and whole), so the same form read
   once with its edition and once without still joins ("DEC MA 0502").
2. **Two buildings' coverages do not join over their location alone.** Two coverage rows that each link a unit of
   their own (building 1, building 2) must share one of those units to join. Sharing only "location 1" is no
   longer enough. This undoes a regression of the 2026-12-07 overlap join (decision
   [Auto and gl rows kept whole through the merge](2026-12-07-auto-gl-rows-kept-whole.md), B).
3. **A form keeps its location as well as its building.** The model now writes a form's `location_number` beside
   its `building_number` ("Loc 2/Bldg 1"). Both are taught only where printed. At the merge the pair picks the one
   building of that number at that location, then both numbers are removed. Two forms of one number for building 1
   at locations 1 and 2 stay two rows.
4. **(Not built.)** Comparing limits before joining two rows of one coverage. See "Options refused".
5. **A premium line with no identifier joins on its printed name.** A wc premium line read by two windows (name and
   amount on one page, name, exposure and rate on the next) was two half-lines. Now two `premium.items` rows of one
   `description` join when no value both state differs and they cite no page in common. Two different lines of one
   name printed on one page stay apart. Identical rows join as before.
6. **One coverage read with fewer limit lines is the same coverage.** The overlap join needed equal limits. Now it
   also joins when all of one row's limit lines are among the other's. The fuller list is kept.

## Why

The perfect-answer test (each gold turned into window targets, merged as serving merges, and scored, with page
text stood in and the system fields serving adds) traced these causes in the batch 1 commercial delivery:

- **Form numbers (1):** 43 form rows in 29 policies were lost. Example: Lloyd's and Concert Specialty package
  policies, where "PI PR 01 00", "PI PR 01 20" and "PI PR 01 30" of one edition became one row.
- **Location-only overlap (2):** Leatherstocking boppr dec 28 joined the coverages of two buildings at one location.
- **Building number without its location (3):** North Country dec 9 has "Bldg 1" at two locations. The building
  number alone could not tell them apart.
- **Premium lines (5):** Hartford wc served each class's premium line as two half-lines.
- **Limits (6):** Chenango Brokers auto read PIP once with its "separately stated" line and once without. The two
  stayed two rows.

Measured with the same scripts on the pushed code (0fdb3c0) and on this change, mean per policy:

| Data | Line | Policies | Before | After | Below 0.95, before -> after | Better | Worse |
|---|---|---|---|---|---|---|---|
| batch 1 | auto | 48 | 0.9847 | 0.9891 | 3 -> 2 | 5 | 0 |
| batch 1 | boppr | 59 | 0.9787 | 0.9836 | 8 -> 6 | 6 | 0 |
| batch 1 | commercial_package | 146 | 0.9824 | 0.9845 | 23 -> 20 | 7 | 0 |
| batch 1 | wc | 18 | 0.9631 | 0.9672 | 6 -> 5 | 4 | 0 |
| batch 1 | inland_marine | 4 | 0.9275 | 0.9290 | 1 -> 1 | 1 | 0 |
| batch 1 | bopgl | 30 | 0.9936 | 0.9936 | 0 -> 0 | 1 | 0 |
| cycle 3 | gl | 473 | 0.9952 | 0.9963 | 0 -> 0 | 43 | 0 |
| cycle 3 | wc | 121 | 0.9895 | 0.9932 | 0 -> 0 | 42 | 0 |
| cycle 3 | bopgl | 88 | 0.9890 | 0.9897 | 0 -> 0 | 11 | 0 |

Every other line of batch 1 (gl, pl, professional_eo, property, builders_risk, commercial_fire,
directors_officers, flood, health), batch 2 (life) and cycle 3 (auto, boppr, dwelling_fire, health) is unchanged.
In all: 120 policies better, none worse.

## Options refused

- **Fix 4, compare limits before joining two rows of one coverage (Utica National).** Built and measured, then
  removed. It lowered gl 0.9960 -> 0.9922, pl 0.9972 -> 0.9876 and directors_officers 1.000 -> 0.994. Markel prints
  one medical-payments coverage with two limits far apart ($10,000 any one person, $5,000 any one child). In the
  gold that is one coverage, and the merge cannot tell it from Utica's two coverages of one code. Utica stays at
  0.827.
- **A premium line joined on its name alone, page or no page.** Ohio Security prints two different
  "Products/Completed Operations" lines on one page. Joining them lost 0.011, so lines that share a page stay apart.

## Still open (not changed here)

- Package forms per building: the `_fallback` layout has no buildings table (95 rows). Your design decision.
- A coverage linked to a building shown in another page group loses its link (NYCM, 7 rows). Not fixed.
- A coverage's form refs printed only in another page group's forms list (64 boppr links). By design (plan item 9).
- 16 golds carry codes outside their line's list and stop a training build. Team list.

## What would reopen it

- A served run where two different forms of one number and edition are joined (1).
- Two coverages of one building are kept apart (2).
- Two premium lines of one name on different pages are joined though they are different lines (5).
- A coverage with fewer limit lines is joined to a different coverage of the same code (6).
- Page text from the pod or the delivered cycle 3 OCR contradicting the stand-in.
