# A health plan read by several windows is one plan

- **Date:** 2026-12-07
- **Decided by:** the user, 2026-12-07 ("push", after the measured result below). Built during the wc/health trace.
- **Where it is written:** `serving/policy_merge.py` (`plan_name` in `JOIN_IDENTIFIERS`; `join_owned_pieces`, run
  in the common-model merge before unjoined pieces are named), IMPL-11, `tests/test_health_plan_pieces.py`

## The decision

1. **A plan's name joins its rows.** `plan_name` is now an identifier the merge joins rows on, as `coverage_name`
   and `endorsement_name` already were. Two rows with the same name join only when no value both state differs.
2. **A piece with no identifier joins its one owner.** In a table with two or more identified rows, a row lacking
   the identifier joins the identified row that states one of its values the same and nothing different, codes and
   types included. With no such row, or several, it stays as it is. Forms and unit tables keep their own joins. A
   join is flagged `joined_without_identifier`.

## Why

The perfect-answer test (every cycle 3 gold turned into window targets, merged as serving merges, and scored) put
health lowest, at 0.8992 with 33 of 44 policies below 0.95. The loss was in `benefit_plans`. A plan's name is
printed on page 4, its contribution on page 19 and its rate on page 20, so the window holding pages 17-23 teaches a
piece with no name. The merge matched plan rows only when identical, because `plan_name` was not a join identifier,
and nothing joined a piece to its plan. One plan came back as two or three rows.

The same test, made closer to serving for this work (2026-12-07):

- **Page text stand-in.** The laptop has no page text, so the build step that teaches a form's number on its own
  page (`policy_windows._with_printed_form_number`) never ran. The stand-in says each form number is printed on the
  pages its row cites. I checked one form page in each of the three wc templates this affects, and each prints the
  number.
- **System fields.** Serving adds a policy part when the model read none (`common.canonical.with_system_fields`);
  the check now adds it too.

Mean per policy, every cycle 3 preview policy:

| Line | Policies | Plain check, before | Plain check, after | Closer to serving, before | Closer to serving, after |
|---|---|---|---|---|---|
| health | 44 | 0.8992 | 0.9434 | 0.9208 | 0.9665 |
| gl | 473 | 0.9867 | 0.9869 | 0.9930 | 0.9932 |
| boppr | 154 | 0.9889 | 0.9889 | 0.9934 | 0.9934 |
| auto | 77 | 0.9800 | 0.9800 | 0.9800 | 0.9800 |
| bopgl | 88 | 0.9858 | 0.9858 | 0.9895 | 0.9895 |
| dwelling_fire | 44 | 0.9965 | 0.9965 | 1.0000 | 1.0000 |
| wc | 121 | 0.9274 | 0.9274 | 0.9873 | 0.9873 |

Health policies below 0.95, closer to serving: 33 -> 20.

## Options refused

- **Fold any row whose values are all in exactly one other row:** wc fell 0.9873 -> 0.9811 (closer to serving),
  because it joined rows the golds keep apart.
- **Join a piece to the only identified row it does not contradict, without a shared value:** not built. A piece
  holding only a maximum benefit ("$170"), next to two plans of the same type, would be guessed into one of them.

## What would reopen it

A served run where two real rows of one table are joined by this rule; or page text (the pod or the delivered
cycle 3 OCR) showing a form number the stand-in assumed printed is not.
