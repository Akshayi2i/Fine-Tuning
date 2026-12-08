# The last five batch 1 policies: life's part, rows one window wrote apart, reporting options

- **Date:** 2026-12-08
- **Decided by:** the user ("go, fix 1-3", after the five remaining low policies of the batch 1 delivery were traced)
- **Where it is written:** `common/canonical.py` (`_with_common_model_system_fields`), `serving/policy_merge.py`
  (`_held_apart`, `_ONE_WINDOW_APART`, `_number_twins`, `_twins_differ`, `_referenced_ids`, `_NAMED_ROWS`, the
  candidate choice in `_dedupe`), `scripts/check_golds.py` (R12), IMPL-11, `tests/test_merge_remaining_five.py`

## The decision

1. **A line read against `_fallback.json` has its one part.** A life policy's part is "life", written by the system
   step as a line with its own schema's is. A package (several lines) or a policy of no line still gets none.
2. **Rows one window wrote apart stay apart.**
   - Two rating rows of one key (class code, location, rating column) that one window wrote, stating a value
     differently, are two rows: a class rated in two territories, which the schema cannot hold. The same row read
     again by another window with a value misread is still one row and a conflict. A row one window wrote twice
     alike is still one row. A row joins, of several rows its key names, one it agrees with.
   - Unit rows one window wrote alike, with no first key (three facilities at one address, no location number),
     each named by another row of that window, are numbered in order and never joined. Another window's rows
     alike pair with them in order. A row nothing names (one written twice by mistake) joins as before.
3. **An extended reporting option is named by its percentage.** A half-option read on the policy wording joins
   the whole option read on the declarations, as a premium line joins on its name (no value differs, no page in
   common). The answer-key check now names a location whose number is cited on no page its address is (R12).

## Why

The perfect-answer test traced the last five low policies of the batch 1 delivery:

- **Prudential life (0.957):** the system step wrote a part only for a line with its own schema. No one wrote "life".
- **Century Surety gl (0.936):** page 12 rates classes 92478 and 91585 in territories 018 and 023. The four rows
  shared their key, and the second territory's rate and premium were kept out as conflicts, inside one window.
- **RT Specialty inland marine (0.740):** page 6 lists three facilities at one address with no numbers. A location
  is keyed on its number, else its address, so the three became one and every coverage folded into one row.
- **Hartford professional E&O (0.917):** the policy wording (page 19) repeats the reporting options, and the
  answer key cites page 19 for some of their values. The half-options stayed rows of their own.
- **Westchester property (0.716):** the answer key cites "Loc. No. 1" on page 6 only, though page 4 prints it beside
  the address. One window was taught the address without the number, another the number without the address,
  and the merge held two locations. This is the answer key's to fix; the check (R12) lists every such key.

Measured with the same scripts on the pushed code (e8ace8d) and on this change, mean per policy:

| Data | Line | Policies | Before | After | Below 0.95, before -> after | Better | Worse |
|---|---|---|---|---|---|---|---|
| batch 1 | commercial_package | 146 | 0.9845 | 0.9856 | 20 -> 20 | 25 | 0 |
| batch 1 | gl | 68 | 0.9960 | 0.9984 | 1 -> 0 | 5 | 0 |
| batch 1 | inland_marine | 4 | 0.9290 | 0.9940 | 1 -> 0 | 1 | 0 |
| batch 1 | pl | 21 | 0.9972 | 0.9990 | 0 -> 0 | 5 | 0 |
| batch 1 | professional_eo | 5 | 0.9767 | 0.9930 | 1 -> 0 | 2 | 0 |
| batch 2 | life | 1 | 0.9565 | 1.0000 | 0 -> 0 | 1 | 0 |

Every other line of batch 1 and every line of the cycle 3 preview (1,001 policies) is unchanged. In all: 39 policies
better, none worse. RT Specialty 0.740 -> 1.000, Century 0.936 -> 0.985, Hartford 0.917 -> 0.965, Prudential
0.957 -> 1.000. Westchester stays 0.716 until its answer key cites the number on page 4.

## Options refused

- **Keeping apart rows one window wrote twice alike.** Century's two products rows (territories 018 and 023) are
  alike in every field the schema holds, and stay one row (6 values). Kept apart, a row the model repeated by
  mistake would be served twice, and v4's stored answers on the laptop are already merged, so how often it
  repeats could not be measured.
- **A general "uneven citation" check in the answer-key checker.** It fired 30,348 times on 1,122 answer keys,
  most of them forms cited on one of the pages that print them: too many to act on.
- **Joining a coverage's half-deductibles** (Hartford, 4 values): a nested table, and a deductible of one amount
  on two pages may be two deductibles. Left as it is.

## What would reopen it

- A served run where two rating rows one window wrote are one printed row the model read twice with a value
  misread (2).
- Unit rows one window wrote alike and named apart that are one unit (2).
- Two different reporting options of one percentage on different pages (3).
