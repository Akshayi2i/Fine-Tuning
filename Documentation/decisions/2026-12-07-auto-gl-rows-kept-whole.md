# Auto and gl rows kept whole through the merge

- **Date:** 2026-12-07
- **Decided by:** the user ("yes", build the four fixes, after each was measured alone)
- **Where it is written:** `serving/policy_merge.py` (`_disagree` reads nested blocks; `_shares_value` reads
  nested blocks; `join_overlapping_coverages`), `data_pipeline/dataset_builder/policy_windows.py` (`HOME_FIELDS`
  for `rating_exposures`), IMPL-05, IMPL-11, `tests/test_merge_auto_gl_pieces.py`

## The decision

- **A. A nested block is compared.** Two rows disagree when a value both state differs, in a nested block such as
  an address too. Two lenders of one name at different addresses stay two parties.
- **B. One coverage read by two windows is one row.** Two coverage rows of one code join when their unit links
  overlap, no value both state differs, and their limits are the same or one has none. Their links are united.
  Rows whose links do not overlap stay apart.
- **C. A rating row is taught where its class is printed.** A `rating_exposures` row's home is the pages that
  print its class code, description, exposure, rate or premium. A window that shows only its state (the
  declarations) no longer teaches a row of only "NY".
- **D. A piece shares a nested value.** A party's rank and address read away from its name join the party at that
  address (the one-owner rule of [A health plan read by several windows is one plan](2026-12-07-health-plan-pieces-join.md)).

## Why

The perfect-answer test (every cycle 3 gold turned into window targets, merged as serving merges, and scored, with
page text stood in and the system fields serving adds) left 11 auto and 13 gl policies below 0.95:

- **auto, Main Street America policy 10 and its 10 copies (0.869):** "M&T Bank" at a Buffalo PO box and at a
  Baltimore one became one party, and the Buffalo address was lost. The merge's check compared a row's own values
  and never its address. Additional PIP, printed for ten vehicles across two pages, was read by two windows that
  both saw vehicles 6 and 7. Their two link lists made two keys, so one coverage served as two rows.
- **gl, Liberty Mutual (0.822, 0.927):** each rating row's state cites the declarations page. That window taught five
  rating rows holding only "NY", which the merge could not place.
- **gl, Utica First policy 38 and its 10 copies (0.933):** a party's rank and address, read away from its name, stayed
  rows of their own.

Measured in clean checkouts of the pushed code (44f75f6), before and after, mean per policy:

| Line | Policies | Before | After | Below 0.95, before -> after |
|---|---|---|---|---|
| auto | 77 | 0.9800 | 0.9990 | 11 -> 0 |
| gl | 473 | 0.9932 | 0.9952 | 13 -> 0 |
| boppr | 154 | 0.9934 | 0.9950 | 2 -> 0 |
| wc | 121 | 0.9873 | 0.9897 | 0 -> 0 |
| health | 44 | 0.9665 | 0.9665 | 20 -> 20 |
| bopgl | 88 | 0.9895 | 0.9895 | 0 -> 0 |
| dwelling_fire | 44 | 1.0000 | 1.0000 | 0 -> 0 |

Each fix alone, against the same baseline: A raised auto to 0.9889 and boppr to 0.9950; B raised auto to 0.9894; C
raised gl to 0.9946 and wc to 0.9897; D raised gl to 0.9938. No fix lowered any line.

Utica's form CP132 is listed twice in its gold (identical but for pages) and is still served once. That is a gold
question, left with the user's decision on the GL duplicate forms.

## Options refused

None measured and refused; the four were each measured alone and kept.

## What would reopen it

A served run where two real coverages of one code on overlapping vehicles are joined (B), or two real parties
are kept apart over an address written two ways (A); or page text (the pod or the delivered cycle 3 OCR)
contradicting the stand-in.
