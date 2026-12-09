# NYCM coverages keep their place; one address read with and without its county is one location

- **Date:** 2026-12-08
- **Decided by:** the user ("go, fix NYCM"; then "Fix Utica's split first"; then "push anyway", accepting the one
  policy worse, Coterie, until its answer key is fixed)
- **Where it is written:** `data_pipeline/dataset_builder/policy_windows.py` (`_buildings_as_locations`),
  `serving/policy_merge.py` (`_limits_apart`, `_limits_fit`, `_same_coverage`, `_building_places`,
  `_with_parents`, `join_overlapping_coverages`, `_join_unreferenced`, `_same_unit`, `_same_address`), IMPL-05,
  IMPL-11, `tests/test_merge_nycm.py`

## The decision

1. **A coverage taught without its building is taught with the building's location.** When a window holds a
   coverage and the location but not the building the coverage is linked to, the training target links the
   location. Before, the link was left out, as every link to a table the window does not hold is.
2. **Coverages whose limits do not fit stay two.** An unlinked coverage does not join a linked one of the same code
   when both state limits and neither's lines each fit a line of the other's. A line fits when no value both state
   differs, so an amount read in one window and its wording read in another still join.
3. **A link to a location overlaps a link to a building at that location.** The same coverage read by a window
   holding the building and by one holding only its location is one coverage, linked to the building.
4. **The merge compares a location's address on the parts both readings state.** When a location has no number,
   its address decides. Two addresses that each state a street are one place when every part both state agrees.
   Scoring still compares addresses whole (`common.structural_ids.same_unit`); only the merge reads them this way.

## Why

The perfect-answer check (answer key -> window targets -> merge -> score) on the batch 1 delivery:

- **NYCM boppr (5 policies, 0.917-0.971):** NYCM prints a location's coverages under "Coverage Information for
  Location 1" and the building on a page of its own. The window reading the coverages lost the link, and the row
  then joined the policy's own coverage of the same code, its limits with it: Damage to Premises Rented, $50,000
  any one premises for the policy and $300,000 at location 1, became one row.
- **Utica First boppr:** the declarations print the address with its county and later pages without it, and
  page 3 prints the postal code alone. The address was compared whole, so one place became two or three
  locations, and the coverages linked to each did not pair with the answer key's.

Measured with the same scripts on the pushed code (4b123a3) and on this change, mean per policy, only the lines
where a policy moved:

| Data | Line | Policies | Before | After | Below 0.95, before -> after | Better | Worse |
|---|---|---|---|---|---|---|---|
| batch 1 | auto | 48 | 0.9891 | 0.9901 | 2 -> 2 | 1 | 0 |
| batch 1 | bopgl | 30 | 0.9936 | 0.9926 | 0 -> 1 | 0 | 1 |
| batch 1 | boppr | 59 | 0.9836 | 0.9884 | 6 -> 3 | 9 | 0 |
| batch 1 | gl | 68 | 0.9984 | 0.9986 | 0 -> 0 | 1 | 0 |
| cycle 3 preview | gl | 473 | 0.9963 | 0.9968 | 0 -> 0 | 12 | 0 |
| cycle 3 preview | wc | 121 | 0.9932 | 0.9950 | 0 -> 0 | 11 | 0 |

Every other line of batch 1, batch 2 (life) and the cycle 3 preview is unchanged. In all, 1,437 policies:
34 better, 1 worse, 1,402 the same. The five NYCM policies are now 0.981-1.000, and Utica First 0.930 -> 0.941,
0.944 -> 0.971, 0.965 -> 0.977.

**The one policy worse: Coterie bopgl policy_1, 0.972 -> 0.939.** Its answer key cites a location on a page that
does not print it (traced 2026-12-08). This is the answer key's to fix, and it is on the answer-key check's list
(R12). The user accepted the drop until then.

## Options refused

- **A whole-line test of limits for joining** (one row's limit lines all among the other's). It broke limit lines
  read in halves (Merchants, an amount in one window and "CSL" in another): 85 policies worse at the first
  measurement.
- **Keeping apart coverages that only state different amounts.** The NYCM endorsement prints $50,000 under
  different wording on two pages, and it is one coverage.
- **Changing `same_unit` itself.** The scorer pairs locations with it, so the yardstick would move. The address
  rule is the merge's own.

## What would reopen it

- A served run where two locations with the same street, every part both state agreeing, are two places (4).
- A coverage linked to a location by a window without the building that is a different coverage from the
  building's (1, 3).
- Coterie still worse after its answer key is fixed.
