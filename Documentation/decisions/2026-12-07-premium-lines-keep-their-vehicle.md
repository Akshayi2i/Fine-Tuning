# Premium lines keep their vehicle

- **Date:** 2026-12-07
- **Decided by:** the user (fix the premium-to-vehicle link; a schema change allowed if needed), implemented without
  changing the client's schema
- **Where it is written:** `common/model_view.py` (`MODEL_ONLY_FIELDS`), `data_pipeline/dataset_builder/policy_windows.py`
  (`with_premium_vehicle_numbers`), `serving/policy_merge.py` (`link_premium_vehicles`, and rows missing an inferred
  identifier joined only to an identical row), `common/prompts.py` (the field is folded into the prompt hash),
  IMPL-05, `tests/test_premium_vehicle_numbers.py`. The same day the two functions became `with_unit_numbers` and
  `link_unit_numbers`, shared with forms
  ([Forms keep their building](2026-12-07-forms-keep-their-building.md)).

## The decision

A premium line charged for one vehicle is taught with the vehicle's printed number (`vehicle_number`), a field the
model view adds to `PremiumItem` on a line whose schema has a vehicles table (personal auto, motorcycle,
recreational vehicle, ocean marine). The client's schema is not changed. The merge keeps the lines of two vehicles
apart by the number, turns it into the client's `applies_to` link and removes it, so the served answer is in the
client's schema. A number naming no vehicle, or several, links nothing and is reported as a dangling reference.

## Why

The perfect-answer test (every cycle 3 gold turned into window targets, merged as serving merges, and scored) found
the scorer exact (gold against itself: 1.0000 on every line) and the loss in the window round trip. On auto it was
the premium: the declarations group reads the premium and not the vehicles, so a premium line's vehicle link is
left out of its target by design (`common.schemas.cross_group_references`), and the merge then joined lines that
differ only by vehicle ("PIP $8.00" for vehicle 3 and for vehicle 9). One 34-page policy's 221 premium lines served
as 56.

Measured on every policy of the cycle 3 preview bundles, mean per policy:

| Line | Policies | Before | After |
|---|---|---|---|
| auto | 77 | 0.9357 | 0.9800 |
| health, wc, gl, bopgl, boppr, dwelling_fire | 924 | unchanged | unchanged (to 4 decimals) |

The test has no page text on the laptop, so where a page does not print the number the training data will not
teach it, and that part is not measured here.

## Options refused

- **Change only the merge** (keep premium lines apart unless read twice through a shared page): auto 0.936 -> 0.980
  but gl 0.987 -> 0.983, because a policy-wide line printed on two pages (terrorism on pages 20 and 23) became two
  rows. Without the vehicle the merge cannot tell "two vehicles" from "one line printed twice".
- **Read the premium in the group that reads the vehicles**: on the worst policy 98 lines were still lost (a
  vehicle's premium is often printed away from its schedule row), and the larger slice moved every window
  boundary, which broke gl's rating rows.
- **Add the field to the client's common model**: needs the common-model owner's release; the model-only field
  gives the same result with no schema change.

## What would reopen it

The common model gaining a printed unit label on `PremiumItem`; or a measurement on real page text (the pod)
showing the premium pages do not print the vehicle number, so the field is rarely taught.
