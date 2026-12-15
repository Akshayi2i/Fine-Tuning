# Every practice copy trains once over the run

- **Date:** 2026-12-16
- **Decided by:** the user
- **Replaces:** the first row of [Lean training plan](2026-12-15-lean-training-plan.md) (5 copies per pass)
- **Where it is written:** `data_mix.twins_every_n_epochs` in `configs/training/unified.yaml`;
  `training.data_mix.plan_twins_once`; `split_groups.cap_twins`

## The decision

| | Before | Now |
|---|---|---|
| Copies in a pass | 5 of each family, the next 5 in the next pass | Each policy's own copies spread evenly over the three passes; each copy trains in one |
| Limit when the corpus is built | 20 per family | 20 per real policy (no cycle 3 policy has more than 10) |

Real policies still train in every pass. Copies of validation and test policies still train nowhere.

## Why

The lean plan took a family for a template, one layout. It is not: a family is one insured's policies, joined by
name, policy number or mailing address, so that they stay on one side of the split. The largest training family has
12 real policies of auto, business owner's, package and motorcycle, with 94 copies. They shared 5 copies a pass.

Counted on the cycle 3 training set (483 real policies, 2,443 copies, the real view code):

| | 5 per family | Every copy once |
|---|---|---|
| Different copies trained | 1,620 | 2,443 |
| Copies per pass | 773 | 814 or 815 |
| Policies with copies, none trained | 18 | 0 |
| Motorcycle copies trained, of 70 | 17 | 70 |
| Package copies trained, of 752 | 370 | 752 |
| Steps over three passes | 10,214 | 10,330 |
| Training on 1 H200, calculated | 62-68 h | 63-69 h |

The delivery gives the lines the base model reads worst more copies per policy. Counting per family undid that.

## What is not known

The effect on accuracy has not been measured. Each copy is read once; before, some were read up to three times.

## What it needs

A new corpus: the 20-per-policy limit is applied when it is built. `twins_every_n_epochs` must equal
`num_train_epochs`; a run of fewer passes would leave copies out.

## Options refused

- **2, 3 or 4 copies per policy per pass:** 69-76 h, 91-100 h and 112-123 h on 1 GPU; 2 still leaves 315 copies out.
- **Every copy in every pass:** 139-153 h.

## What would reopen it

Lower scores at the gate on layouts seen in training than v4 on the same documents.
