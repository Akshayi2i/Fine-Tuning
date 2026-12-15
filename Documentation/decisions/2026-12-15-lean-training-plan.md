# Lean training plan for the next run

- **Date:** 2026-12-15
- **Decided by:** the user
- **Replaces:** [Copies every epoch](2026-11-14-copies-every-epoch.md)
- **Changed since:** the first row below was replaced on 2026-12-16 by
  [Every practice copy once](2026-12-16-every-copy-once.md). What this note calls a template is a family: one insured's
  policies, of any layout.
- **Where it is written:** `configs/training/unified.yaml` (`data_mix`, `evaluation`), `configs/schema_sections.yaml` (`common_model`)

## The decision

| Change | Setting | What it does |
|---|---|---|
| 5 copies of a template per pass | `data_mix.twins_per_seed_per_epoch: 5` | The next 5 in the next pass. Every real policy trains in every pass. |
| Line-specific question merged into forms | `common_model.groups.forms: remainder` | Three requests per page window instead of four. Every field is still asked for. |
| Blank answers once in three passes | `data_mix.blank_rows_every_n_epochs: 3` | A row that states a value still trains in every pass. |
| Real policies alone in validation and test | `evaluation.val_twins_per_real: 0`, `test_twins_per_real: 0` | A copy left out is not trained on either. |
| Damaged-text test on a quarter of the test set | `evaluation.golden_noisy_share: 0.25` | Production reads page images, not corrupted text. Changes the test alone, not the model. |

## Why

Training time. In the old layout, 47% of the rows had nothing to answer, the line-specific request was blank in 90% of its
rows (18% of the tokens), and copies were 78% of the tokens. In cycle 2, copies scored what their policies did.

## Measured on the cycle 3 training set (2,342 documents, the real view code, on the laptop)

| | All copies every pass | Lean plan |
|---|---|---|
| Copies per pass | 1,859 | 773 (1,620 different ones over three passes) |
| Real policies per pass | 483 | 483 |
| Rows with nothing to answer | 47% | 16% |
| Steps over three passes | about 31,900 | about 10,200 |
| Tokens | 100% | 34% |

A template can hold policies of several lines (43 of 162 do). The 5 are the template's, dealt from its lines in turn.

## What is not known

The effect on accuracy has not been measured. Watch two things at the gate: invented values (fewer blank rows teach "state
nothing"), and missed line-specific fields on general liability, business owner's and package policies.

## What it needs

- **A new corpus.** The merged request changes the prompt hash, so rows built before this cannot be trained with it.
- **Production asks the same way.** An adapter trained on this map is served with this map. The main application keeps its
  own copy of `schema_sections.yaml`; it must take this one in the same release.

## Bug found while building it

Copies of two real policies of one template are each numbered from 1. `render_rotation` took two with the same number for a
digital and a scanned version of one copy, and rested all but one of them each pass: 1,680 of the 2,342 documents would have
trained per pass, about 22,500 steps in all rather than 31,900. Documents now count as versions of one
copy only when each has a render mode of its own (`training.data_mix.twin_keys`).

## What would reopen it

More invented values, or lower scores on layouts seen in training, than v4 on the same documents. Each setting can be turned
back alone: `null` for the first, third and fourth; the fourth request for the second. The second and fourth are applied
when the corpus is built, so turning them back needs a new one.
