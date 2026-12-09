# A combined document: one endorsements[] entry per endorsement, with its own dates

- **Date:** 2026-12-10
- **Decided by:** the user (asked to add this scenario to the cycle-3 labelling plan)
- **Where it is written:** this file; the cycle-3 labelling rule set; `$defs/Endorsement` and
  `document.endorsements` in the common schema (added in common model 1.8.0, commit 71803ce).

## The decision

A gold-labelling rule for a **combined document** — a declarations page followed by one or more
endorsement or policy-change pages in a single PDF, so the document carries several transactions,
each with its own dates. The schema has one date key each at the document and policy level, so
without a per-endorsement home those dates collide onto one key and the extra ones are lost. Label
them like this:

1. **The declarations page keeps its own dates where they always go** — the document-level
   `document.transaction_date` / `document.transaction_effective_date` and the policy's
   `policy.effective_date` / `policy.expiration_date`. Do **not** move those into `endorsements[]`.
2. **Add one entry to `document.endorsements[]` for each endorsement or policy change** in the
   document, in the order they appear. For each entry, fill only the fields actually printed for that
   endorsement:
   - `endorsement_number` — this endorsement's own number (e.g. "Endorsement No. 3").
   - `transaction_type` — the kind of change (the same controlled values as the document-level
     `transaction_type`).
   - `transaction_effective_date` — the date this change takes effect.
   - `transaction_date` — the date this change was processed.
   - `transaction_reason` — the reason, as printed (e.g. "amended mailing address").
   - `issue_date` — the date this endorsement was issued.
   - `endorsement_period_start` / `endorsement_period_end` — the period this endorsement covers, if
     printed.
3. **Printed-only, as everywhere.** Leave a field empty if it is not printed for that endorsement.
   Never copy the declarations page's dates into an endorsement entry to fill a gap.
4. **A plain declarations page with no attached endorsements has an empty `endorsements[]`** — omit
   it. This is the normal case for today's single-page declarations data.

### Worked example — a declarations page with two changes attached

| Printed in the document | Labelled as |
|---|---|
| Declarations page, Policy Eff `09/16/2024` – `09/16/2025` | `policy.effective_date` / `policy.expiration_date` (as today) |
| "Endorsement No. 2 — Effective `11/01/2024` — amended mailing address — issued `10/28/2024`" | `endorsements[0]`: `endorsement_number` 2, `transaction_effective_date` `11/01/2024`, `transaction_reason` "amended mailing address", `issue_date` `10/28/2024` |
| "Endorsement No. 3 — Effective `01/15/2025` — added scheduled property — issued `01/09/2025`" | `endorsements[1]`: `endorsement_number` 3, `transaction_effective_date` `01/15/2025`, `transaction_reason` "added scheduled property", `issue_date` `01/09/2025` |

## Why

A combined document carries several transactions, each with its own effective/processed/issue dates.
The document and policy levels have one date key each, so two endorsements' effective dates would
otherwise overwrite one another and the surplus dates would be dropped or mislabelled. One entry per
endorsement keeps each change's dates with that change. The slot exists in the schema (1.8.0) but is
an empty container: **the model fills it only once it is trained on combined documents labelled this
way.** Labelling such documents in cycle 3 is what turns the slot into a real capability.

## Not covered by this

- **Splitting a combined PDF at serving time.** There is no runtime splitter; the system reads one
  document as one record. If combined PDFs become a real production input, splitting is separate work.
- **Surfacing combined documents automatically for reviewers.** `scripts/check_golds.py` does not yet
  detect them; a detector (flag a document that shows more than one endorsement/change) is a follow-up
  code task.

## Options refused

Not recorded.

## What would reopen it

- A decision to split combined PDFs at serving time rather than label them as one record.
- A new per-endorsement field the schema does not yet carry.
