# Cycle 3 labelling rules

- **Date:** 2026-11-19, 2026-11-20
- **Decided by:** the user (recorded in architecture v2.9 §0e)
- **Where it is written:** Documentation/Architecture/finetuning-architecture-v2.9.docx §0e and the sections it names

## The decision

R1-R10. Applied by prepare_bundles only (label_rules.apply_cycle3_rules): coverage form references without their edition, a class description that is its class code emptied, a premium printed as a word emptied, a broken character the page text settles repaired. The rest are listed for a person by scripts/check_golds.py. Scoring aligns a coverage form reference’s edition and reads “01_24” as 01/24; the decoder lets a date end after a two-digit year and serving writes MM/DD/YYYY (§7c, §15)

## Additions to the cycle-3 rule set (per-scenario rules, decided later)

These are part of the cycle-3 labelling plan; each has its own page here:

- **The policy number printed in a box; "Policy ID" is not it** —
  [2026-12-09-policy-number-in-a-box.md](2026-12-09-policy-number-in-a-box.md). A box value with no
  label is the policy number; a printed "Policy ID" is not; "Renewal of" is the prior policy number;
  if unclear, flag for a person.
- **A combined document: one `endorsements[]` entry per endorsement** —
  [2026-12-10-combined-document-endorsements.md](2026-12-10-combined-document-endorsements.md). In a
  declarations-plus-endorsements PDF, add one `document.endorsements[]` entry per endorsement with its
  own number and dates; the declarations page keeps its own dates; printed-only.
- **Form numbers printed apart from their form** —
  [2026-12-09-form-numbers-printed-apart.md](2026-12-09-form-numbers-printed-apart.md).

Both the box rule and the endorsements rule are not yet surfaced for reviewers by
`scripts/check_golds.py` (detectors are a follow-up code task), so during cycle-3 labelling, watch for
these two cases by eye.

## Options refused

Not recorded when it was decided.

## What would reopen it

Not recorded when it was decided.
