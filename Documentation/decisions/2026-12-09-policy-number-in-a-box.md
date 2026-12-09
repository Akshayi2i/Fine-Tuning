# The policy number printed in a box; "Policy ID" is not it

- **Date:** 2026-12-09
- **Decided by:** the user (confirmed, from the Midstate Mutual homeowners screenshot, that the number in the
  header box is the policy number and the printed "Policy ID" value is not)
- **Where it is written:** this file; the cycle-3 labelling rule set; `policy.policy_number` and
  `policy.prior_policy_number` in the common schema. Related: the "Policy ID" alias was removed from
  `policy_number` across the schema in commit 71803ce.

## The decision

A gold-labelling rule for the people labelling cycle 3 (not an auto-fix; a document in doubt is flagged for a
person, not changed). When a declarations page shows more than one candidate number for the policy number:

1. **A policy number printed in a header box with no label beside it is the policy number.** Label that box value
   as `policy.policy_number`.
2. **A value printed as "Policy ID" (or "Policy Reference") is not the policy number.** Do not label it as
   `policy.policy_number`. On these carriers it is a separate internal identifier with no field in the schema —
   leave it out.
3. **A value printed as "Renewal of", "Renewal of Policy ID" or "Replaces Policy" is the prior policy number**
   (`policy.prior_policy_number`), not the current one.
4. **When it is not clear which printed number is the policy number, leave `policy.policy_number` empty and flag
   the document for a person — do not guess.**

### Worked example — Midstate Mutual homeowners renewal

| Printed on the page | Labelled as |
|---|---|
| `18 11 29 02` (header box, top-right) | `policy.policy_number` |
| `Policy ID: 560231` | nothing — no field; left out |
| `RENEWAL OF Policy ID 545950` | `policy.prior_policy_number` = `545950` |

## Why

The schema has one key for the current policy number and a separate key for the prior one. "Policy ID" was
removed as a `policy_number` alias (71803ce), so the model and the tooling no longer treat it as the policy
number; the golds must match, or they teach the model the wrong value. A mislabelled policy number is a silent
gold error — it caps that document's score however good the model is.

## Not covered by this

- **A home for the secondary "Policy ID" number.** There is none today (`alternate_policy_identifiers` is an
  overflow note, not an output field). Capturing it is a separate schema-change request.
- **Carriers where the printed "Policy ID" is the real policy number.** Those need a per-carrier note, not this
  rule.
- **Surfacing flagged documents automatically.** `scripts/check_golds.py` does not yet detect this case; wiring a
  detector (it needs the page text to see the box and the "Policy ID" label) is a follow-up code task.

## Options refused

Not recorded.

## What would reopen it

- A carrier whose printed "Policy ID" is the real policy number.
- A decision to capture the secondary "Policy ID" number in a new field.
