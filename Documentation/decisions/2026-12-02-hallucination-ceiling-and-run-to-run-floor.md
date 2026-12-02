# A ceiling on hallucination_rate and a floor on run_to_run_agreement

- **Status:** PROPOSED (FT-03) — the mechanism is built and ships UNSET; the numbers are the user's to set
- **Date:** 2026-12-02
- **Decided by:** <blank — the user sets the two numbers>
- **Where it is written:** evaluation/gating.py (`AWAITING_ABSOLUTE_THRESHOLD`, `configured_thresholds`,
  `absolute_floors`), .env.example (`FIDEON_HALLUCINATION_RATE_CEILING`, `FIDEON_RUN_TO_RUN_AGREEMENT_FLOOR`),
  and the §0d floor table it extends. Supersedes nothing; it fills the gap left open by
  [Printed values only](2026-10-24-printed-values-only.md) and [Consistent output](2026-10-24-consistent-output.md).

## The decision

Two gating metrics have, by [the 2026-10-24 decisions](2026-10-24-printed-values-only.md), been measured but
held only to non-inferiority with the promoted release — they have no absolute bound:

- **hallucination_rate** — of the values the model wrote that the page text could settle, the share no page of
  the document prints. An invented value can be auto-accepted, so it is the error that matters most. It needs a
  **ceiling**: a candidate whose rate is above it fails the gate.
- **run_to_run_agreement** — the share of fields equal between two readings of the same document. It needs a
  **floor**: a candidate whose agreement is below it fails the gate.

The gate already enforces absolute bounds for every other metric and already treats a `lower_is_better` bound
as a ceiling. The only thing missing was a way to set these two **without editing code**, so they are now read
from config and **ship unset**. While unset the gate is exactly as before. The number, once chosen, is set
through the two config variables above and recorded in the gate decision (the verdict's `floor`).

**The two numbers are left blank here. They are the user's to set, after a measured run (step below).**

### The measured values to decide from (not yet in the repo)

Cycle 2 (v4) is reported to have measured about 1 invented value in 100 (~0.01) and about 99% agreement
(~0.99), but **no cycle-2 gate report JSON is in this repository**, so these are not quoted as fact here. To
print the measured values with their sample sizes, on a pod or wherever the eval report is reachable:

```
# From the stored eval report (reads Blob; needs the AZURE_* settings):
python scripts/show_eval_errors.py --version v4            # prints hallucination_rate, run_to_run_agreement
# Invented values split into printed (a gold/matching problem) vs printed-nowhere (a real invention):
python -m scripts.check_invented_values --version v4
```

### The options for each number

| Metric | Option A — set at the measured value | Option B — set tighter than measured |
|---|---|---|
| hallucination_rate ceiling | `= measured` (no regression past today) | `< measured` (demand improvement) |
| run_to_run_agreement floor | `= measured` | `> measured` |

Set via `FIDEON_HALLUCINATION_RATE_CEILING=` and `FIDEON_RUN_TO_RUN_AGREEMENT_FLOOR=`.

## Options refused

- **Leave both unset (the status quo).** Refused in principle: the two numbers were measured on cycle 2 and a
  measured guard the gate does not enforce is a regression waiting to ship. (This page does not itself set them;
  it builds the switch and asks for the numbers.)
- **Hardcode the numbers in `PILOT_FLOORS`.** Refused: the user sets them at pilot exit, and a code edit for a
  threshold the product owner owns is the wrong place for it.
- **Remove the non-inferiority comparison once an absolute bound is set.** Not refused, not adopted: left as is
  — both apply, the stricter binds.

## What would reopen it

- A later measured run moves hallucination_rate or run_to_run_agreement materially.
- The scoring of either metric changes (what counts as invented, or as agreement).
- The product owner changes the risk the two bounds encode.
