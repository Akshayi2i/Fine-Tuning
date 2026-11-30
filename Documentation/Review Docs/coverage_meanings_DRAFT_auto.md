# Coverage-code meanings — DRAFT for expert review (line: `auto`, commercial/business auto)

> **THESE ARE AI-GENERATED DRAFTS. DO NOT SHIP WITHOUT A COVERAGE EXPERT'S REVIEW.**
>
> Written 2026-11-30 by Claude from `auto.coverage_codes.yaml` (names, aliases, notes) plus general
> commercial-lines knowledge. Not verified against an authority. Per the review's P2 rule, a coverage
> expert must approve before shipping. `auto` = the commercial/business-auto line (data folder `autob`).
>
> **Note:** `coverage_code_meanings.yaml` has **no `auto` section yet** — adding one extends the
> prompt-input file (bumps the prompt hash; fine, cycle 3 rebuilds). This drafts the line's own `AU_`
> codes. The **shared `X_` codes** auto uses (X_VEHICLE_LIABILITY, X_PIP, X_MED_PAY, X_UM, X_UIM,
> X_COMPREHENSIVE, X_COLLISION, X_TOWING, X_RENTAL, X_ADDITIONAL_INSURED, X_WAIVER_OF_SUBROGATION) are
> in `coverage_meanings_DRAFT_shared.md`.
>
> **Review:** edit in place; mark `OK?` as `y` / `edit` / `?`.

| Code | Canonical name | DRAFT meaning | DRAFT tell_apart | OK? |
| --- | --- | --- | --- | --- |
| AU_SUPPLEMENTAL_SPOUSAL_LIABILITY | Supplemental spousal liability (NY) | New York supplemental spousal liability: extends auto liability to cover a spouse's claim against the insured. |  |  |
| AU_ADDITIONAL_PIP | Additional (added) PIP | Added personal injury protection on top of the basic no-fault PIP. | Added PIP; basic mandatory PIP is X_PIP; the NY optional increment is AU_OPTIONAL_BASIC_ECONOMIC_LOSS. |  |
| AU_OPTIONAL_BASIC_ECONOMIC_LOSS | Optional basic economic loss (NY) | New York optional basic economic loss (OBEL): an added increment of no-fault benefits above basic PIP. |  |  |
| AU_AGGREGATE_NO_FAULT_BENEFITS | Aggregate no-fault benefits available | The aggregate limit of no-fault benefits available under the policy. |  |  |
| AU_SPECIFIED_CAUSES_OF_LOSS | Specified causes of loss (physical damage) | Physical-damage coverage for named causes only (fire, theft, windstorm, etc.), narrower than comprehensive. | Named-peril physical damage; all-other-than-collision is X_COMPREHENSIVE. |  |
| AU_DOWNTIME_RENTAL_TOWING | Downtime loss, rental & towing (enhancement) | A carrier enhancement combining downtime loss, rental reimbursement, and towing in one coverage. |  |  |
| AU_HIRED_AUTO_LIABILITY | Hired or borrowed auto liability (Item Four) | Liability for autos the insured hires or borrows, rated on the cost of hire. | Hired autos (Item Four); non-owned is AU_NON_OWNERSHIP_LIABILITY; the CGL-style combined grant is X_HIRED_NONOWNED_AUTO. |  |
| AU_NON_OWNERSHIP_LIABILITY | Non-ownership liability (Item Five) | Liability for autos the insured does not own but uses for its business (e.g. employees' own cars). | Non-owned autos (Item Five); hired is AU_HIRED_AUTO_LIABILITY. |  |
| AU_HIRED_AUTO_PHYSICAL_DAMAGE | Hired auto physical damage (Item Four) | Physical-damage coverage for autos the insured hires or borrows. |  |  |
| AU_FULL_GLASS | Full window glass (no glass deductible) | Full window-glass coverage with no deductible for glass breakage. |  |  |
| AU_COVERAGE_EXTENSION | Carrier coverage-extension endorsement | A carrier's package of auto coverage extensions sold as one endorsement with its own premium. |  |  |
| AU_OTHER_AUTO_COVERAGES | Other auto coverages (carrier total line) | A carrier's catch-all line totaling other auto coverages. |  |  |
| AU_MANDATORY_BASIC_ECONOMIC_LOSS | Mandatory basic economic loss (NY) | New York mandatory basic economic loss (the required base no-fault benefit). |  |  |
