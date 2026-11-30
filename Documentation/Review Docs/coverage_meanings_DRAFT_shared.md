# Coverage-code meanings — DRAFT for expert review (shared `X_` codes used by the trained lines)

> **THESE ARE AI-GENERATED DRAFTS. DO NOT SHIP WITHOUT A COVERAGE EXPERT'S REVIEW.**
>
> Written 2026-11-30 by Claude from each code's `shown_today` / `printed_as` in
> `configs/coverage_code_meanings.yaml` plus general commercial-lines knowledge. Nothing here is
> verified against the client's schema or an authority. Per the review's P2 rule, a coverage expert
> must approve them before they ship.
>
> These are the `shared` block's `X_` codes that the **7 trained lines** (`auto`, `gl`, `bopgl`,
> `boppr`, `dwelling_fire`, `health`, `wc`) use — fill once, reused by every line that references them.
> The first group below is used by the commercial lines; the second group (collision, comprehensive,
> PIP, UM/UIM, towing, rental, loss-of-use, water-backup) is pulled in by `auto` and `dwelling_fire`.
> Shared codes used ONLY by the untrained personal lines (homeowners, motorcycle, recreational_vehicle,
> ocean_marine, personal_auto, personal_umbrella) are left out. Companion drafts: `gl`, `wc`, `bopgl`,
> `boppr`, `auto`, `dwelling_fire`, `health`.
>
> **Review:** edit in place; mark `OK?` as `y` / `edit` / `?`.

| Code | Used by (trained) | Shows today (reference) | DRAFT meaning | DRAFT tell_apart | OK? |
| --- | --- | --- | --- | --- | --- |
| X_CYBER | bopgl, boppr | Cyber / data breach | Coverage for loss, liability, or response costs arising from a cyber incident or data breach. | The shared high-level cyber grant; the line-specific split (first-party vs liability) is `*_CYBER_FIRST_PARTY` / `*_CYBER_LIABILITY`. |  |
| X_EQUIPMENT_BREAKDOWN | bopgl, boppr | Equipment breakdown | Coverage for sudden mechanical or electrical breakdown of equipment (boiler & machinery). |  |  |
| X_MED_PAY | bopgl, boppr, gl | Medical payments | Pays medical expenses for third parties injured on the insured's premises or by its operations, regardless of fault. | No-fault med-pay to others; fault-based bodily-injury liability is the line's main liability code. |  |
| X_ORDINANCE_LAW | boppr | Ordinance or law | Added cost from enforcement of building codes after a covered loss (demolition, increased cost of construction). |  |  |
| X_HIRED_NONOWNED_AUTO | bopgl, boppr, gl | Hired and non-owned auto liability | Liability for autos the insured hires or that others own but use for the insured's business. | Hired/non-owned autos; the insured's own scheduled auto liability is the line's automobile-liability code. |  |
| X_ADDITIONAL_INSURED | bopgl, boppr, gl | Additional insured | Extends the policy to cover another party as an additional insured. | The generic additional-insured grant; the specific ones (vendors, owner of leased land, blanket-by-contract) are the line's own `*_ADDITIONAL_INSURED_*` codes. |  |
| X_PRIMARY_NONCONTRIBUTORY | gl | Primary and noncontributory | States that this policy pays first and will not seek contribution from another party's insurance. |  |  |
| X_WAIVER_OF_SUBROGATION | bopgl, gl | Waiver of subrogation | The insurer gives up its right to recover from a third party the insured has agreed not to pursue. |  |  |
| X_TERRORISM | gl | Terrorism (TRIA) | Coverage for loss from certified acts of terrorism under the federal terrorism program (TRIA). |  |  |
| X_VEHICLE_LIABILITY | auto | Liability for an auto | Liability (bodily injury and property damage) the insured is legally obligated to pay from owning or using a covered auto. | The auto liability grant; hired/non-owned is X_HIRED_NONOWNED_AUTO or the line's AU_ hired/non-owned codes. |  |
| X_PIP | auto | Personal injury protection / no-fault (basic, mandatory) | Basic mandatory no-fault benefits for the insured's own injuries regardless of fault. | Basic PIP; added PIP is AU_ADDITIONAL_PIP; optional basic economic loss is AU_OPTIONAL_BASIC_ECONOMIC_LOSS. |  |
| X_UM | auto | Uninsured motorists | Covers the insured's injuries caused by an at-fault driver who has no insurance. | Uninsured; underinsured/SUM is X_UIM. |  |
| X_UIM | auto | Underinsured / supplementary uninsured-underinsured (SUM) | Covers the insured's injuries caused by an at-fault driver whose limits are too low (underinsured / SUM). | Underinsured/SUM; no-insurance is X_UM. |  |
| X_COMPREHENSIVE | auto | Comprehensive (physical damage) | Physical-damage coverage for loss other than collision (fire, theft, glass, weather). | Other-than-collision; collision is X_COLLISION; named-peril is AU_SPECIFIED_CAUSES_OF_LOSS. |  |
| X_COLLISION | auto | Collision (physical damage) | Physical-damage coverage for the auto's collision with another object or overturn. | Collision; other-than-collision is X_COMPREHENSIVE. |  |
| X_TOWING | auto | Towing and labor / roadside assistance | Coverage for towing and labor (roadside assistance) after a disablement. |  |  |
| X_RENTAL | auto | Rental reimbursement | Reimburses rental of a substitute auto while a covered auto is being repaired. |  |  |
| X_LOSS_OF_USE | dwelling_fire | Loss of use / additional living expense / fair rental value | Pays additional living expense or lost rental value while the dwelling is uninhabitable after a covered loss. |  |  |
| X_WATER_BACKUP | dwelling_fire | Water or sewer backup | Coverage for damage from backup of water through sewers or drains. |  |  |
