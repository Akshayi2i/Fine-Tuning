# Coverage-code meanings — DRAFT for expert review (line: `wc`)

> **THESE ARE AI-GENERATED DRAFTS. DO NOT SHIP WITHOUT A COVERAGE EXPERT'S REVIEW.**
>
> Written 2026-11-30 by Claude from each code's `shown_today` / `printed_as` in
> `configs/coverage_code_meanings.yaml` plus general commercial-lines knowledge. Nothing here is
> verified against the client's schema or an authority. Per the review's P2 rule, a coverage expert
> must approve them before they ship.
>
> **What a `meaning` is for:** the model is shown this short neutral sentence *instead of* one
> carrier's printed name, so it picks a code by what the coverage *is*, not by copying a name.
> **`tell_apart`** (optional): how to distinguish a look-alike code.
>
> **How to review:** check each DRAFT; edit in place; mark `OK?` as `y` / `edit` / `?`. When done,
> I'll transfer the approved rows into `configs/coverage_code_meanings.yaml` (it falls back to the
> printed name while a meaning is blank, so nothing breaks until then).
>
> `wc` has 3 codes — the three standard parts of a workers' comp policy. Companion drafts: `gl`
> (coverage_meanings_DRAFT_gl.md). `bopgl` (127) and `boppr` (130) still to come.

| Code | Shows today (reference) | DRAFT meaning | DRAFT tell_apart | OK? |
| --- | --- | --- | --- | --- |
| WC_PART_ONE | Part One – Workers compensation insurance (statutory benefits, states in Item 3.A) | Part One: pays the workers' compensation benefits the law of each listed state (Item 3.A) requires for a worker's job-related injury or illness. | Part One = the statutory WC benefits; Part Two (employers liability) is WC_EMPLOYERS_LIABILITY; Part Three (other states) is WC_OTHER_STATES. |  |
| WC_EMPLOYERS_LIABILITY | Part Two – Employers liability (limits: BI by accident each accident; BI by disease policy limit; BI by disease each employee) | Part Two: liability for a worker's job-related bodily injury by accident or by disease that falls outside the statutory WC benefits (e.g. a lawsuit against the employer), subject to the by-accident and by-disease limits. | Part Two = employers liability; the statutory WC benefits are Part One (WC_PART_ONE). |  |
| WC_OTHER_STATES | Part Three – Other states insurance (states listed in Item 3.C) | Part Three: extends the policy to the states listed in Item 3.C where the insured may start work during the term but which are not Part One states. | Part Three = the other-states extension; the primary statutory states are Part One (WC_PART_ONE). |  |
