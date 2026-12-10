# Changelog - dwelling_fire canonical schema


## 1.4.0 - 10 December 2026 (additive; cycle-3 answer keys)

The cycle-3 delivery's answer keys code coverages this line's list did not hold; the project owner confirmed the answer keys correct and decided the codes join the list (Akshay, 2026-12-10). Nothing is removed or renamed.

- **Codes listed (14):**
  - `DF_BROAD_FORM_MIN_PREM_ADJUSTMENT` (new code) - printed as `Broad Form Min Prem Adjustment`; 2 policies.
  - `DF_CANINE_LIABILITY` (new code) - printed as `Canine Liability Limit`; 2 policies.
  - `DF_DEBRIS_REMOVAL_EXTENSION` (new code) - printed as `ML-366 Debris Removal Extensions`; 2 policies.
  - `DF_HAZARDOUS_CONDITIONS_OCCUPANCY` (new code) - printed as `Hazardous Conditions - Occupancy`; 9 policies.
  - `DF_LEAD_EXCLUSION` (new code) - printed as `FL-59 0697-Lead Exclusion`, `ML-59 - Lead Exclusion`; 15 policies.
  - `DF_PM_ERRORS_OMISSIONS` (new code) - printed as `Property Management Errors & Omissions`; 2 policies.
  - `DF_PROTECTIVE_DEVICE_CREDIT` (new code) - printed as `ALARM SYSTEM`, `ML-216 - Protective Devices`, `ML-216 Premises Alarm or Fire Protection System`, `Premises Alarm`; 12 policies.
  - `DF_RELATED_STRUCTURE_EXCLUSION` (new code) - printed as `ML-56 - Related Private Structure Exclusion`; 1 policy.
  - `DF_TENANT_PROTECTOR_CONTENTS` (new code) - printed as `Tenant Protector Plan – Tenant Contents`; 2 policies.
  - `DF_TENANT_PROTECTOR_LIABILITY` (new code) - printed as `Tenant Protector Plan – Limit of Liability`; 2 policies.
  - `DF_TRAMPOLINE_EXCLUSION` (new code) - printed as `FL-52A 1298-Trampoline Exclusion`, `FL-52A Trampoline Exclusion`, `Trampoline Exclusion`; 8 policies.
  - `X_ORDINANCE_LAW` (shared code listed) - printed as `Ordinance Law - Coverage A`, `Ordinance Law - Coverage B`, `Ordinance Law - Coverage C`; 2 policies.
  - `X_PRODUCTS_COMPLETED_OPS` (shared code listed) - printed as `Products and Completed Operations`; 2 policies.
  - `X_TERRORISM` (shared code listed) - printed as `CERTIFIED TERRORISM LOSS`, `Terrorism & Political Violence Coverage`; 4 policies.

## 1.3.0 - 29 November 2026 (additive; corpus audit, second pass on top of 1.6.0)

Second pass of the corpus audit (UAT I&K, 24K GOLD, Source_Data Sorted), applied on top of 1.2.0. Each item was checked against 1.2.0 first; only true gaps are added. Nothing is removed, renamed, retyped or made required.

`dwelling_fire.json` (`fideon:schema_version` 1.2.0 -> 1.3.0; `fideon:common_model_version` 1.6.0 -> 1.7.0):
- Block: the common `rating_exposures` block is composed and listed in `fideon:blocks_used`. The USLI CPL 150 `PREMIUM COMPUTATION` table (`Loc / Classification / Code No. / Premium Basis / Rate / Advance Premium`, e.g. `Dwellings - two-family (Tenant Occupied)`, code 63011, `Per Dwelling`) is compared row by row instead of sitting in `additional_fields` under labels built from the class text. Same block as gl (the USLI LQ 150 table) and commercial_fire.
- `fideon:coverage_codes`: the three new codes below, appended.

`dwelling_fire.coverage_codes.yaml` (`schema_version` 1.3.0, `common_model_version` 1.7.0):
- New codes: `DF_FLOOD` (`Flood Coverage`) and `DF_EARTH_MOVEMENT` (`Earth Movement Coverage`), both `per_occurrence`: printed `Excluded`, with a Coverage Selected Y/N grid and deductible rows, on the Spinnakar landlord binder (Renewal_01, Endo_01). The excluded state is the comparison value. `DF_MOLD` (`sublimit`): `$5,000 Limit for Mold when it is related to an Insured Loss. Must Be Reported Within 6 Months of the Insured Loss.` (Fortegra, 4 documents); alias `Limit for Mold when it is related to an Insured Loss`. No 1.2.0 code covers flood, earth movement or mold.
- Not added as a code: `DF_SERVICE_LINE`. Spinnakar's `Service Line Coverage` is the underground utility service line grant, already `DF_UNDERGROUND_UTILITY_LINE` (1.2.0); the printed name is added as its alias instead.
- Aliases: `DF_COV_A` + `Dwelling Limit` (Spinnakar), `Coverage A Dwelling` (USLI); `DF_COV_C` + `Contents Coverage` (Spinnakar); `DF_COV_L` + `Coverage L - Personal Liability` (USLI); `X_LOSS_OF_USE` + `Loss of Rents` (Spinnakar), `Coverage D Fair Rental Value` (USLI); `X_MED_PAY` + `Coverage M - Medical Payments to Others` (USLI); `X_EQUIPMENT_BREAKDOWN` + `Equipment Breakdown Coverage` (Spinnakar); `DF_UNDERGROUND_UTILITY_LINE` + `Service Line Coverage` (Spinnakar). `carriers` counts updated (Spinnakar and USLI are new to the line).
- Already in 1.2.0, not repeated: `Coverage B - Related Private Structures on the Premises` (DF_COV_B), `Coverage L - Premises Liability Coverage` (DF_COV_L), `Coverage D - Additional Living Expense or Loss of Rent` (X_LOSS_OF_USE), all Madison Mutual; USLI `Coverage B Other Structures` normalises to the 1.2.0 alias `Coverage B - Other Structures`.
- Held back: Spinnakar `Premises Liability Coverage` (the Coverage L limit row) for `DF_COV_L`: the name is already an alias of `DF_PREMISES_LIABILITY_ENDORSEMENT` (the Madison FL-OLT form row), so it would clash. See CHANGE_REQUESTS_dwelling_fire.md CR-DF-04.

`dwelling_fire.crosswalk.yaml`: `to_schema` 1.3.0 (no path change). `dwelling_fire.fields.md`: rows for the `rating_exposures[]` fields the USLI table prints. Available through common model 1.7.0 (no path change here): `buildings[].garage_type` (Spinnakar questionnaire, Madison Mutual); the shared aliases of `X_TERRORISM` (`Terrorism & Political Violence Coverage`) and `X_PRODUCTS_COMPLETED_OPS` (`Products and Completed Operations`), both printed Excluded by Spinnakar; the `producer.commission_percent` alias `Agent Commission` (USLI via RPS). The prompt schema is regenerated by the lead.

## 1.2.0 - 29 November 2026 (additive; source data Final and UAT I&K Final documents)

Read: the 31 dwelling fire documents of the corpus, 5 carriers (Dryden Mutual, Leatherstocking Cooperative Insurance Company, Madison Mutual, NYCM Insurance, North Country Insurance Company), one or more documents per template. Counts are corpus documents / carriers that print the label. Nothing is removed, renamed, retyped or made required.

`dwelling_fire.json` (`fideon:schema_version` 1.1.0 -> 1.2.0):
- Field aliases (root `fideon:aliases`): `policy.effective_date` / `policy.expiration_date` + `Policy Period` (Dryden, 2/1); `producer.agency_name` + `Agency Information` (4/2); `producer.address` + `Agency Address` (2/1); `locations[].location_number` + `Location Number` (2/1); `locations[].address` + `Location Description and Address` (2/1); `locations[].distance_to_fire_station` + `Miles to Fire Department` (2/1); `buildings[].cause_of_loss` + `Cause of Loss Form` (2/1), `Causes of Loss Form` (9/1), `Basic Form` (NYCM); `buildings[].year_built` + `Construction Year` (5/1); `buildings[].protective_devices[]` + `Type of Device` (1/1); `buildings[].occupancy` + `Occupied` (NYCM); `buildings[].description` + `Structure` (North Country); `coverages[].valuation` + `Rating Basis - Residence` (9/1), `Settlement` (North Country); `coverages[].limits[].description` + `Description of Structure` (2/1); `premium.surcharges[].amount` + `New York State Fire Surcharge` (2/1); `premium.taxes_fees[].amount` + `NYS Fire Premium Fee` (1/1); `premium.total` + `Revised Annual Premium` (1/1); `document.transaction_effective_date` + `Transaction Effective` (2/1); `document.transaction_reason` + `POLICY CHANGE` (2/2); `interested_parties[].name` + `Mortgagee Information` (2/1), `MORTGAGEE(S)` (13/2), `ADDITIONAL INTEREST(S)` (2/1), `Special Interests`, `Name and Address` (1/1); `interested_parties[].party_type` + `Interest` (3/2), `Interest Type` (1/1); `interested_parties[].rank` + `Rank` (1/1).
- `fideon:coverage_codes`: the nine new codes below.

`dwelling_fire.coverage_codes.yaml` (`schema_version` 1.2.0):
- New codes: `DF_AUTOMATIC_INCREASE` (Dryden FL-10 `Auto Increase in Insurance`, Leatherstocking `SM-26 Automatic Increase, ACV` / `, RC`, Madison MM FL-10, NYCM `INFLATION GUARD`: 29/4); `DF_DISAPPEARING_DEDUCTIBLE` (Madison MM FL-39, 1/1, a deductible concept); `DF_PERSONAL_PROPERTY_REPLACEMENT_COST` (Madison MM FL-55, Dryden VIP list: 4/2); `DF_PREMISES_LIABILITY_ENDORSEMENT` (the FL-OLT form row and its premium, as in homeowners: Dryden, Madison: 11/2; the Coverage L limit stays `DF_COV_L`); `DF_PRIVATE_STRUCTURES_SPECIFIED` (Madison FL-48 scheduled structures with their own limits, as `HO_PRIVATE_STRUCTURES_INCREASED`: 2/1; `per_occurrence`, `per_item`); `DF_UNDERGROUND_UTILITY_LINE` (Leatherstocking FL-342, Dryden VIP list: 5/2; `per_occurrence`); `DF_VIP_ENDORSEMENT` (Dryden DFL-153P, 2/1); `DF_WATER_DAMAGE_HIGHER_LIMITS` (Leatherstocking, 2/1; `per_occurrence`); the shared `X_ADDITIONAL_INSURED` (Leatherstocking FL-41 / FL-41L, North Country NC-FL-315A: 3/2), also added to `shared_codes_used`.
- Aliases of 5 existing codes: `DF_COV_B` + `Coverage B - Other Structures` (Dryden 2/1), `Coverage B - Related Private Structures on the Premises` (Madison 9/1); `DF_COV_L` + `Coverage L - OLT - Premises Liability` (Leatherstocking 5/1), `Coverage L - Premises Liability Coverage` (Madison 9/1); `X_LOSS_OF_USE` + `Coverage D - Addl.Living Exp. and Loss of Rent` (4/2), `Coverage D - Additional Living Expense and Loss of Rent` (5/1), `Coverage D - Additional Living Expense or Loss of Rent` (9/1), `Increased Limit (Coverage D)` (1/1); `X_MED_PAY` + `Coverage M - OLT - Premises Med Pay - Per Person` / `- Per Occurrence` (5/1), `Coverage M - Premises Medical Payments` (9/1); `X_WATER_BACKUP` + `ML-WD Water Damage` (1/1).
- Note: the 26 October alias `Related Private Structures - Specified` stays under `DF_COV_B`; moving it to `DF_PRIVATE_STRUCTURES_SPECIFIED` would be a rename (next major version).

`dwelling_fire.crosswalk.yaml`: `to_schema` 1.2.0 (no path change). `dwelling_fire.fields.md`: rows for `buildings[].cause_of_loss`, `buildings[].description` and `interested_parties[].party_type` (common model 1.5.0 fields this release gives printed labels). `fideon:common_model_version` is left for the lead to re-pin (1.6.0). The prompt schema is regenerated by the lead.

## 1.1.0 - 26 October 2026 (new coverage codes; minor version)

`dwelling_fire.coverage_codes.yaml` and `dwelling_fire.json`: four new codes: `DF_LANDLORDS_CONTENTS` (FL-130 Landlords Contents; `per_occurrence`), `DF_CONDOMINIUM_SHARED_OWNERSHIP` (FL-5 Condominiums and Shared Ownership Housing), `DF_VALUE_PLUS` (Value Plus Endorsement; `other`) and the shared `X_EQUIPMENT_BREAKDOWN` (aliases `Equipment Breakdown`, `FL-345 Equipment Breakdown`; `per_occurrence`), read by `leatherstocking/dwelling_fire.yaml` and `usli/dwelling_fire.yaml`. `fideon:schema_version` 1.0.0 -> 1.1.0. No field, crosswalk or `dwelling_fire.fields.md` change; the common model is untouched. Prompt schema, section files and fine-tuning parity fixtures regenerated; the fine-tuning repository must regenerate from the same canonical files.

## Aliases - 26 October 2026 (registry printed names; no version change)

`dwelling_fire.coverage_codes.yaml`: aliases only, printed names read by the Leatherstocking, Madison Mutual and USLI registry entries: `DF_COV_B` + `Coverage B - Private Structures`, `Related Private Structures - Specified`; `DF_COV_L` + `Coverage L - Farm Premises Liability Coverage`; `X_LOSS_OF_USE` + `Coverage D - Additional Living Expense & Loss of Rent`. No code, field or default limit type changes; `dwelling_fire.json` and the prompt schema are unchanged.

## Coverage codes, default limit types - 10 October 2026 (no version change)

`dwelling_fire.coverage_codes.yaml`: `default_limit_types` of three codes, the kind L1 gives a printed limit when nothing printed in its cell or its coverage name decides (`fideon.l1.spec21.limits_from`; no other reader uses the field):
- `DF_COV_L` `[per_occurrence, aggregate]` -> `[per_occurrence]`. Two defaults never decide, so every unqualified premises-liability limit came out `other`; every carrier of the line prints an aggregate with its own qualifier (`Aggregate Limit`), and the bare figure is the occurrence limit (Leatherstocking `(Each Occurrence)` beside the cell, North Country `Occ`).
- `X_LOSS_OF_USE` `[per_occurrence, other]` -> `[per_occurrence]`, as every seed of the line records it.
- `X_MED_PAY` `[per_occurrence, per_person, per_accident]` -> `[per_person, per_accident]`: the order of SPEC_21 4.2.2's split limit, so North Country's `$5,000 Per/$10,000 Acc` reads as per person / per accident. A qualifier printed in the name or cell still decides first (Leatherstocking's `- Per Occurrence` row stays per occurrence).

No field, code or alias changes, so `fideon:schema_version` stays 1.0.0 and the prompt schema is unchanged (it does not carry the codes file). The fine-tuning repository's copy of the codes file is now behind by these three lines: CR-DF-03.

## Common model 1.1.0 - 09 October 2026 (no version change)

Re-pinned to `common_model.json` 1.1.0: `fideon:common_model_version` "1.0.0" -> "1.1.0". No field change: `fideon:schema_version` stays 1.0.0, and the prompt schema (`config/canonical_schema/prompt/policy_check/dwelling_fire.prompt.json`) is unchanged by the pin. Common model 1.x is additive (SPEC_21 4.2.7), so the schema composes 1.1.0 as it composed 1.0.0. The fine-tuning repository's copy of this schema carries the same pin since its commit c8df4bb (9 October 2026); with it the two files are byte-identical again, and both repositories' loaders compose it.

## 1.0.0 - 05 October 2026 (SPEC_21 Phase 2; awaiting project-owner approval)

First SPEC_21 schema of the line. It replaces the pre-SPEC_21 `dwelling_fire.json` (1.5.0, pre-SPEC_21), which was generated from carrier-shaped blocks and did not compose the common model; that file is not carried over (SPEC_21 4.1).

**Built from** all 16 seed golds of 4 carriers (Dryden Mutual, Leatherstocking Cooperative Insurance Company, NYCM Insurance, North Country Insurance Company), the draft schema and coverage codes used for the SPEC_21 engine-test twins of this line (synth_core 0.1.2, batches TEST-SYN-PDF-PC-DF-901/-902), and the line's L1 registry YAMLs. Every gold of the line validates against this schema (check C1).

**Contents:**
- Composes `common_model.json` 1.0.0 by `$ref`: the envelope (document, carrier, producer, named_insured, policy, lob_parts, coverages, deductibles, interested_parties, premium, billing, forms_and_endorsements) plus `locations`, `buildings`. `rating_modifiers` (listed for dwelling_fire in `lob_schema_map.yaml`) is left out: no dwelling fire seed fills it; the printed credits and surcharges are `premium.discounts[]`/`surcharges[]`.
- 168 core leaves (budget 80-300); 95 of them are printed on the current seeds. No LOB block: no concept the seeds print lacks a common-model home.
- `fideon:mandatory_fields`: `carrier.name`, `named_insured.primary_name`, `policy.policy_number`, `policy.effective_date`, `policy.expiration_date`, `coverages[].limits[].amount`.
- `fideon:audit_rules`: the common model's default rules without `claims_made_terms.retroactive_date <= policy.effective_date` (no claims-made terms on a personal line), plus: ``coverages[coverage_code=DF_COV_C].limits[limit_type=per_occurrence].amount` <= `coverages[coverage_code=DF_COV_A].limits[limit_type=per_occurrence].amount``; `premium.total == sum(coverages[].premium) + sum(forms_and_endorsements[].premium) + sum(premium.items[].amount) + sum(premium.surcharges[].amount) + sum(premium.taxes_fees[].amount) ± 0.01`
- `fideon:aliases`: printed labels per core field, read from every seed (`dwelling_fire.fields.md`).
- 17 coverage codes (14 LOB, 3 shared `X_`) in `dwelling_fire.coverage_codes.yaml`; every limit is inside `coverages[]`.
- Crosswalk `dwelling_fire.crosswalk.yaml` from the registry paths: 19 new, 4 overflow, 0 drop.

**Changes from the engine-test draft:**
- Written into `config/canonical_schema/policy_check/` as the line's schema (the engine-test drafts lived in a scratch copy of `canonical_schema/` and said 'one-seed draft, not for policy_check').
- Description, status and `fideon:built_from` state the real basis (all seeds of the line); the draft text that named one or two seeds is gone.
- The default rule `claims_made_terms.retroactive_date <= policy.effective_date` is removed (no claims-made terms on a personal line, and the block is not composed).
- `fideon:aliases` added: printed labels per core field from every seed of the line.
- Coverage codes: one code per printed coverage; draft duplicates merged (`replaces_draft_codes` in the codes file), aliases taken from every seed's printed coverage names.
- `fideon:coverage_codes` is a plain list of the codes; the per-code detail lives only in the coverage codes file.
- `rating_modifiers` removed (no seed fills it).
- The Dryden Mutual application gold used `HO_COV_A/B/C` and `X_PERSONAL_LIABILITY` for 'Premises Liability' are mapped to `DF_COV_A/B/C` and `DF_COV_L`.
- The policy-term rule is kept: NYCM prints the term.

**Seed golds to re-code at review** (the coverage code a gold uses differs from the canonical code; the gold still validates, the code only changes the comparison key):

- `Dryden Mutual/dryden_mutual_dfire_app`: HO_COV_A -> DF_COV_A (x2); HO_COV_B -> DF_COV_B (x2); HO_COV_C -> DF_COV_C (x2); X_PERSONAL_LIABILITY -> DF_COV_L (x2)

**Open for the project owner:**
- Approve the field list (`dwelling_fire.fields.md`).
- `rating_modifiers` in `lob_schema_map.yaml` blocks_used: drop it for dwelling_fire, or name the documents that print rating modifiers (common-model owner edits the map).
- L1 routes only the Leatherstocking seeds to dwelling_fire (registry_inventory_dwelling_fire.csv); Dryden Mutual, NYCM and North Country have no dwelling_fire routing yet (Phase 3, L1 owner).
