# Changelog - auto canonical schema (commercial auto)


## 2.3.0 - 10 December 2026 (additive; cycle-3 answer keys)

The cycle-3 delivery's answer keys code coverages this line's list did not hold; the project owner confirmed the answer keys correct and decided the codes join the list (Akshay, 2026-12-10). Nothing is removed or renamed.

- **Codes listed (1):**
  - `X_HIRED_NONOWNED_AUTO` (shared code listed) - printed as `Hired and Non-Owned Auto`; 1 policy.

## 2.2.0 - 29 November 2026 (additive; source data Final and UAT I&K Final documents)

Source: 31 distinct commercial auto documents of 8 carriers, read in place for printed labels only (no value is kept): the 42
inventory rows of the auto folders (7 carriers: The Hartford, Merchants Mutual, National Liability & Fire, National Union, Preferred
Mutual, Progressive, Utica Mutual; a SRC and a UAT copy of one file counted once) and the business auto part of one Arch package
policy. Read: the declarations, Items Two to Six, the schedules of covered autos, the New York PIP / added PIP / OBEL schedules, the
loss payee and rental reimbursement schedules, the premium and installment pages, the Merchants rating worksheet, the New York ID
cards; National Liability & Fire's text layer does not decode, so its two later policies were read from page renders (the template is
the one the readable renewal prints). Composes common model 1.5.0 unchanged (`fideon:common_model_version` is left for the lead).
Nothing is removed, renamed, retyped or made required. Counts are documents / carriers that print the label.

- **New codes** (`auto.coverage_codes.yaml`, 24 -> 27; `fideon:coverage_codes` in `auto.json`):
  - `AU_NY_MUTUAL_AID` (default `per_accident`): the New York mutual aid endorsement (CA 20 25), which prints its own limit of
    insurance and premium (2 / 2: National Union, Arch). A coverage grant by form with a limit (SPEC_21 4.3).
  - `AU_PROPERTY_PROTECTION_INSURANCE` (default `per_accident`): the Michigan property protection insurance row of the ISO
    declarations (CA DS 03 11 20, Hartford HA 00 50) and Merchants' schedule of autos (6 / 3).
  - `AU_MEDICAL_EXPENSE_INCOME_LOSS` (default `per_person`): the Virginia medical expense and income loss benefits row (2 / 2).
- **Code aliases** (printed names of existing coverages):
  - `X_PIP`: `New York Mandatory Personal Injury Protection` (24 / 7), `Other Reasonable and Necessary Expenses` (13 / 2),
    `Mandatory Personal Injury Protection (P.I.P.)`, `P.I.P. Selection` (2 / 1 each), `No-Fault / PIP` (2 / 1).
  - `AU_ADDITIONAL_PIP`: `Additional Death Benefit` (18 / 3), `Added P.I.P.` (16 / 3), `Total Additional Personal Injury
    Protection Limits` (16 / 3), `New York Added Personal Injury Protection` (5 / 1), `Total Added Personal Injury Protection
    Limits` (4 / 1), `Add'l No-Fault / PIP` (2 / 1).
  - `AU_OPTIONAL_BASIC_ECONOMIC_LOSS`: `New York Optional Basic Economic Loss Coverage` (18 / 2), `O.B.E.L.` (2 / 1).
  - `AU_AGGREGATE_NO_FAULT_BENEFITS`: `Total - All P.I.P. Coverages`, `Total - All P.I.P. Coverages (Excluding Death Benefits)`,
    `NY P.I.P. Total`, `New York P.I.P. Total` (2 / 1 each: Utica's New York supplemental declarations, the total limit of all PIP
    coverages and the PIP premium total).
  - `AU_SPECIFIED_CAUSES_OF_LOSS`: `Specified Cause of Loss` (6 / 2), `Spec. Causes` (2 / 1), `Spec. Causes of Loss` (1 / 1).
  - `X_MED_PAY`: `Auto Med. Pay` (6 / 2). `X_UM`: `Statutory Uninsured Motorists`, `Statutory Uninsured Motorists Coverage`
    (15 / 5). `X_UIM`: `Supplementary Uninsured/Underinsured Motorist Coverage` (13 / 3), `Underinsured Motorists (When Not
    Included In Uninsured Motorists Coverage)` (2 / 2). `AU_SUPPLEMENTAL_SPOUSAL_LIABILITY`: `Supplemental Spousal Liability (SSL)`
    (1 / 1). `X_WAIVER_OF_SUBROGATION`: `Blanket Waiver of Subrogation Fee`; `X_ADDITIONAL_INSURED`: `Blanket Additional Insured
    Fee` (3 / 1 each, Progressive's premium rows). `AU_NON_OWNERSHIP_LIABILITY`: `Schedule For Non-ownership Covered Autos
    Liability`, `Non-ownership Covered Autos Liability` (1 / 1, the ISO 2019 Item Five name).
- **Field aliases** (`auto.json` root `fideon:aliases`):
  - The Vehicle fields common model 1.5.0 added (CR-AU-03), which had no printed label in this line: `vehicles[].class_code`
    `Class` (8 / 4), `Class Code`, `CLASS CODE` (5 / 2); `vehicles[].size_class` `Size Class` (13 / 1), `Size` (2 / 2);
    `vehicles[].gross_vehicle_weight` `GVW` (21 / 5), `GVW/Seats`, `GVW or Seating Cap.`, `Size, GVW, GCW, Seating Capacity`,
    `Size GVWR, GCW Or Vehicle Seating Capacity`; `vehicles[].seating_capacity` `Seating Capacity` (9 / 5), `Seats`;
    `vehicles[].radius` `Radius` (25 / 6), `Radius Of Operation`; `vehicles[].age_group` `Age Grp` (4 / 1), `Age Group`;
    `vehicles[].rating_factors` `Primary Factor`, `Secondary Factor` (5 / 1), `Primary Rating Factor`, `Secondary Rating Factor`
    (1 / 1); `vehicles[].total_premium` `Vehicle Total` (18 / 3), `Auto Total` (5 / 1); `vehicles[].garaging_address`
    `Garaging Address` (13 / 1), `Garaging City, State`, `Town And State Where The Covered Auto Will Be Principally Garaged`,
    `Principal Garaging`.
  - Other units: `vehicles[].vehicle_number` `Auto No.` (19 / 3), `Veh No.` (13 / 1), `Covered Auto Number`; `vehicles[].make`
    `Trade Name`, `Make & Model`; `vehicles[].use` `Business Use` (6 / 2); `vehicles[].stated_amount` `Stated Limit or ACV`;
    `locations[].territory` `Ter.`; `interested_parties[].applies_to` `Applicable to Auto` (5 / 1); `interested_parties[].name`
    `Loss Payee Name and Address` (9 / 1), `Schedule of Additional Interest(s)`; `rating_exposures[].exposure_amount` `Estimated
    Cost of Hire for Each State` (13 / 1), `Estimated Annual Cost of Hire for Each State`.
  - Envelope: `premium.items[].amount` `Premium for Endorsements` (17 / 4); `premium.discounts[].amount` `Companion Policy
    Discount` (13 / 1), `Premium Discounts` (5 / 1); `premium.minimum_earned` `Policy Subject to a Fully Earned Policywriting
    Minimum Premium of`; `premium.taxes_fees[].amount` `Taxes, Fees and Surcharges`, `Total Taxes / Surcharges`;
    `lob_parts[].premium` `Estimated Coverage Part Premium`; `billing.account_number` `Billing No.`, `Account No.`;
    `policy.audit_period` `Audit Period (If Applicable)` (14 / 2); `policy.rating_state` `Predominant State`;
    `policy.prior_policy_number` `Renewal of Number`, `Expiring Policy #`; `policy.policy_number` `Renewal Policy #`,
    `Policy/Quote No.`; `carrier.name` `Name & Address of Issuer` (14 / 2), `Company Name` (3 / 3), `Name & Address of Insurer`;
    `carrier.claims_phone` `Report ALL Accidents To`; `producer.producer_code` `Producer Number`;
    `document.transaction_effective_date` `Endorsement Effective` (12 / 4), `Policy Changes Effective`;
    `countersignature.representative_name` `Countersignature Of Authorized Representative`; `named_insured.primary_name`
    `Insured's Name` (4 / 1), `Named Insured & Address`; `named_insured.entity_type` `Form of Named Insured's Business`;
    `named_insured.additional_named_insureds[].name` `Schedule of Named Insureds`; `forms_and_endorsements[].form_number` `Forms
    and Endorsements Applying to This Coverage Part` (3 / 2), `Schedule of Forms and Endorsements at Policy Inception`.
- **`fideon:lob_block`, `fideon:built_from`:** one sentence on the Vehicle fields; the new carriers and corpus listed.
- **Left as `additional_fields`** (one carrier, no comparison value): `Fleet/Non-Fleet`, `Tax Loc`, `PE Code`, `Insured's #`,
  `Seq. No.`, `In-Tow Premium` and `Cargo Premium` columns printed empty, the rating worksheet's rate-modification grid
  (`rating_modifiers[]` where printed with a factor), `Countersigned At`.
- **Common-model requests (not applied here):** the insurer's officer signatures (President, Secretary) printed by 16 auto
  documents of 5 carriers (CR-WC-08 item 3 again, now with auto evidence). See the findings of the 29 November 2026 update.
- **Derived files not regenerated here:** `prompt/policy_check/auto.prompt.json`, `prompt/sections/auto/*`, the manifest and
  the FSM hash fixture; the lead's build regenerates them.

## 2.1.0 - 27 October 2026 (additive; commercial-line template audit: Liberty Mutual NY and Guard declarations, Main Street America vehicle block)

Composes common model 1.5.0 (was 1.1.0); the common model's new optional fields are available to this line without a path change.

- New code AU_MANDATORY_BASIC_ECONOMIC_LOSS (default per_person); aliases `Mandatory PIP`, `Mandatory Personal Injury Protection`, `Other Necessary Expenses (per day)` (X_PIP), `Business Auto Enhancement Endorsement` (AU_COVERAGE_EXTENSION), `Combined Single Limit` (X_VEHICLE_LIABILITY).
- Derived files regenerated: `prompt/policy_check/auto.prompt.json`, `prompt/sections/auto/*`, `prompt/manifest.json`, the FSM hash fixture.

## Aliases - 26 October 2026 (Main Street America and Guard printed names; no version change)

`auto.coverage_codes.yaml`: aliases only, so `auto.json` (2.0.0) and the prompt schema are unchanged. `X_UIM`: `Supplementary Uninsured and Underinsured`, `Supplementary Uninsured and Underinsured Motorists (SUM)`, `Supplementary Uninsured/ Underinsured Motorists Coverage (SUM)`; `X_PIP`: `Death Benefit`, `Maximum Monthly Work Loss`, `Other Necessary Expenses`; `AU_OPTIONAL_BASIC_ECONOMIC_LOSS`: `Optional Basic Economic Loss (O.B.E.L.)`; `AU_COVERAGE_EXTENSION`: `Business Auto Broad Form Endorsement`; `X_WAIVER_OF_SUBROGATION`: `Blanket Waiver of Subrogation Endorsement`; `X_ADDITIONAL_INSURED`: `Additional Insured When Required by Contract`; `X_COMPREHENSIVE`: `Physical Damage Comprehensive Coverage`. Already matching: `Aggregate No-Fault Benefits`, the `Physical Damage ...` Specified Causes, Collision and Towing names. Not done: a bare `Combined Single Limit` alias of `X_VEHICLE_LIABILITY` (the caption is printed under uninsured motorists rows as well; the registry should pin it).

## Alias - 15 October 2026 (Merchants Mutual commercial auto policy; no field change)

`auto.coverage_codes.yaml`: `X_UIM` + `Supplementary Uninsured/Underinsured`, the SUM row name as the first line of Merchants Mutual's Item Two schedule (MU 72 50) prints it in a full commercial automobile policy (read by `merchants_mutual/auto.yaml`). No new code; `auto.json` is unchanged.

## Alias - 12 October 2026 (Merchants Mutual policy change endorsement; no field change)

`auto.coverage_codes.yaml`: `AU_FULL_GLASS` + `Full Safety Glass Coverage`, the coverage name as Merchants Mutual's schedule of autos and related coverages (MU 72 51) prints it in a commercial automobile policy change packet (read by `merchants_mutual/auto.yaml`, now a measured entry). No new code; `auto.json` and the prompt schema are unchanged (`tools/build_prompt_schemas.py --check`: current).

## 2.0.0 - 10 October 2026 (SPEC_21; draft for the owner's approval)

`auto.json` is rewritten as a SPEC_21 schema on common model 1.1.0. It replaces the generated pre-SPEC_21 file
(`fideon.canonical.commercial_auto` 1.5.0, built by `scripts/build_canonical_policy.py` from a supplied template),
which was self-contained and did not compose the common model.

- **Envelope and blocks:** the common envelope plus `locations` (garaging), `vehicles`, `drivers`,
  `rating_exposures`, `rating_modifiers` and `countersignature`, all by `$ref` to `common/common_model.json`. The
  vehicles and drivers blocks are the ones personal_auto uses. No LOB block and no local `$defs`
  (`tools/check_lob_defs.py`: no duplicate definitions).
- **Built from** the labels the line's 11 single-LOB seed documents of 5 carriers print (Glatfelter / National
  Union, The Hartford, Merchants Mutual, Preferred Mutual, Progressive; `source data/<Carrier>/autob/`, read in
  place), every field of the legacy schema and the line's registry YAMLs (`*/auto.yaml`, `progressive/autob.yaml`).
- **How a business auto policy is held:**
  - Item Two (schedule of coverages and covered autos) and Progressive's outline of coverage: one `coverages[]`
    entry per coverage, with `covered_auto_symbols`, `limits`, `deductibles`, `premium` and `included`.
  - Item Three (schedule of covered autos you own): one `vehicles[]` entry per auto; the auto's own limits,
    deductibles and INCL / No Coverage marks are `coverages[]` entries with `applies_to` the vehicle; the auto's
    premium by coverage is `premium.items[]` (`unit_type: coverage`, `coverage_code`, `applies_to`), its total a
    `unit_type: vehicle` item. Item Two's premiums are the policy totals, so the per-auto premiums are their
    breakdown and are not counted a second time in `coverages[]`.
  - Items Four and Five (hired and non-owned autos): an `AU_HIRED_AUTO_LIABILITY` /
    `AU_NON_OWNERSHIP_LIABILITY` coverage plus a `rating_exposures[]` row (cost of hire, rate, number of
    employees, premium).
  - A vehicle's printed garaging town, state, ZIP and territory are a `locations[]` entry
    (`garaging_location_ref`).
- **Coverage codes** (`auto.coverage_codes.yaml`, 23): the shared `X_VEHICLE_LIABILITY`, `X_PIP`, `X_MED_PAY`,
  `X_UM`, `X_UIM`, `X_COMPREHENSIVE`, `X_COLLISION`, `X_TOWING`, `X_RENTAL`, `X_ADDITIONAL_INSURED`,
  `X_WAIVER_OF_SUBROGATION`, and `AU_` codes for the New York no-fault parts printed as their own coverages
  (`AU_ADDITIONAL_PIP`, `AU_OPTIONAL_BASIC_ECONOMIC_LOSS`, `AU_AGGREGATE_NO_FAULT_BENEFITS`, as personal_auto
  keeps them apart), `AU_SUPPLEMENTAL_SPOUSAL_LIABILITY`, `AU_SPECIFIED_CAUSES_OF_LOSS`,
  `AU_HIRED_AUTO_LIABILITY`, `AU_NON_OWNERSHIP_LIABILITY`, `AU_HIRED_AUTO_PHYSICAL_DAMAGE`,
  `AU_DOWNTIME_RENTAL_TOWING`, `AU_FULL_GLASS`, `AU_COVERAGE_EXTENSION` and `AU_OTHER_AUTO_COVERAGES`. Aliases are
  the printed coverage names; L1 codes a printed row by them (`fideon/l1/spec21.py coverage_code_for`).
- **Mandatory fields and audit rules:** the common model's minimum mandatory fields; `fideon:default_audit_rules`
  without the claims-made rule (commercial auto is occurrence-based).

Major version: a new schema shape (SPEC_21 4.1). Crosswalk `auto.crosswalk.yaml` (`from_schema` 1.5.0,
`to_schema` 2.0.0): all 496 legacy leaves plus the two registry paths that are not legacy leaves, 498 entries
(352 `new`, 140 `overflow`, 6 `drop`). The envelope paths the legacy file shares with the legacy gl.json 1.5.0
(same generator) are mapped as `gl.crosswalk.yaml` maps them; `coverages[].coverage_type` is dropped as the line
itself. Drops awaiting reviewer approval: `document.document_type`, `document.source_carrier_folder`,
`document.source_system`, `signature.has_signature`, `coverages[].coverage_type`,
`auto.no_fault_benefits.is_applicable`.

`registry_migrate --lob auto`: no registry path changes (the line's 40 entries declare 9 canonical paths, in
`utica_first/auto.yaml`, all at the same SPEC_21 path). `registry_lint --lob auto --strict`: OK on all 40.

**Seeds:** 11 DRAFT seed golds (`seeds/auto/<Carrier>/`), pending reviewer sign-off (Shachindra Thakar).

**Pipeline:** `auto.prompt.json` generated (new), with the prompt-schema manifest and a new
`policy_check/auto` hash in `vlm_server/fsm/tests/fixtures/schema_hashes.json`. casualty_fleet has no adapter
yet. Training parity: CR-AU-01.
