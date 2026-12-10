# Changelog - builders_risk canonical schema


## 3.4.0 - 10 December 2026 (additive; cycle-3 answer keys)

The cycle-3 delivery's answer keys code coverages this line's list did not hold; the project owner confirmed the answer keys correct and decided the codes join the list (Akshay, 2026-12-10). Nothing is removed or renamed.

- **Codes listed (10):**
  - `DF_COV_A` (copied from dwelling_fire) - printed as `Coverage A - Maximum Amount of Insurance`; 5 policies.
  - `DF_COV_B` (copied from dwelling_fire) - printed as `Coverage B - Other Structures`; 5 policies.
  - `DF_COV_C` (copied from dwelling_fire) - printed as `Coverage C - Personal Property of Insured Only`; 5 policies.
  - `DF_MOLD` (copied from dwelling_fire) - printed as `Limit for Mold when it is related to an Insured Loss`; 5 policies.
  - `GL_BI_PD` (copied from gl) - printed as `EACH OCCURRENCE LIMIT`; 5 policies.
  - `GL_DAMAGE_TO_PREMISES_RENTED` (copied from gl) - printed as `FIRE LEGAL LIABILITY LIMIT`; 5 policies.
  - `GL_PERSONAL_ADVERTISING_INJURY` (copied from gl) - printed as `PERSONAL & ADVERTISING INJURY LIMIT`; 5 policies.
  - `GL_PRODUCTS_COMPLETED_OPS` (copied from gl) - printed as `PRODUCTS/COMPLETED OPERATIONS AGGREGATE LIMIT`; 5 policies.
  - `X_LOSS_OF_USE` (shared code listed) - printed as `Coverage D - Loss of Rental Income`; 5 policies.
  - `X_MED_PAY` (shared code listed) - printed as `MEDICAL EXPENSE LIMIT`; 5 policies.

## 3.3.0 - 29 November 2026 (additive; source data Final and UAT I&K Final documents)

Read: the builders risk folder (1 document, Zurich: the builders risk coverage declarations and the New York supplemental declarations, forms U-GU / HBIS). Every coverage row already codes. Nothing is removed or renamed; common model 1.5.0 unchanged (the lead re-pins it).

- **Field aliases (root `fideon:aliases`, 2 labels):** `producer.field_office_name` `Field Office Name`, `producer.field_office_code` `Field Office Code` (the common model 1.5.0 fields, printed as captions E and F of the Zurich declarations; 1 document, 1 carrier).
- **Left as overflow:** `Anticipated Project Completion Date` (a project fact, CR-BR-03), `LEED® Building Rating`, `Per Report` (reporting form rate and premium), the `One Shot` / `Reporting Form` check boxes (the value of `policy.policy_type`).

## 3.2.0 - 27 October 2026 (additive; commercial-line template audit)

- Alias `VE - BuildersRisk` (BR_BUILDING_UNDER_CONSTRUCTION; the policy type column of the Vacant Express invoice); composes common model 1.5.0.
- Derived files regenerated: prompt schema, sections, manifest, FSM hash fixture.

## 3.1.0 - 26 October 2026 (additive; US Assure / Zurich declarations)

`builders_risk.coverage_codes.yaml` and `builders_risk.json`: one new code, `BR_CONTRACT_CHANGE_ORDER` (endorsement HBIS-78 `Contract Change Order Coverage`, printed `an additional 10 % of the Limits of Insurance, not to exceed $ 70,000`; default `per_occurrence`: the request's `percentage` is not a `LimitType` value, so the 10 % row is a limit row with the printed percentage and the cap the amount). No field change; the common model (1.1.0) is untouched. Not done: `producer.field_office_name/_code` (common model field, see the report) and the one-year renewal term derivation (Python). Prompt schema, section files, hash fixture and fine-tuning parity fixtures regenerated; the fine-tuning repository must regenerate from the same canonical files.

## 3.0.0 - 14 October 2026 (SPEC_21 Phase 2; draft for the project owner's approval)

First SPEC_21 schema of the line (builders risk, L1 code and schema id `builders_risk`). It replaces the pre-SPEC_21
`builders_risk.json` (2.2.0, `_common`-shaped with a `builders_risk` block), which did not compose the common model.
A new major version because every path changes (SPEC_21 4.1).

**Built from** the documents of the source-data `bldrk` folder, read in place (5 documents, 3 carrier folders):

- US Assure (3): a builders risk RENEWAL application printed from the carrier's web portal (`BUILDERS RISK
  RENEWAL`), not declarations. One print is signed and carries the e-signature service's Document Completion
  Certificate (pages 2-3); the other two are the same unsigned one-page print (identical text). The form prints the
  policy number (with and without its prefix), the insured, the property location, the current policy dates, the
  project's expected completion date, an e-mail address and the signatures; no coverage, limit, deductible,
  premium or form schedule. These are the line's seeds.
- Vacant Express (1): a premium invoice (`Invoice for Insurance Premium`, a billing statement) on Diamond State
  Insurance Company paper, not declarations. No seed (CR-BR-04).
- Zurich (1): a builders risk policy with its New York supplemental declarations (forms U-GU / HBIS); its value
  pages are an OCR text layer over a scan. No seed; its supplemental-declarations captions gave coverage aliases
  (CR-BR-05).

Changes:

- **Composition:** `common_model.json` 1.1.0 by `$ref`: the SPEC_21 4.2.1 envelope and the `locations`,
  `buildings` and `countersignature` blocks. No LOB block: the project site is a `locations[]` element, the
  project's building facts a `buildings[]` element, and the project facts with no core home are `additional_fields`
  labels (CR-BR-03).
- **Coverage codes:** `builders_risk.coverage_codes.yaml`, 38 codes: 35 with a provisional `BR_` prefix (CR-BR-01)
  from the legacy limits, deductibles and time-element blocks (building under construction, soft costs, delay in
  completion, rental income, loan interest, temporary storage, transit, debris removal, pollutant clean-up,
  scaffolding, trees and shrubs, theft of materials, expediting expense, model home contents ...) and the Zurich
  supplemental declarations' additional coverages and endorsements (collapse, re-erection of scaffolding, fire
  department service charge, valuable papers, the three ordinance or law parts, preservation of property, rewards,
  claim preparation, contract penalties, business income, extra expense, civil authority, fences walls and signs,
  green building ...), and the common model's shared `X_ORDINANCE_LAW`, `X_WATER_BACKUP` and `X_TERRORISM`.
- **Mandatory fields:** `carrier.name`, `named_insured.primary_name`, `policy.policy_number`,
  `policy.effective_date`, `policy.expiration_date`, `coverages[].limits[].amount` (the default list).
- **Audit rules:** the common model's defaults 1-4 (the claims-made rule left out: builders risk is written on an
  occurrence basis).
- **Crosswalk:** `builders_risk.crosswalk.yaml` maps all 654 legacy leaves (283 to a SPEC_21 path, 361 to an
  `additional_fields` label, 10 dropped) plus the 4 property-location paths the registry YAML declares (658
  entries). Dropped: the e-signature certificate's Document History event log (an audit trail, not a document
  value), its participant row numbers, the application's printed certification wording, and the reference marks and
  sub-item captions the shared rules drop. `tools/registry_migrate.py --lob builders_risk --check`: 0 changes in
  both registry YAMLs.

**Registry:** `us_assure/builders_risk.yaml` rewritten to SPEC_21 paths (30 declared paths). The carrier's name is
only in the drawn logo; the entry declares it among its fingerprints, so the portal host the reader takes for the
insurer is completed to it (no OCR). All 3 US Assure prints read at L1 with 100% judged accuracy and 100%
completeness against their seed golds. `zurich/builders_risk.yaml` is unchanged; the Zurich scan and the Vacant
Express invoice escalate to L3 at the plausibility gate (no coverage limit or premium read).

**Seeds:** `seeds/builders_risk/US Assure/` (3 DRAFT golds, pending reviewer sign-off). The renewal application
prints no coverage: the varmaps waive `coverages[].limits[].amount` (`mandatory_waivers`), and the golds' carrier
name is an image value (the logo).

**Pipeline:** the prompt schema `config/canonical_schema/prompt/policy_check/builders_risk.prompt.json`, the schema
hash fixture, `common/lob_schema_map.yaml` and `common/CHANGELOG_common.md` are to be updated by the program
coordinator (CR-BR-06). The fine-tuning repository still holds the legacy file (CR-BR-07).
