# Line detection and package read: test scenarios

Written 3 December 2026 by the testing agent (T1). This is the catalogue of the black-box tests in
`tests/test_lob_scenarios.py`. The tests come from the build spec (`Documentation/LOB_DETECTION_AND_PACKAGE_READ.md`)
and the design page (`Documentation/Review Docs/ARCH_cpkge_hinted_read.html`). They were written without
reading the build code.

**What it is for.** The user's bar is "no single mistake in the extraction routine". Each scenario is one way
the routine could pick the wrong line of business, read a policy with the wrong schema, let a doubtful job
through without a person seeing it, or lose pages or data in a package.

**How it runs.** Each scenario document is a JSON file in `tests/fixtures/lob_scenarios/`. It holds the page
texts, the caller's line (or none), the mode, what a scripted model answers, and the expected outcome. A
test whose module is not built yet is skipped. When the build is merged, every test runs.

```
python -m pytest -n0 -q tests/test_lob_scenarios.py
```

## 1. Checks made in every test

| Check | Meaning |
|---|---|
| No page lost | A package map places every page from 1 to the last exactly once (`all_pages()`), and no page sits in two parts. |
| Real lines only | Every decided line is in `common.lob.adapter_lines()`. |
| Shadow holds | In mode `shadow`, a line the caller did not send always needs review. |
| Quotes are real | Every evidence quote a detector keeps is printed on the page it names. Spaces and capitals are ignored. An invented quote is never kept. |
| Packages are reviewed | Any decision or read of a package always needs review. |
| Caller wins | A caller's line is used, always (`source == "caller"`, the same line after spelling merges). |
| Fallback is visible | No line means `source "fallback"`, schema `policy` (`_fallback.json`), and review. |
| Review flags mean review | `lob:uncertain`, `lob:undetected`, `lob:detectors_disagree` and `lob:package` always come with `needs_review`. |
| Lob flags are known | Every `lob:` flag is one listed in `serving/lob_detection/types.py`. |
| Detectors are well formed | Findings are ordered strongest first, pages are read in order, pages are inside the document, and the same pages give the same answer. |

## 2. Scenario documents (74)

Columns: **id** (the fixture file name), **situation**, **expected** (line, who decided, flags, review,
schema), **why it matters**. The mode is `shadow` unless the row says otherwise. "Review" means
`needs_review`.

### 2.1 Caller sent a line

| id | Situation | Expected | Why it matters |
|---|---|---|---|
| C01_caller_gl_correct | Caller sends `gl` on a plain GL policy. | gl, caller, no `lob:` flag, schema `policy:gl`, model not called. | The caller path must not change. |
| C02_caller_wrong_wc_on_gl | Caller sends `wc`. The document is plainly GL and prints nothing of WC. | wc (never overridden), `lob:caller_disagrees`, schema `policy:wc`. | A wrong caller line must be visible to a person. |
| C03_caller_CGL_spelling | Caller sends `CGL`. | gl, no caller flag, `policy:gl`. | CGL is gl. A naive string compare would raise a false alarm. |
| C04_caller_workers_comp_spelling | Caller sends `workers_comp`. | wc, no caller flag, `policy:wc`. | A schema alias must not look like a disagreement. |
| C05_caller_Mobile_Home_spelling | Caller sends `Mobile_Home`. | mobile_homeowners, no caller flag, schema `policy`, line_named hint. | Mixed case and other spellings must reach the right no-schema line and its hint. |
| C06_caller_cpl_mixed_case | Caller sends `comprehensive_personal_Liability`. | comprehensive_personal_liability, schema `policy`, line_named hint. | Case differences must not create a line, a refusal or a flag. |
| C07_caller_homeowners_on_dwelling_fire | Caller sends `homeowners` on a DP-3 tenant-occupied dwelling fire policy. | homeowners, `lob:caller_disagrees`. | A confusable pair. See gap G9: the spec rule may miss this case. |
| C08_caller_gl_on_package | Caller sends `gl` on a package that has a GL part. | gl kept, no caller flag, `lob:package`, review. | The caller's line is one part of a package: kept, but a person sees it (R1 M3). |
| C09_caller_classic_auto | Caller sends `classic_auto` on a personal auto policy. | personal_auto, `policy:personal_auto`. | Classic auto is personal auto everywhere. |
| C10_caller_watercraft | Caller sends `watercraft` on a boatowners policy. | ocean_marine, `policy:ocean_marine`. | The L1 boat code is read as ocean_marine. |

### 2.2 No caller line: clear titles and form prefixes

Every row expects the same outcome: the line decided by the text detector (`lob:detected_text`), the model
agrees, held for review in shadow, never `lob:package`, `lob:detectors_disagree` or `lob:undetected`, and the
schema shown. The text detector must not score the confusable lines in the last column above the right line.

| id | Situation | Line, schema | Must not be |
|---|---|---|---|
| D01_gl | CG DS 01 declarations, CG 00 01 form, class schedule. | gl, `policy:gl` | - |
| D02_wc | WC information page, Item 3.A, class codes, WC 00 00 00 C. | wc, `policy:wc` | - |
| D03_auto_business | Corporation insured, CA DS 03, CA 00 01, auto symbols. | auto, `policy:auto` | personal_auto |
| D04_personal_auto | Two individuals insured, PP 00 01, drivers with dates of birth. | personal_auto, `policy:personal_auto` | auto |
| D05_homeowners | HO 00 03, coverages A-F, owner occupied. | homeowners, `policy:homeowners` | dwelling_fire, mobile_homeowners |
| D06_dwelling_fire | DP 00 03, tenant occupied, fair rental value. | dwelling_fire, `policy:dwelling_fire` | homeowners |
| D07_mobile_homeowners | Manufactured home declarations, serial number, MH form. | mobile_homeowners, `policy` + line_named hint | homeowners |
| D08_motorcycle | Harley-Davidson, cc, custom parts. | motorcycle, `policy:motorcycle` | personal_auto, recreational_vehicle |
| D09_recreational_vehicle | Class C motorhome and travel trailer. | recreational_vehicle, `policy:recreational_vehicle` | personal_auto, motorcycle |
| D10_umbrella | CU forms, retention, underlying GL/auto/EL schedule. | umbrella, `policy:umbrella` | personal_umbrella |
| D11_personal_umbrella | DL 98 01 over homeowners and personal auto. | personal_umbrella, `policy:personal_umbrella` | umbrella |
| D12_pl_medical | Physicians professional liability, claims made. | pl, `policy:pl` | professional_eo, directors_officers, cyber |
| D13_professional_eo | Insurance agents E&O. | professional_eo, `policy:professional_eo` | pl, directors_officers, cyber |
| D14_directors_officers | D&O, Side A/B/C, pending or prior litigation date. | directors_officers, `policy:directors_officers` | pl, professional_eo, cyber |
| D15_cyber | Network security and privacy, breach response, extortion. | cyber, `policy:cyber` | pl, professional_eo, directors_officers |
| D16_flood | NFIP standard flood policy, zone AE. | flood, `policy:flood` | homeowners, dwelling_fire |
| D17_builders_risk | Project under construction, completed value, CP 00 20. | builders_risk, `policy:builders_risk` | property |
| D18_inland_marine | Contractors equipment schedule, CM forms. | inland_marine, `policy:inland_marine` | ocean_marine |
| D19_ocean_marine_boat | Boatowners: hull ID, outboard motors, P&I. | ocean_marine, `policy:ocean_marine` | inland_marine |
| D20_health | Group medical schedule of benefits. | health, `policy:health` | - |
| D21_life | Term life data page, beneficiary. | life, `policy` + line_named hint | - |
| D22_cpl | Comprehensive personal liability only (Coverage L and M). | comprehensive_personal_liability, `policy` + line_named hint | homeowners, personal_umbrella |
| D23_property | Monoline commercial property, CP 00 10, building schedule. | property, `policy:property` | boppr, builders_risk |

### 2.3 The line is named late

| id | Situation | Expected | Why it matters |
|---|---|---|---|
| L01_line_on_page_12_of_30 | 30 pages. Pages 1-11 are notices and a signature page. The GL declarations are on page 12. Pages 13-30 name no line. | gl from the text detector, which reads page 12. The model detector is called 3 times (groups of 4 pages) and stops at page 12. | No page limit by default (D5). Neither detector may give up early. |

### 2.4 Indirect evidence only

Every row expects the line shown, decided by the text or the model detector, held for review, never a
package, never undetected.

| id | Situation | Expected | Why it matters |
|---|---|---|---|
| I01_wc_payroll_only | Class codes with payroll and an experience modification. "Workers compensation" is never printed. | wc, `policy:wc` | Payroll by class code points to wc. |
| I02_auto_vin_business | VINs, garaging, a corporation as insured. No title. | auto, `policy:auto` | A business insured makes it auto, not personal_auto. |
| I03_personal_auto_drivers | VIN, commute use, a married couple as drivers; the model quotes 'Spouse'. | none sure: `lob:undetected`, `lob:model_quote_not_line_evidence`, review (read against _fallback.json) | Round 3: a model quote counts only when the text detector credits it to the line; VIN ties the auto lines. |
| I04_property_construction | Construction, protection class, building values, retail store. | property | Construction and protection class point to property. |
| I05_gl_occurrence_aggregate | Occurrence, aggregate and products-completed limits. No title. | gl (not bopgl) | Occurrence and aggregate wording points to gl. |
| I06_life_face_amount | Face amount, beneficiary, death benefit. "Life" is never printed. | life, `policy` + line_named hint | Death benefit points to life. |
| I07_pl_or_eo_claims_made | Claims made, retroactive date, architect's professional services. | pl or professional_eo, review | An ambiguous pair: either is accepted, never gl. |
| I08_mobile_home_manufactured | A "manufactured home" with serial number and tie-downs. No title. | mobile_homeowners, line_named hint | Not homeowners. |

### 2.5 Weak, ambiguous or no evidence

| id | Situation | Expected | Why it matters |
|---|---|---|---|
| U01_weak_change_endorsement | Mode **on**. A one-page change endorsement: only "Each Occurrence limit increased". The model leans gl at 0.55. | gl, `lob:uncertain`, review even in mode on. | Weak evidence never goes straight through. |
| U02_nothing_found | Mode **on**. A notice and a billing schedule. No line anywhere. | None, source fallback, `lob:undetected`, schema `policy`, review. | Nothing found must be visible, never a guess. |
| U03_homeowners_or_dwelling_weak | Mode **on**. Coverage A/B/C limits only, no form, no occupancy. The model leans homeowners at 0.6. | none sure: `lob:undetected`, `lob:model_quote_not_line_evidence`, review. | A confusable pair without deciding evidence is not sure; the model's quote is no line's evidence (round 3). |

### 2.6 Contradictory evidence

| id | Situation | Expected | Why it matters |
|---|---|---|---|
| X01_gl_with_auto_mentions | A GL policy that excludes "Aircraft, Auto Or Watercraft" and has a hired and non-owned auto endorsement. | gl, not a package. auto and ocean_marine are not the top finding. | Words for other lines inside a GL policy are not parts. |
| X02_fax_cover_and_broker_letter | Page 1 a fax cover. Page 2 a broker letter mentioning "business auto and umbrella needs". Pages 3-5 WC. | wc, not a package. | Covers and letters are not the policy. |
| X03_homeowners_with_watercraft_endt | HO-3 with a watercraft endorsement (HO 24 75) and scheduled property. | homeowners, not a package. | An endorsement for a boat is not an ocean_marine part. |
| X04_personal_auto_with_motorcycle_endt | Personal auto with a miscellaneous type vehicle endorsement for a motorcycle. | personal_auto, not a package. | One endorsement does not change the line. |
| X05_umbrella_underlying_schedule | A commercial umbrella whose underlying schedule lists GL, business auto and employers liability. | umbrella, not a package. | Underlying policies are not parts of this policy. |
| X06_gl_with_professional_exclusion_model_says_pl | Mode **on**. A GL policy with a professional liability exclusion (CG 22 43). The model, misled, says pl at 0.93. | gl (the literal evidence), source text, `lob:model_quote_not_line_evidence`, review. | The model's pl quote is not pl's own evidence (round 3): capped, flagged, held. |

### 2.7 Model detector problems

| id | Situation | Expected | Why it matters |
|---|---|---|---|
| M01_model_invents_quote | The model says cyber at 0.97 and quotes a sentence the page does not print. | The quote is dropped, `lob:model_quote_not_found`, review. Never cyber decided by the model as sure. | An invented quote must never decide a line. |
| M02_model_quote_wrong_page | The model quotes the WC title on page 1. It is printed on page 3. | wc, `lob:model_quote_not_found`. The page-1 quote is dropped and the page-3 quote is kept. | A quote is checked against the page it names. |
| M03_model_fails | Clear GL. The model call raises. | gl from the text, `lob:detected_text`, review in shadow. No crash. | A pod failure must not stop the routine or hide the decision. |
| M04_image_only_scan | Mode **on**. A scanned homeowners policy with no OCR text. The model says homeowners at 0.99. | homeowners, review, not `lob:detected_text`. The model's confidence is capped below sure. | Without text, quotes cannot be checked. |
| M05_scan_empty_ocr_strings | Mode **on**. OCR returned an empty string for every page. The model says gl at 0.99. | Review. | Empty text is no text. |
| M06_text_unsure_model_sure | Only payroll and class codes. The model is sure of wc with a real quote. | wc, review in shadow. | The model decides when the text detector cannot. |

### 2.8 Modes

| id | Situation | Expected | Why it matters |
|---|---|---|---|
| O01_mode_on_agree_straight_through | Mode **on**. Clear GL. Both detectors agree. | gl, `lob:detected_text`, **no review**. | The only straight-through case. |
| O02_mode_shadow_agree_held | The same document in mode shadow. | gl, review. | Shadow detects and uses the line, but holds the job. |
| O03_mode_off_no_caller | Mode **off**. No caller line. | Refused, or no line. The model is never called. | Off is today's behaviour: nothing is spent and nothing is invented. |
| O04_mode_off_caller | Mode **off**. Caller sends `wc`. | wc, caller, no detection flags, model not called. | The caller path is the same in every mode. |

### 2.9 Packages: detection and the package map

| id | Situation | Expected | Why it matters |
|---|---|---|---|
| P01_commercial_package_gl_property_auto | Mode **on**. 10 pages. Page 1: common declarations (IL DS 00) listing property, GL and auto. Page 2: common conditions. Page 3: a forms schedule naming every part's forms. Property on pages 4-6, GL on 7-8, auto on 9-10. Continuation pages have no banner. | Text detector: a package of auto, gl and property, reading every page. Decision: lob = those 3 lines, `lob:package`, review even in mode on, schema `policy`. Map (exact): property 4-6, gl 7-8, auto 9-10, common 1-3, declarations page 1, lines in document order. | Exact page ranges. A page listing every line's forms is common (gap G16). |
| P02_bop_property_and_liability | A businessowners policy: declarations with Section I and Section II, property on pages 2-3, liability on 4-5. | A package of boppr and bopgl, `lob:package`, review. Map (exact): boppr 2-3, bopgl 4-5, common 1, declarations page 1. | The spec says a BOP that prints both parts is boppr + bopgl. |
| P03_text_layer_backup | P01 with empty markdown on page 5 and page 8. The PDF text layer has page 5 only. | Page 5 is property (source `text_layer`). Page 8 is still placed. No page lost. | The backups work: text layer, then line hint or continuation. |
| P04_line_on_no_page | A GL and property package. The line hint also names auto, but no page prints an auto part. | auto is not listed, or it is listed with no pages and a note or flag says so. | A part read over the declarations page alone would be silent garbage (gap G15). |
| P05_commercial_package_caller | Caller sends `commercial_package` on the P01 document. | A package of property, gl and auto, `lob:package`, review. The source may be the detector that found the parts. The map finds property, gl and auto. | Spec section 2: package detection finds the parts. |

## 3. Scenarios written in the test code

### 3.1 The decision table, with fake detectors (`test_decision_table`, 34 rows)

The settings are fixed: text_sure 0.9, model_sure 0.9 (text_sure_alone removed with G5), model_uncertain 0.6. Each row
gives the text and model results and checks the decision. The rows follow the spec table as settled in
its section 7.

| Row | Text | Model | Mode | Expected |
|---|---|---|---|---|
| agree_on | sure gl 0.99 | sure gl | on | gl, text, detected_text, no review |
| agree_on_text_below_alone | sure gl 0.92 | sure gl | on | gl, no review (row 1: agreeing is enough) |
| agree_shadow | sure gl | sure gl | shadow | review |
| disagree_on | sure gl | sure auto | on | gl, detectors_disagree, review |
| text_alone_on_high | sure gl 0.99 | not sure | on | gl, **review** (section 7, G5: only agreement goes straight through) |
| text_alone_on_low | sure gl 0.92 | not sure | on | review |
| text_alone_model_nothing_on_low | sure gl 0.92 | nothing | on | review |
| text_alone_shadow | sure gl 0.99 | not sure | shadow | review |
| model_failed_on_high | sure gl 0.99 | raises | on | gl, detected_text, **review** (G5) |
| text_unsure_model_failed_on | weak gl 0.5 | raises | on | gl, uncertain, review (G5) |
| text_nothing_model_unsure_on | nothing | gl 0.6 | on | gl, uncertain, review (G5) |
| model_alone_sure_on | weak gl 0.5 | sure wc | on | wc, model, review (G5) |
| model_failed_on_low | sure gl 0.92 | raises | on | review |
| model_decides_shadow | weak gl 0.5 | sure wc | shadow | wc, model, detected_model, review |
| model_decides_text_nothing | nothing | sure wc | shadow | wc, model, detected_model |
| model_sure_without_quotes_on | weak gl | wc 0.95 with **no** evidence | on | review (gap G8) |
| both_unsure_on | weak gl 0.5 | gl 0.6 | on | gl, uncertain, review |
| both_unsure_best_of_either_on | weak homeowners 0.5 | dwelling_fire 0.75 | on | dwelling_fire (the stronger), uncertain |
| nothing_on | nothing | nothing | on | None, fallback, undetected, review |
| nothing_model_failed_on | nothing | raises | on | None, fallback, undetected, review |
| package_from_text_on | package property+gl | sure gl | on | package, lob includes gl and property, review |
| package_from_model_on | sure gl | package gl+auto | on | package, lob includes gl and auto, review |
| package_both_on | package of 3 | package of 3 | on | lob = the 3 lines, review |
| caller_agrees_shadow | sure gl | - | shadow | gl, caller, **no review** (shadow must not hold caller jobs) |
| caller_agrees_on | sure gl | - | on | no review |
| caller_disagrees | sure gl | - | shadow | wc kept, caller_disagrees |
| caller_found_weakly_still_flagged | sure gl, weak wc 0.3 | - | shadow | caller_disagrees (G9: gl leads wc by the margin) |
| caller_text_unsure_no_flag | weak gl | - | shadow | no caller flag (the text is not sure of another line) |
| caller_check_off | sure gl | - | shadow, caller_check off | no cross-check, text detector not called |
| caller_CGL_is_gl | sure gl | - | shadow | gl, no caller flag |
| caller_workers_comp_is_wc | weak wc | - | shadow | wc, no caller flag |
| caller_in_package_no_flag | package property+gl | - | shadow | gl, no caller flag |
| caller_mode_off | sure gl | - | off | wc, caller |
| caller_list_package | package | - | shadow | lob = gl and property, caller |

In every caller row the model detector is never called. In every row without a caller line, it always is.

### 3.2 Text detector (A1)

- Every scenario: the invariants, the same answer twice, and with `stop_when_sure=False` every page is read.
- Stops early when sure on page 1 with no package signal (30 pages, fewer than 30 read).
- `max_pages=5` on L01: no line (the title is on page 12). With no limit, it finds gl.
- `page_evidence`: carries the document's own page number, quotes printed text, and gives nothing for an empty page.
- `load_signals()` loads a non-empty rules file and refuses a missing one.

### 3.3 Model detector (A2)

- Every scenario: only printed quotes are kept, invented quotes never are, adapter None reads with the base, and image only is capped below sure.
- L01: 3 calls of 4 pages, stops at page 12. `max_pages=4`: 1 call and no line. `adapter=` is passed to every call.
- `verify_quotes`: drops an invented quote and a real quote on the wrong page, and keeps every real quote.
- `detection_schema` refuses a line outside the list. `detection_answer` produces a target that passes the schema.
- `detection_messages` shows every page image and its text, and no OCR text when image only.

### 3.4 Package map (A4)

- Every scenario document, package or not: no page lost, no page in two places, the declarations page is common, and lines are in document order.
- No markdown at all, line hint gl and property: every page placed, lines = the hint.
- The markdown is missing pages 9-12 (page_count 12): every page is placed.
- Injected evidence function (independent of A1): a page without a banner continues the part before it, and the page before any part is common.
- `confirm_lines`, one model call each, answer `{"lines": [...], "notes": str}`: **drop** auto (`package:line_dropped_by_model`, its pages kept; A4 keeps the line listed and read); **no change** (no flags, same pages); **add** auto when the map missed it (`package:line_added_by_model`).

### 3.5 Package reads and merge (A5)

The fake `extract` answers each read with a realistic part. Each fake answer passes its own line's schema;
that is checked today. Each part read numbers its ids from 1 (`loc_1`, `cov_1`), as real reads do.

| Test | Expected |
|---|---|
| hinted, part model base | 4 reads: 1 common + 1 per line. The common read is against `_fallback` with the `package_common` hint over the common pages, base model (design step 3). Each part read uses its own schema, the `package_part` hint naming the declarations page, `read_pages = part_pages(line)` and the base model. Every read gets all the images and page texts (page numbers stay the document's own). |
| part model both | Each part is read twice (base and the release adapter). The base answer is the output. The adapter answer is in `PartResult.compare` and never in the merged JSON. |
| part model adapter | Part reads use the release adapter. The common read stays on the base. |
| both, with no release adapter | One base read per part. |
| one part read fails | `package:part_failed`. The failed part has `extraction None` and an error. The other parts are kept. |
| one part answer is invalid | `package:part_invalid`. The other parts are kept. |
| no-schema part (mobile home) | Its read is against `_fallback` (schema `policy`) with the `package_part` hint. The property part stays on `policy:property`. |
| read mode `parts` | No common read, no hints, one read per line. |
| read mode `fallback` | One read of the whole document against `_fallback`. |
| `package_settings` | Defaults are `hinted` and `both` (D2). The environment is followed. An unknown mode is refused. |
| `line_named_hint` | Every no-schema line and its other spellings (`Mobile_Home`, `cpl`, `LIFE`) get the hint. `gl`, `CGL`, `None`, a list and `commercial_package` get none. |
| Merge checks (every read and merge test) | Common fields come from the common read. `lob_parts` has one entry per line, with unique `part_N` ids. Every coverage, location, building and vehicle is tagged with its own part. No item is lost or doubled. Coverage and unit ids are unique in the document. `applies_to` and `location_ref` still point to the same part's units after any renumbering. Always `needs_review` and `route:package_fallback`. The same reads always merge the same way. |
| Merge validation | Each part is held to its own schema, not to `_fallback` (a GL part's locations are not invalid). A part that breaks its own schema is flagged. |

### 3.6 Phase-1 plumbing (runs today)

- The flag names match the spec.
- `PackageMap.part_pages` adds the declarations page.
- `ExtractionRequest` has `hint`, `read_pages` and `adapter_override`, all None by default.
- `render_hint` for every adapter line (`package_part`), every no-schema line (`line_named`) and the package lines with page ranges (`package_common`).
- `build_messages(..., hint=)` sends the hint after the last page.
- Fixture checks: every expected line is a real canonical adapter line, the expected schema key matches `common.schemas.schema_key`, scripted quotes are filed correctly (real or invented), expected package pages cover the document once, every required line has a scenario, and this document names every fixture.

## 4. Spec gaps and ambiguities found

Each item is something the spec does not settle, where two builders could do different things and both
claim to follow it. **Tested as** says what the tests assume. Items marked **(risk)** could let a wrong line
or lost data through without a flag.

| # | Gap | Tested as |
|---|---|---|
| G1 | Shadow mode. The spec says shadow "detects and uses, every detected job needs review". But `LobDecision.shadow` says "detection ran but did not choose (mode shadow)". These conflict. | The detected line is used and needs review. The value of the `shadow` field is not checked. |
| G2 | Part model default. Spec D2 says `both`. The design page says "base (default)". | `both`. |
| G3 | Audit flag name. The design page says "lob_fallback_used, reason package_fallback". The spec and types say `route:package_fallback`. | `PT.FLAG_PACKAGE_FALLBACK`. |
| G4 | Model confidence. The spec does not say whether `confidence` is the number the model writes in its answer or a value measured from logprobs. The repo's classifier rule (review P8) is "never the number the model wrote". | The fake model returns no logprobs, so the tests use the written confidence. If A2 measures logprobs, the fake and the spec must both say so. |
| G5 | **(risk)** Missing table rows: (a) text found nothing and the model is not sure (U01 can land here); (b) text not sure and the model failed; (c) mode on, the model alone sure: straight through or held? The spec says "on (agreeing, sure detections go straight through)", which suggests held. | (a) and (b): best line, `lob:uncertain`, review. (c) is not asserted. Recommendation: held. |
| G6 | How `lob:model_quote_not_found` travels. The model detector can only record a rejected quote in `DetectorResult.notes`, which is free text. Nothing says how `decide` turns that into the flag. | Checked end to end only (real model detector and `decide`). Recommendation: a structured field, or notes that start with the flag name. |
| G7 | **(risk)** Quote matching rule: exact substring, or ignoring spaces and capitals? OCR breaks lines anywhere. Exact matching would drop real quotes. Matching that is too loose could accept invented ones. | Spaces and capitals are ignored. |
| G8 | **(risk)** A model that is "sure" with no verified quote. The table says "sure of M (verified quotes)", but does not say whether A2 caps the confidence or A3 checks. | Must need review, even in mode on. |
| G9 | **(risk)** `lob:caller_disagrees` fires only when the text "finds nothing for the caller's line". For confusable pairs, shared wording (Coverage A Dwelling, B Other Structures) gives the caller's line a weak score. So a DP policy sent as homeowners raises no flag and is read with the HO schema. | C07 expects the flag. Recommendation: flag when the text is sure of another line and the caller's line scores below `uncertain`. |
| G10 | Does `lob:caller_disagrees` need review? Not said. | Not asserted. Asserted instead: a caller line that agrees is never held, even in shadow. |
| G11 | A caller who sends a list (`gl,property`). Is it a package needing review? | Any decision with more than one line needs review. |
| G12 | `commercial_package` from a caller. Does `decide_lob` replace it with the parts, or does the package read find them? | Either is accepted. |
| G13 | Mode off with no caller line. Should `decide_lob` raise or return None? | Either is accepted. The model must not be called and no line invented. |
| G14 | The `confirm_lines` answer format is not specified. Can the model add a line without a verified quote? Where do a dropped line's pages go? | The fake uses A2's detection answer format. Every page must be kept and the flags set. |
| G15 | **(risk)** A line on no page (from the line hint, or added by the confirm call). There is no flag for it, and `part_pages` is then the declarations page alone: a silent one-page part read. | If such a line is listed, the map must carry a note or flag. Recommendation: a flag such as `package:line_no_pages`, and that part held. |
| G16 | A page claimed by several lines (a forms schedule listing CG, CP and CA forms). Not specified. | It is common (P01 page 3). |
| G17 | **(risk)** The merged package JSON. Which schema does it pass? `_fallback.json` forbids locations, buildings and vehicles, so a merged package always fails `_fallback`. Ids: each part numbers its own (`loc_1`, `cov_1`), the common model says ids are unique in the document, and `applies_to` and `location_ref` must be re-pointed after renumbering. None of this is in the spec. | Ids unique, references resolved inside the same part, every item tagged. Whole-document validity is not asserted. |
| G18 | A failed part: is it still listed in `lob_parts`? | Not asserted. |
| G19 | **(risk)** The common read fails. No flag is defined (`package:part_failed` is for a line part), and the merged JSON would have no carrier, insured or policy. | Not tested, because the expected outcome is undefined. Recommendation: a flag, and the job held. |
| G20 | The common read's model. The design page says the base model. The spec is silent. | The common read uses `NO_ADAPTER`. |
| G21 | `read_package` `extract_fn`: its call signature and return value are not specified. | The `ExtractionRequest` is accepted anywhere in the call, and an `ExtractionResult` is returned. Every read must get all images and page texts, because `read_pages` keeps the document's page numbers. |
| G22 | Wording: `render_hint("line_named", line="other")` read "This document is **a other** policy". The hint is in the prompt hash. | Fixed in the merge; now a plain test. |
| G23 | Two "sure" thresholds: the rules file's `sure` (A1) and `DetectionSettings.text_sure` (A3). Which one decides "text sure"? | Scenario tests trust `DetectorResult.line` (set only when sure). The table tests use the settings. |
| G24 | `adapter_lines()` contains `statutory_disability`, which is an alias of health (`schema_key` gives `policy:health`). With `lines=None`, the model detector would offer two names for one schema. | Not asserted. Recommendation: the detector offers canonical lines only. |
| G25 | Image only and "best of either". When the model's line is capped, `DetectorResult.line` is None (not sure), so `decide` must take the line from the findings. Not spelled out. | M04 expects homeowners and review. |
| G26 | The text detector's "package signal" is not defined: how much evidence for a second line makes a package? The X scenarios (auto exclusion, underlying schedule, watercraft endorsement, broker letter) are the traps. | X01-X05: never a package. |
| G27 | `business_owners` is an adapter line, but the spec makes a BOP that prints both parts a package of boppr + bopgl. When `business_owners` is ever decided is not said. | P02 expects boppr + bopgl. |

## 5. After the merge (3 December 2026)

The spec's section 7 settled G1, G3, G5, G6, G8, G9, G15, G19, G20, G22 and G23, and the tests now follow
it. These tests were added:
- G15: a line on no page is flagged `package:line_without_pages`.
- G19: a failed common read is flagged `package:common_failed`, and the parts are kept.
- A package map with no lines (an image-only scan) must not crash the read.
- `test_extraction_request_uses_the_decided_schema_and_hint`: the request the extraction gets carries
  exactly the decided schema and the `line_named` hint, whether the caller sent the line or detection
  found it.

The failures still open are code findings. They are listed in the testing agent's report to the
integrator.

## 6. Scenarios added after reviews R1 and R2 (spec section 9)

### 6.1 Scenario documents

| id | Situation | Expected | Why it matters |
|---|---|---|---|
| H1_mode_on_gl_then_property_no_master | Mode **on**. GL declarations on page 1, GL forms on pages 2-4, Commercial Property declarations on page 5, property on pages 6-7. No common declarations page. Both detectors are sure of gl early and stop. | Held, with `lob:full_read_differs` and/or `lob:package`. `recheck_on_full_text("gl", ...)` gives `lob:full_read_differs`. | Without a full read, the property part would go straight through as gl and be lost (R1 H1). |
| H1b_mode_on_long_gl_straight_through | Mode **on**. An 8-page true GL policy (declarations, classes, form, auto exclusion, hired auto endorsement, notices). The detectors agree. | gl, `lob:detected_text` only, **no review**. The full re-read agrees. | The full read must not hold a true single line. |
| M07_model_sure_on_one_word_quote | Mode **on**. The model says cyber at 0.97. Its only quote is "policy". | Never cyber as a sure model decision. Review. The model detector is not sure of cyber. | A one-word quote is printed nearly everywhere (R1 M1). |
| M08_model_sure_on_digits_quote | The same, quoting "1,000,000". | The same as M07. | A digits-only quote is no evidence (R1 M1). |
| M09_model_sure_on_boilerplate_quote | The same, quoting "Policy Number": two words, printed, credited to no line. | The same as M07. | Boilerplate on every policy is no evidence of a line. That is R1 M1's intent, though its rule ("two words or more") lets this through. |
| C11_caller_gl_on_gl_property_package | Caller sends `gl` on a GL + property package. | gl kept, `lob:package`, no caller flag, review, `policy:gl`, model not called. | R1 M3. |
| C12_caller_commercial_package_on_wc | Caller sends `commercial_package` on a plain WC policy. | `commercial_package` kept, `lob:caller_disagrees`, not `lob:package`, review. | R1 M4a: the caller is doubted, never overridden. |
| P06_shared_schedule_page | A GL + property package. A second premises schedule (page 5, no banner) follows the common IL 00 21 page. | Page 5 is common and shared with property (`shared_pages`, `package:page_shared`) and in the property read's pages. Declarations page 1 is common. | R2 M6 and M7: a schedule page left common is still read with its part. No page goes unread. |

### 6.2 Tests in the code

| Test | Expected |
|---|---|
| Decision table: agreeing detectors in mode on, plus a model note `lob:model_quote_not_found`, `lob:model_package_unsupported` or `lob:model_group_failed` | Held, and the note's flag is on the decision (R1 H2). |
| Decision table: the same with only `lob:model_quote_neighbour_page` | Straight through. That flag is information, not doubt. |
| Every decision (invariant) | Any flag other than `lob:detected_text`, `lob:detected_model` or `lob:model_quote_neighbour_page` holds the job (R1 H2). |
| Every package map (invariant) | The declarations page is a common page or None. Shared pages are common pages of a listed line (R2 M6 and M7). |
| `unavailable_package` | A detected package is read once against `_fallback`, with `lob:package_read_unavailable`, held. A caller's `commercial_package` or list of lines is kept (R1 M4b). |
| `package_output` with a gl + crime_fidelity package | The crime answer is delivered whole in `package.unmerged_parts`, never in the merged JSON, with `package:part_not_merged`. The gl part is merged (R2 H2). |
| `package_output` under part model both | `package.comparison` holds one adapter answer per part. The served JSON is the base model's (R2 H1). |
| Hinted base read and P06 | The pages of all reads together cover every page. |
| Import (`read_prepared` + `import_document`) | An agreeing package reaches storage. Refused: common `lob_parts` that disagree with `parts.json`; a part gold naming another line; a part gold citing a page outside its part (R2 M8). |
