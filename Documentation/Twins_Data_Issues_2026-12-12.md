# Cycle 3 twins: problems found in the delivery

Delivery checked: `E:\@SLM-team data\Twins` (PDF / GOLD_JSON / OCR), 3,556 twins, checked 11-12 Dec 2026.
Full list, one row per twin and problem: `Twins_Data_Issues_2026-12-12.csv` (next to this file; 288 twins).
Result: **3,511 of 3,556 twins used for training; 45 left out** (problems 1, 2, 3, and 17 of problem 6).

## Why this matters

For every training document the model gets three things: the **page image**, the **page text** (MD) and the
**answer key** (gold JSON). It learns to read the page and write the answer key. All three must say the same thing.
When the answer key says a value the page does not show, the model is taught to write values that are not on the
page - the exact error we are trying to remove.

## Summary

| # | Problem | Where it goes wrong | Twins | Status on our side |
|---|---|---|---|---|
| 1 | New value written to gold + MD but **not painted on the page** | PDF image | 3 | Left out - please regenerate |
| 2 | **Made-up names written into printed wording** | PDF, MD and gold | 5 | Left out - please regenerate |
| 3 | Twins delivered **without their original** | delivery | 20 | Left out - please send originals + reviews |
| 4 | Same twin delivered **twice with different PDFs** | PDF folders | 20 | 17 fixed by us and added (BOP Liability copy); 3 are #1 |
| 5 | **Per-twin MD does not match the page** (second OCR copy) | OCR per-twin folder | 21 | Fixed by us (used the carrier-level copy) |
| 6 | Page text **withheld** by the rebuild, older text used | OCR | 155 | 17 left out (text carries the original's values); 138 checked and included |
| 7 | Vehicle year written as text | gold | 80 | Fixed by us |
| 8 | Carrier missing from gold | gold | 4 | Fixed by us |
| 9 | `scan_twin` output: file name + extra fields | gold | 3 | Fixed by us |
| 10 | Empty block in gold | gold | 1 | Fixed by us |

Problems 1, 2 and the 17 of problem 6 cannot be fixed on our side: the files themselves disagree. Problems 4, 5 and 7-10 we fixed,
but they should be fixed in the generator so the next delivery does not have them.

## Root cause we observed

`pair.json` says how each twin's page text was made: `md_source` is mostly `seed_edited` (the original's MinerU text
with the new values swapped in), some pages `twin_text`, `made_by: "twin_sets_4files rebuild (edits recovered by
comparing original and twin)"`. So **the page text is not a reading of the twin's page**. Wherever the page image
was not updated (problem 1), the text and gold still carry the new value and nothing catches it. We have not yet
measured how often this happens across all twins (see "What we need", point 4).

---

## 1. New value not painted on the page image - 3 twins

- **Twins:** `bopgl__hartford_bopgl_endo_1__twin_001`, `_002`, `_003`
- **Where:** PDF page 1, the line "Policy Change Effective Date:" (the PDF is a scan, no text layer).
- **What is wrong:** the page still prints the **original's** date; gold and MD have the new one.

| Twin | Page 1 prints | Gold `document.transaction_effective_date` | MD page_001 |
|---|---|---|---|
| twin_001 | 07/10/2025 | 10/21/2025 | 10/21/2025 |
| twin_002 | 07/10/2025 | 12/24/2023 | (same as gold) |
| twin_003 | 07/10/2025 | 03/09/2025 | (same as gold) |
| twin_004 | 05/23/2025 | 05/23/2025 | correct - no problem |

07/10/2025 is the original policy's value (original's gold `transaction_effective_date` = 07/10/2025). Other
values on the same page (change number, countersign date, process date) were repainted correctly.
- **Please:** fix the repaint step so every changed value is painted, and regenerate these 3.

## 2. Made-up names inside printed wording - 5 twins

- **Twins:** `umbrella__sutton_national_cumbr_policy_1__twin_001` to `_005`
- **Where:** in the PDF itself (printed), the MD and the gold. The name-replacement treated insurance wording as
  person/place names.
- **Examples:**
  - Limit label "Products-Completed Ops Agg" (original) is printed as "Union Ott Lau" (twin_001), "Eastfield Ivy Oh"
    (002), "Forest Ivy Lu" (003), "Beacon Oh Lau" (004), "Lantern Oh Ng" (005). "Products-Completed" no longer
    appears anywhere in these PDFs.
  - The gold enum `underlying_insurance[0..1].limits[2].limit_type` became "unionottlauregate", "forestivyluregate"
    etc. (should be `products_completed_ops_aggregate`).
  - Form titles: "EXCLUSION - FORGE LANTERN AND POINT IVY", "EXCLUSION - KILN DUNE", "EXCLUSION - MAK OR FALCON".
  - Form of business: "Limited Field Corporation", "Limited Bison Corporation".
- **Please:** limit name replacement to the insured/people/address fields; never inside coverage labels, form
  titles, enum values or form-of-business; regenerate these 5.

## 3. Twins whose original was not delivered - 20 twins

- **Twins (5 each):** `personal_umbrella__nycm_insurance_pumbr_endo__twin_*`,
  `personal_umbrella__nycm_insurance_pumbr_renewal__twin_*`, `personal_umbrella__plymouth_pumbr_renewal_2__twin_*`,
  `personal_umbrella__plymouth_rock_pumber__twin_*`
- **What is wrong:** their originals are not among the 629 delivered originals (`PDFs/Personal Lines/PUMBR` has 7:
  chubb_pumbr_policy_1, nycm_insurance_pumbr_dec_1 / endo_1 / renewal_1 / renewal_3, plymouth_pumbr_endo_1 /
  renewal_1 - each already has its 5 twins). These twins have no provenance file either. Without the original we
  cannot give them a split or a review record.
- **Please:** send the 4 originals (PDF + gold + OCR + signed review), or confirm these twins should be dropped.

## 4. Same twin delivered twice with different PDFs - 20 twins

- **Twins (4 each):** `bopgl__hartford_bopgl_endo_1`, `bopgl__hartford_bopgl_policy_9`, `bopgl__nycm_insurance_bop`,
  `bopgl__travelers_bopgl_endo_1`, `bopgl__usli_bop_quote`
- **Where:** `PDF/BOP Liability/<carrier>/` and `PDF/BOPGL/pdfs/<carrier>/` hold different PDFs with the same name;
  there is one gold (`GOLD_JSON/BOPGL/<carrier>/`).
- **Which is right:** the **`BOP Liability`** copy matches the gold. The `BOPGL/pdfs` copy prints other values:

| Family (twin_001) | `BOP Liability` copy (= gold) | `BOPGL/pdfs` copy |
|---|---|---|
| hartford_bopgl_endo_1 | Change Number 006, dates 10/21/25 | Change Number 003, dates 08/09/26 |
| hartford_bopgl_policy_9 | 06/05/2024, Change Number 014 | 04/27/2025, Change Number 001 |
| travelers_bopgl_endo_1 | Issue Date 09/22/21 | Issue Date 11/21/21 |
| usli_bop_quote | prints 06/08/2025 | does not |
| nycm_insurance_bop | identical pages (bytes differ only) | identical pages |

- **Please:** remove the `BOPGL/pdfs` copies (or tell us which folder is authoritative).

## 5. The per-twin MD (second OCR copy) does not match the page - 21 twins

Some twins have two OCR copies: a per-twin folder `OCR/<LINE>/<carrier>/<twin>/{IMG,MD,pair.json}` (the
"twin_sets_4files rebuild") and a carrier-level one `OCR/<LINE>/<carrier>/IMG/<twin>/` + `MD/<twin>/`. Wherever the
two differ and we checked against the page, **the carrier-level copy was right and the per-twin copy wrong**:

| Twins | Per-twin MD says | Page and gold say |
|---|---|---|
| `auto__merchants_insurance_group_autob_endo_1__twin_001`-`_004`, page_001.md "Date Prepared" | 10/31/2024, 12/31/2025, 08/30/2024, 03/01/2025 | 08/12/2024, 10/24/2025, 06/23/2024, 12/10/2024 |
| `gl__diamond_state_insurance_company_cgl_policy_4__twin_004`, page_002.md | "Policy Period: From:   To: 05/10/2023" (date missing) | "From: 05/11/2022 To: 05/10/2023" |
| The 16 BOP twins of problem 4 | matches the wrong `BOPGL/pdfs` PDF | carrier-level matches the `BOP Liability` PDF |

The per-twin dates in the Merchants rows appear nowhere on the page or in the gold.
- **Please:** tell us which OCR copy is authoritative; deliver one copy per twin.

## 6. Page text withheld by the rebuild - 155 twins (52 originals)

- **Where:** the per-twin `pair.json` has `md_pages: 0` and an `md_withheld` note ("may still hold an original
  insured detail"); the only page text for these twins is the older carrier-level MD.
- **What we see:** in 122 of the 155, that text contains values that are in the original's gold but not in the
  twin's gold. All 155 are scans (no text layer), so we cannot check on our side whether those values are printed on
  the twin's page or are left over from the original.
- **Families** (twins): auto - hartford policy_1 (3), policy_2 (2), liberty_mutual autob_policy_3 (4), _5 (4),
  merchants_mutual renewal_1 (2), national_liability policy_1 (4), policy_2 (3), national_union policy_1 (4),
  policy_2 (4), preferred_mutual doc_1 (1), policy_1 (2), progressive policy_1 (1), main_street_america
  autob_policy (4), _2 (2), _7 (4), _9 (1); bopgl - cna policy_1 (2), hartford doc_1 (3), midstate doc_1 (4),
  travelers policy_1 (1), us_underwriters policy (4); boppr - leatherstocking renewal_1 (3), main_street_america
  dec_1 (4), merchants_mutual policy_1 (4), midstate endo_1 (4), spinnaker policy_1 (4), utica_first policy_1 (1);
  directors_officers - hudson_excess policy_1, policy_2, philadelphia policy_1, zurich policy_1, policy_2 (1 each);
  gl - arch policy_1, atlantic_casualty doc_1, diamond_state endo_2, hartford cgl_policy_1, johnson_johnson
  cgl_quote_8, markel renewal_1 (4 each); health - shelterpoint policy_1 (1); inland_marine - arch policy_1 (5);
  pl - beazley renewal_1 (1), mount_vernon doc_1 (4); professional_eo - mount_vernon renewal_1, swiss_re endo_1
  (1 each); wc - amtrust renewal_1 (5), hartford policy_1_td (2), merchants wc_doc_1, wc_doc_2, wc_policy (5 each),
  nysif renewal_1 (5), norguard renewal_1 (2), technology_insurance renewal_1 (5). Exact twin names in the CSV.
- **What we checked (12 Dec):** we read the page images of these scans with an OCR reader (it misses about 8 in
  100 printed values, measured on 200 original pages) and looked for each doubtful value:
  - 33 twins: no doubtful values in their text - included.
  - 51 twins: every doubtful value found on the page - included.
  - 54 twins: a few not found, but no more than the reader's normal misses - included.
  - **17 twins: far more not found than the reader misses - left out.** We looked at two by eye. Arch
    gl_policy_1 twin_001 page 1 prints mailing address **PO Box 2010** (gold says PO Box 2010); the text says
    **PO Box 1072**, the original's. Hartford cgl_policy_1 twin_001 page 4 prints producer **KENT CORP** (gold says
    KENT CORP); the text says **JCCD CORP**, the original's. So the gold and the page agree; the text is stale.
  - The 17: arch gl_policy_1 (twins 001-004), hartford cgl_policy_1 (001, 003, 004), leatherstocking
    boppr_renewal_1 (001-003), spinnaker boppr_policy_1 (001-003), merchants_mutual auto_renewal_1 (001, 003),
    liberty_mutual autob_policy_3 (004), atlantic_casualty gl_doc_1 (004). Values not found are in the CSV.
- **Please:** re-export the 17 with page text read from the twin's own page. The other 138 would also be safer
  re-exported the same way (our check is a sample reading, not proof).

## 7-10. Gold format problems (fixed on our side; please fix in the generator)

| # | Twins | Problem | Example |
|---|---|---|---|
| 7 | 80 (9 originals: atlantic_employers autop_endo_1, farmers renewal_1, mercury policy_1, plymouth endo_1, endo_2, renewal_1, progressive renewal_1, travelers endo_1, renewal_1) | `vehicles[n].year.parsed` is a string; schema wants an integer | `"parsed": "2017"` should be `2017` |
| 8 | 4 (`auto__merchants_insurance_group_autob_endo_1__twin_001`-`_004`) | `carrier` missing (required). Carrier is printed only as the logo, identical to the original's, pages 1, 3, 4 | original gold has `carrier.group_name` "MERCHANTS INSURANCE GROUP", page_ref [1,3,4] |
| 9 | 3 (`umbrella__ohio_security_cumbr_dec_2__twin_001`-`_003`) | made by `scan_twin (no checks, user decision 9 Dec 2026)`: gold named `<twin>.gold.json` (others `<twin>.json`); `fideon:provenance` has `created` and `varied`, which the schema does not allow; no `pair.json` | - |
| 10 | 1 (`gl__diamond_state_insurance_company_cgl_policy_4__twin_004`) | `"countersignature": {}` (empty object; schema needs it non-empty or absent). The page prints no countersign date | its sibling twins have `countersignature.date` |

---

## What we need from the data team

1. **Fix the page repaint** (problem 1): every value changed in the gold must be painted on the page.
2. **Restrict name replacement** (problem 2) to people / insured / address fields.
3. **Make each twin's page text by reading the twin's own page** with MinerU 4.2.3 standard (headers and footers
   kept), not by editing the original's text. Then text and image cannot disagree.
4. **Add a pre-delivery check:** for each twin, every gold value must be found in a real reading of the twin's page;
   list the ones that are not.
5. **One copy of each file** (problems 4, 5): one PDF folder per line, one OCR copy per twin.
6. **Send** the 4 missing umbrella originals (problem 3); **regenerate** problems 1 and 2, and re-export the 17 of problem 6.
7. **Gold output** to match the schema (problems 7-10): integer years, `carrier` always present, `<twin>.json`
   naming, only allowed provenance keys, no empty blocks.
