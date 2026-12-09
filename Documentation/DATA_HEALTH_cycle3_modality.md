# Cycle 3 data health — document modality mix

- **Measured:** 2026-12-10
- **What:** every cycle-3 original document (`data/c3_prep/originals/pdf/`), classified digital /
  hybrid / scanned by the pipeline's own detector.
- **Why this note exists:** `data/` is gitignored, so the measurement is recorded here (tracked)
  rather than beside the data. It answers "is training/testing fed a real spread of digital, scanned
  and hybrid documents, or mostly scans?"

## How it was measured (reproducible)

For each PDF, `adapters.ocr_pages.text_layer_pages(pdf_bytes)` returns one boolean per page — `True`
when the page has visible text (or is blank: nothing to OCR), `False` when it has an image/drawing but
no visible text (a scan page). This is the exact primitive `adapters.modality.detect_modality` keys
on. Classification per document:

- **digital** — every page `True` (this is what `detect_modality` returns as `native_pdf`);
- **scanned** — every page `False`;
- **hybrid** — a mix (some digital pages, some scan pages). `detect_modality` folds hybrid into
  `scanned_pdf`; this note separates the two.

625 originals measured, 0 read errors. (Memory had the final count as 629; 625 are on disk here.)
Twins/copies are not counted separately — a twin is the same document with changed values, so it
carries its original's modality.

## Headline mix

| Modality | Documents | Share |
|---|---|---|
| Digital (all pages have a text layer) | 422 | 67.5% |
| Hybrid (mixed pages) | 80 | 12.8% |
| Scanned (image-only pages) | 123 | 19.7% |
| **Total** | **625** | 100% |

At the page level: 24,096 pages — 18,739 digital (77.8%), 5,357 scan (22.2%).

**Read:** the corpus is majority digital, with a real minority of scanned (~20%) and hybrid (~13%).
It is not a scan-only corpus, and all three modalities are present in meaningful numbers.

## The provider's folder labels do not match reality

The data is filed into `hybrid/` and `scanned/` folders, but the names are unreliable — the pipeline
detects modality itself and never reads these folder names, so this does not affect training or
serving; it only means **do not trust the folder names as a modality signal**.

| Folder label | → digital | → hybrid | → scanned | total |
|---|---|---|---|---|
| `hybrid/` | 421 | 71 | 5 | 497 |
| `scanned/` | 1 | 9 | 118 | 128 |

The `hybrid/` folder is 85% actually fully-digital; it was used as a catch-all for "not a plain scan."

## Per line (digital / hybrid / scanned)

| Line | digital | hybrid | scanned |
|---|---:|---:|---:|
| auto | 30 | 2 | 18 |
| bopgl | 7 | 12 | 12 |
| boppr | 44 | 8 | 12 |
| builders_risk | 4 | 8 | 0 |
| commercial_fire | 1 | 0 | 0 |
| commercial_package | 123 | 12 | 7 |
| comprehensive_personal_liability | 0 | 2 | 0 |
| cyber | 11 | 1 | 0 |
| directors_officers | 2 | 0 | 10 |
| dwelling_fire | 33 | 0 | 0 |
| flood | 6 | 0 | 5 |
| gl | 33 | 17 | 21 |
| health | 0 | 0 | 2 |
| homeowners | 24 | 2 | 2 |
| inland_marine | 1 | 0 | 3 |
| life | 2 | 0 | 0 |
| mobile_homeowners | 6 | 0 | 0 |
| motorcycle | 10 | 0 | 3 |
| ocean_marine | 3 | 0 | 1 |
| personal_auto | 21 | 1 | 1 |
| personal_umbrella | 7 | 0 | 0 |
| pl | 8 | 2 | 12 |
| professional_eo | 1 | 0 | 4 |
| property | 3 | 0 | 0 |
| recreational_vehicle | 15 | 1 | 0 |
| umbrella | 21 | 9 | 1 |
| wc | 6 | 3 | 9 |
| **Total** | **422** | **80** | **123** |

## Per-line gaps worth a decision before training

Overall the mix is healthy, but modality is uneven per line, so some lines are learned in only one
form:

- **No digital examples:** `health` (0/0/2, scanned only), `comprehensive_personal_liability`
  (0/2/0, hybrid only).
- **Scan-heavy:** `directors_officers` (2 digital / 10 scanned), `professional_eo` (1/4), `pl`
  (8/12), `inland_marine` (1/3).
- **No scanned examples (all digital or digital+hybrid):** `commercial_fire`, `dwelling_fire` (33),
  `life`, `mobile_homeowners`, `personal_umbrella`, `property`, `cyber`, `builders_risk`,
  `recreational_vehicle`. For these lines a *scanned* copy is never seen in training, so accuracy on a
  scanned version of that line is untested.

The pipeline handles all three modalities uniformly (one input builder; every page read by OCR,
`read_every_page_by_ocr: true`), so this is a **data-coverage** question, not a code question: whether
to request more documents of the missing modality for the thin lines before cycle 3 trains.
