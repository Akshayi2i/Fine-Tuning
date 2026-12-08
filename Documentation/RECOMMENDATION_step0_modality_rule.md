# Recommendation: a more robust scanned-vs-digital rule for Step 0

- **Written:** 2026-12-08.
- **For:** whoever owns the upstream **Step 0** modality detector — the component that
  decides, per document, whether a PDF is *native* (has a usable text layer) or *scanned*
  (image-only). In this repo that decision is received from upstream, not made here
  ([adapters/modality.py:13-17](adapters/modality.py#L13-L17)).
- **Status:** a recommendation, not a change to this repo. It is not our code to build.
- **Source:** a read of the sibling engine **Fideon SLM** (`D:\Fideon SLM`), with file:line so
  you can verify every claim, plus our own in-repo reference detector.

---

## Why Step 0 matters and where simple rules fail

Step 0 routes the whole pipeline: a *native* document gets cheap text extraction; a *scanned*
one goes to OCR and the vision model. Getting the call wrong is expensive both ways — a scanned
document mis-read as native extracts almost nothing, and a native one mis-read as scanned pays
OCR + VLM cost it did not need.

Two simple rules both fail on real insurance PDFs:

1. **Averaging characters per page.** A policy of 48 pages where 2 are dense cover letters and
   46 are scanned endorsements *averages* above a per-page threshold and is wrongly called
   native — then 46 pages extract nothing. (Fideon SLM hit exactly this on a Chubb Agribusiness
   policy; it is the worked example in their docstring, `D:\Fideon SLM\fideon\routing\step0.py`
   lines 25-42.)
2. **All-or-nothing ("any page lacking a text layer ⇒ scan the whole document").** One odd page
   — a photo cover, a single inserted scan — flips an otherwise-digital document to the OCR path.
   This is what **our** in-repo reference detector does today
   ([adapters/modality.py:43-47](adapters/modality.py#L43-L47)): `NATIVE` only if *every* page has
   a text layer, else `SCANNED`.

Both are the same mistake: a whole-document verdict driven by a single statistic that a handful
of pages can dominate.

---

## The recommended rule (from Fideon SLM, with file:line)

A **page-fraction** rule with a **two-stage** check for mixed documents, over **content pages**
only. All references below are `D:\Fideon SLM\fideon\routing\step0.py` unless noted.

### 1. Classify each page, not the document average
`page_kind()` (lines 146-192) labels each page **native / thin / sparse / scanned / blank**:
- A page is **native** at or above **`NATIVE_CHAR_THRESHOLD = 150`** extractable characters
  (line 23).
- A **zero-character** page is a **scan** only if an image covers at least
  **`SCANNED_PAGE_IMAGE_COVERAGE = 0.5`** of the sheet (line 141); otherwise it is **blank**
  (there is nothing on it to OCR). `get_image_info()` is called only for zero-char pages, so
  native documents do not pay for it.

### 2. Decide on the fraction of *content* pages
- The document is native when at least **`NATIVE_PAGE_FRACTION = 0.90`** of its **content**
  pages are native (lines 43, 205-278) — *not* an average.
- **Blank and sparse pages leave the denominator; scanned pages stay in it.** This is the key to
  the Chubb case: the 2 dense pages cannot carry 46 scanned ones, because the fraction is over
  real content.

### 3. A second stage for genuinely mixed documents
If the 90% rule says scanned, re-examine page by page (`assess_modality`, lines 406-466): the
document stays **native** when text pages are at least **two-in-three**
(**`TEXT_PAGE_SHARE = (2, 3)`**, line 328) of content pages. So a digital policy with a photo
cover or one inserted scan stays native (reason `text_layer_with_image_pages`), while a document
that is a third or more images becomes `scanned_pdf` (reason `partly_scanned`, lines 460-463).

### 4. Catch text layers that lie
A text layer is not proof of a native document:
- **Whitespace-only text counts as zero characters** (`count_page_characters`, lines 105-122;
  the `strip()` guard at 121-122). A blank OCR overlay must not read as native.
- **Invisible OCR overlays** — a scanner's OCR laid under a page image, PDF text render mode 3 —
  are detected (`_is_overlay` / `_text_is_invisible`, lines 484-519;
  **`OVERLAY_INVISIBLE_SHARE = 0.9`**, line 339) and treated as a scan (reason
  `invisible_text_layer`). The switch defaults **on** (lines 390-403).
- **Drawn-figure PDFs** — a text layer is present but the *numbers* are drawn as vector outlines,
  so the figures are not in the extractable text — are flagged (`data_is_drawn()`, lines 588-597;
  **`DRAWN_GLYPH_RATIO = 0.5`**, line 66) and forced to OCR (reason `drawn_text`).

### 5. Edge cases
`detect_modality(pdf_bytes)` (lines 599-613) opens and closes the document; an empty / zero-page
document is `scanned_pdf` (line 421); a password-protected one raises rather than guesses
(lines 358-365, 416-419).

---

## Also recommended: propagate a reason code

Fideon SLM returns **why** a document was classified, not just the verdict — an enumerated
`ModalityReason` (lines 341-352): `text_layer_with_image_pages`, `partly_scanned`,
`invisible_text_layer`, `drawn_text`, and so on. This is worth adopting on its own: when a
document is routed to the expensive path, the reason makes triage and debugging possible instead
of a bare "scanned". Downstream can also use it (e.g. a `partly_scanned` document is a candidate
for per-page routing).

---

## What our in-repo reference detector already does (for comparison)

Our (bypassed) reference at [adapters/modality.py](adapters/modality.py) +
[adapters/ocr_pages.py](adapters/ocr_pages.py) already has some of the "lying text layer"
protections — it may be useful as a second reference implementation:
- Invisible / transparent text excluded from the character count
  (`INVISIBLE_TEXT_MODES = (3, 7)`, [adapters/ocr_pages.py:36-45](adapters/ocr_pages.py#L36-L45)).
- A blank page (no text, no image, no drawing) counts as digital, not a scan
  ([adapters/ocr_pages.py:47-67](adapters/ocr_pages.py#L47-L67)).
- Drawn-figure detection with a `force_ocr` path
  ([adapters/modality.py:92-102](adapters/modality.py#L92-L102)).

What it **lacks** vs the recommendation above: the **page-fraction + two-in-three** rule. Ours is
all-or-nothing (§Why, failure mode 2). Its per-page threshold is 30 characters
([adapters/ocr_pages.py:31](adapters/ocr_pages.py#L31)), against Fideon SLM's 150 — a difference
worth reconciling against your own documents.

(Note: in this repo the live path OCRs every page regardless, by configuration, so our detector's
verdict does not currently change routing. The live scanned-vs-digital decision is yours.)

---

## What to check on your side

1. Does Step 0 use an **average** or **all-or-nothing** rule? If so, a 2-dense / 46-scanned
   document is a real mis-route; the fraction rule fixes it.
2. Does it exclude **whitespace-only** and **invisible OCR overlay** text from "has a text layer"?
3. Does it catch **drawn-figure** PDFs (numbers as vector outlines)?
4. Does it return a **reason code** the rest of the pipeline can read?

---

## Honest caveats (please read before adopting)

- This is from a **code study** of Fideon SLM, not from running it. The file:line citations are
  there so you can verify each point against the source.
- **Neither engine has a published real-document accuracy figure** for modality detection, so
  "Fideon SLM does it this way" is **not** proof it is more accurate on your corpus. Treat the
  rule as a well-reasoned default, not a measured winner.
- The thresholds — `0.90` page fraction, `150` chars/page, two-in-three, `0.5` image coverage,
  `0.9` overlay share — are **Fideon SLM's**, tuned on their documents. Re-check them against a
  sample of your own before trusting them.

## A cheap way to validate it helps

Assemble a small, labelled set that includes the failure cases and confirm the verdict on each:
- a mostly-scanned policy with a few dense text pages (should be **scanned**),
- a digital policy with a photo / scanned **cover** page (should stay **native**),
- a scan carrying an **invisible OCR overlay** (should be **scanned**, not native),
- a native PDF whose figures are **drawn as outlines** (should route to OCR),
- a one-third-images mixed document (should be **scanned**, reason `partly_scanned`).

If the current Step 0 already gets all of these right, it is as good as this recommendation and
no change is needed.
