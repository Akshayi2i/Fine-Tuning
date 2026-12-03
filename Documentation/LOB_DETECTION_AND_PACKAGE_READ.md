# Line-of-business detection and the hinted package read — build spec

Decided 2026-12-03 (Akshay): when a caller sends no `lob`, the extraction routine detects it; a package
policy, and a policy of a line with no schema of its own, are read the way
`Documentation/Review Docs/ARCH_cpkge_hinted_read.html` describes. "No single silent mistake": every line
decision carries its evidence, detectors cross-check, and anything not sure is held for a person.

Decisions taken (the user's "go with your recommendations"):
- **D1** package gold = per part: a common gold (`_fallback.json`) + one gold per line part in that line's
  own schema, with the part's pages (format below). Training learns the common read and the part reads.
- **D2** part model default `both`: the base model's answer is the output, the adapter's is kept beside it
  for comparison, until measured; then the better one.
- **D3** not sure → read with the best line **and** hold the job for review (`needs_review`), never
  delivered straight through.
- **D4** switch-on bar: at most 1% wrong lines among decided ("sure") documents, a per-line floor, scans and
  held-out carriers reported apart. Until measured, mode `shadow` (detect and use, but every detected job is
  held for review).
- **D5** reading more pages before extraction on hard documents is accepted.

## 1. The detection chain (`serving/lob_detection/decide.py`)

```
caller lob ─► text detector (OCR, page by page) ─► model detector (page groups, reasons + quotes) ─► fallback
```

1. **Caller sent `lob`** → it is used, always. The text detector still runs as a cheap cross-check: when it
   is sure of another line and finds nothing for the caller's, flag `lob:caller_disagrees` (never override).
2. **No caller line → text detector** over the MinerU page text, page by page, until sure.
3. **Model detector** always runs when there is no caller line (one short call per page group) — it confirms
   the text detector, or decides when the text detector is not sure. It must answer with the line, a
   confidence, and evidence **quotes with page numbers**; every quote is checked against the OCR text of
   that page and an unverified quote is dropped (`lob:model_quote_not_found`).
4. **Decision table**

| Text | Model | Decision |
|---|---|---|
| sure of L | agrees (L) | L, `lob:detected_text`; straight through when mode `on` |
| sure of L | names M | L (the literal evidence), `lob:detectors_disagree`, needs review |
| sure of L | not sure / failed | L, `lob:detected_text`, needs review (in every mode: only text and model agreeing go straight through, G5) |
| not sure | sure of M (verified quotes) | M, `lob:detected_model` |
| not sure | not sure | best of either, `lob:uncertain`, needs review |
| nothing | nothing | None → `_fallback.json`, `lob:undetected`, needs review |
| package (≥2 lines) from either | | `lob = [lines]`, `package=True`, `lob:package`, **always** needs review |

Mode (`configs/inference/vllm_serving.yaml` `routing.lob_detection.mode`): `off` (today: no lob = refused),
`shadow` (default: detect and use, every detected job needs review), `on` (agreeing, sure detections go
straight through). The caller path is unchanged in every mode.

**Reading until found.** The text detector reads pages in order and stops only when one line is sure **and**
no package signal has been seen; a package signal makes it read every page (the package map needs them). The
model detector reads page groups (`batch_pages`, default 4) in order and stops when sure. Neither has a page
limit by default (D5); `max_pages` exists for tests and emergencies.

**Indirect evidence** (a line not named in plain English): payroll by class code / experience modification →
wc; VIN, garaging, drivers → auto/personal_auto (business vs individual named insured decides which);
construction class, protection class, building values → property / homeowners / dwelling_fire (owner
occupancy and HO vs DP forms decide); occurrence / general aggregate / products-completed operations → gl;
retroactive date + claims-made + professional services → pl / professional_eo; manufactured / mobile home →
mobile_homeowners; death benefit, face amount, beneficiary → life. Indirect signals weigh less than form
prefixes and declarations titles; the model reasons over them.

**Confusable pairs** must be told apart by evidence, not guessed: homeowners / dwelling_fire /
mobile_homeowners; personal_auto / motorcycle / recreational_vehicle / auto; umbrella / personal_umbrella;
pl / professional_eo / directors_officers / cyber; boppr / bopgl. **A businessowners policy that prints both
its property and its liability part is a package of `boppr` + `bopgl`** (each part read with its schema).

## 2. The hinted read (`serving/package/`)

For `package=True` (or `lob` a list), mode `FIDEON_PACKAGE_READ`:
- `hinted` (default): the design below.
- `fallback`: one read of the whole document against `_fallback.json` (what 8a2bd79 does).
- `parts`: each line's part against its schema, no common read, no hints (the old way).

Steps (`hinted`):
1. `build_package_map` — lines, pages of each line, common pages, the declarations page, from the MinerU
   markdown (section banners, coverage-part titles, form prefixes per page, the ISO common policy
   declarations / "master page" listing the coverage parts). A page with no banner continues the part before
   it. Backups when the markdown is empty for a page: the PDF text layer, then the line hint (the lines the
   detector found). **No page is lost**: `all_pages() == 1..page_count`; an unclaimed page is common.
2. `confirm_lines` — one short model call over the declarations / master page: it may add or drop a line
   (`package:line_added_by_model` / `package:line_dropped_by_model`).
3. Common read — common pages, `lob=None` (→ `_fallback.json`), hint `render_hint("package_common", lines=…,
   pages_by_line=…)`.
4. One read per line — `read_pages = package_map.part_pages(line)`, `lob=line` (its own schema; a line with no
   schema reads `_fallback`), hint `render_hint("package_part", line=…, declarations_page=…)`. Part model per
   `FIDEON_PACKAGE_PART_MODEL`: `base` (NO_ADAPTER), `adapter` (the release's), `both` (base = output,
   adapter answer kept in `PartResult.compare`; about double the part calls).
5. `merge_package` — common fields from step 3; `lob_parts[]` one entry per line (`part_id`, `lob`); each
   part's line items (coverages, locations, buildings, vehicles, drivers, rating rows, deductibles…) tagged
   with their part (`part` / `applies_to` per the common model); each part's answer validated against its own
   schema; a failed or invalid part is flagged (`package:part_failed` / `package:part_invalid`) and the rest
   kept; `route:package_fallback` audit flag; `needs_review=True` always.

A policy of **one line with no schema** (mobile_homeowners, comprehensive_personal_liability, life, other —
`common.lob.fallback_schema_lines()` minus commercial_package) is one read against `_fallback.json` with hint
`render_hint("line_named", line=…)`. `commercial_package` sent by a caller with no parts known → package
detection runs on it (step 1) to find its parts.

## 3. Shared plumbing already in place (Phase 1 — do not re-implement)

- `serving/lob_detection/types.py` — `Evidence`, `LineFinding`, `DetectorResult`, `LobDecision`, flag names.
- `serving/package/types.py` — `PackageMap`, `PartResult`, `PackageRead`, flag names.
- `prompts/hints/context.jinja` + `common.prompts.render_hint(kind, …)` — the hint wording (part of the
  prompt hash). `HINT_HEADER` in `common/prompts.py`.
- `inference_core.input_builder.build_messages(..., hint=)` — the hint after the pages, before the request.
- `serving.pipeline.ExtractionRequest` — new fields `hint`, `read_pages`, `adapter_override`; the policy
  window path plans windows over `read_pages` only and sends `hint` with every window.
- `serving.fields_first.read_fields(..., hint=, read_pages=)` — pass-through.
- `serving/stages/release.py` — `adapter_override` routes that adapter, no release calibrators.
- `common.lob`: `adapter_lines()`, `fallback_schema_lines()`, `reads_fallback_schema()`, `merge_line()`;
  `common.schemas.schema_key` (a fallback line reads `policy` = `_fallback.json`).

## 4. Interfaces each workstream provides

### A1 — text detector (`serving/lob_detection/text_detector.py`, `configs/shared/lob_signals.yaml`)
```python
def load_signals(path: Path | None = None) -> dict            # the rules file, validated
def page_evidence(page: int, text: str, signals: dict | None = None) -> list[Evidence]
def detect_from_text(page_texts: Mapping[int, str], *, signals: dict | None = None,
                     stop_when_sure: bool = True, max_pages: int | None = None) -> DetectorResult
```
`DetectorResult.findings[i].pages` = the pages that print that line's part (input to the package map).
Thresholds (`sure`, `uncertain`, per-signal weights) live in the rules file. Lines are `common.lob.adapter_lines()`.

### A2 — model detector (`serving/lob_detection/model_detector.py`, `prompts/lob_detection/*.jinja`)
```python
def detection_messages(image_paths: Sequence[str], page_texts: Sequence[str] | None, pages: Sequence[int],
                       total_pages: int, lines: Sequence[str]) -> list[dict]      # also used by training (A6)
def detection_schema(lines: Sequence[str]) -> dict                               # the JSON the answer is held to
def detection_answer(lines_found: Sequence[dict], package: bool, reasoning: str) -> str  # a target, for A6
def verify_quotes(answer: dict, page_texts: Mapping[int, str]) -> tuple[dict, list[str]]
def detect_with_model(model, generate, *, image_paths: Sequence[str], page_texts: Mapping[int, str] | None,
                      lines: Sequence[str] | None = None, batch_pages: int = 4, max_pages: int | None = None,
                      adapter: str | None = None, sure: float = 0.9) -> DetectorResult
```
Answer JSON: `{"lines": [{"line", "confidence", "evidence": [{"page", "quote"}]}], "package": bool,
"reasoning": str}`. `adapter=None` → NO_ADAPTER (the base). Without page text (image only) quotes cannot be
verified: confidence is capped below `sure`. Adds meanings for the fallback lines to `configs/lob_meanings.yaml`.

### A3 — decision chain + wiring (`serving/lob_detection/decide.py` + call sites)
```python
@dataclass(frozen=True)
class DetectionSettings: mode: str; text_sure: float; model_sure: float;
                         model_uncertain: float; batch_pages: int; max_pages: int | None; caller_check: bool
def detection_settings() -> DetectionSettings                 # routing.lob_detection in vllm_serving.yaml
def decide_lob(caller_lob: str | list[str] | None, *, page_texts: Mapping[int, str] | None,
               image_paths: Sequence[str], model=None, generate=None, settings: DetectionSettings | None = None,
               text_detect=detect_from_text, model_detect=detect_with_model) -> LobDecision
```
Wires detection (and, for a package, `serving.package.package_reads.read_package`; for a no-schema line, the
`line_named` hint) into: `azure_service/api.py` (`lob` optional unless mode `off`), `azure_service/worker.py`
(detect before choosing the model; the decision, flags and `needs_review` in the job record and result),
`testing/extract_server.py`, `serving/vllm_entrypoint.py` and `serving/pipeline.py` (`resolve_lob`).
The page text for detection: MinerU, read progressively from page 1 (the worker's reader), reused by the
extraction afterwards (never read twice).

### A4 — package map (`serving/package/package_map.py`)
```python
def build_package_map(page_texts: Mapping[int, str], *, page_count: int, lines_hint: Sequence[str] = (),
                      text_layer: Mapping[int, str] | None = None,
                      evidence_fn=page_evidence) -> PackageMap
def confirm_lines(package_map: PackageMap, *, model, generate, image_paths: Sequence[str],
                  page_texts: Mapping[int, str] | None, adapter: str | None = None) -> PackageMap
```

### A5 — package reads + merge (`serving/package/package_reads.py`, `serving/package/package_merge.py`)
```python
@dataclass(frozen=True)
class PackageSettings: read: str; part_model: str       # FIDEON_PACKAGE_READ, FIDEON_PACKAGE_PART_MODEL
def package_settings() -> PackageSettings
def line_named_hint(lob: object) -> str | None         # the hint for a no-schema single line, else None
def read_package(*, source_id: str, name: str | None, image_paths: list[str], page_texts: dict[int, str],
                 modality_mode: str, package_map: PackageMap, model, classifier, calibration,
                 adapter: str | None, settings: PackageSettings | None = None,
                 extract_fn=None, read_settings=None) -> PackageRead
def merge_package(common: PartResult, parts: Sequence[PartResult], package_map: PackageMap) -> PackageRead
```
`adapter` = the release adapter for `adapter`/`both` part reads (None: base only). Each read is one
`serving.pipeline.extract` call with an `ExtractionRequest(hint=, read_pages=, adapter_override=)`.

### A6 — training parity (`data_pipeline/`, `training/corpus_view.py`)
- Import of package golds per part (format below) and no-schema line golds.
- Corpus rows for the common read (common pages, `_fallback`, hint `package_common`), the part reads (part
  pages + declarations page, the line's schema, hint `package_part`) and no-schema lines (hint `line_named`),
  built with the same `build_messages(..., hint=)` and the same window planning over the same pages as
  serving.
- The line question rows (`classify_rows`, today refused by `build_corpus`) rebuilt on A2's
  `detection_messages` / `detection_answer`, evidence from A1's `page_evidence` on the gold document's OCR
  text (only quotes the page prints); switched on.

### A7 — measurement (after the merge)
`scripts/measure_lob_detection_text.py` (laptop: golds + OCR markdown, no GPU), the GPU chain measurement in
`scripts/measure_lob_detection.py`, `scripts/compare_package_part_models.py` (base vs adapter, Excel).

## 5. Package gold format (D1) — for the delivery

Per package document, beside its PDF:
- `<name>.gold.json` — the **common** gold, against `_fallback.json` (document, carrier, producer, insured,
  policy, premium, billing, forms, `lob_parts[]` naming each part `{part_id, lob}`).
- `<name>.part.<line>.gold.json` — one per part, against that line's schema (`gl.json`, `property.json`, …;
  a part of a no-schema line against `_fallback.json`), its `lob_parts` one entry of that line.
- `<name>.parts.json` — `{"declarations_page": 1, "common_pages": [1, 2], "parts": [{"line": "gl",
  "pages": [3, 4, 5]}, {"line": "property", "pages": [6, 7]}]}` (every page of the document placed once).
Manifest `lob` for the document: `commercial_package` (or the package's lines, comma-separated).

## 6. Rules for every workstream

- Work only in your own files (the ownership list in your brief). Do not edit `tests/conftest.py`, another
  workstream's files, or the Phase 1 files except where your brief says so.
- No `git commit`, no `git push`. Leave your changes in your worktree; the integrator collects them.
- Tests for everything you build, in new test files named for your workstream; fake models / fake text, no GPU.
- Run your own tests with `python -m pytest -n0 -q <your files>`, then the related existing tests. Ruff clean.
- Simple, precise code in the repository's style (docstrings saying why; no silent fallbacks; refuse loudly).

## 7. Gaps found by the testing agent, settled (2026-12-03, integrator)

- **G5 decision table, missing rows.** Text nothing + model not sure: the model's best (if any) as `lob:uncertain`,
  needs review; else fallback. Text not sure + model failed: the text's best as `lob:uncertain`, needs review.
  Mode `on` with **only the model** sure: needs review - only text and model **agreeing** goes straight through.
- **G8** a model "sure" with no verified quote cannot happen: A2 caps an unverified line at 0.5.
- **G9 caller cross-check.** `lob:caller_disagrees` when the text detector is sure of another line and that line
  outscores the caller's by the text margin - not only when the caller's line scores nothing (confusable pairs).
- **G15** a package line found on no page: flag `package:line_without_pages`, note that its part was read over the
  declarations page alone.
- **G19** a failed common read: flag `package:common_failed`; the parts are kept; review as every package is.
- **G1 shadow.** Shadow = detection **chooses** and the job is **held for review**; `LobDecision.shadow` means that.
- **G3 audit flag.** A package read carries `route:package_fallback`; `lob_fallback_used` stays the base-model route flag.
- **G6** detector notes carrying a flag name (`lob:model_quote_not_found`, ...) become flags in the decision.
- **G20** the common read uses the base model under part model `base`/`both`, the adapter under `adapter`.
- **G23** each detector's own rules decide its `line`; `decide` compares `DetectorResult.confidence` with
  `DetectionSettings` for straight-through vs review.
- **Hint grammar.** "a other" fixed in prompts/hints/context.jinja (article chosen by the title's first letter).
- **Businessowners (user decision 2026-12-03).** A businessowners policy that prints both its property and its
  liability part is a package of `boppr` + `bopgl`: detected as such, read part by part (each with its own
  schema), and labelled per part (section 5 format: a common gold + `golden.part.boppr` + `golden.part.bopgl` +
  `parts.json`). A BOP document that prints only one part stays a single line.

## 8. Integration (F1, 2026-12-03)

- **G5 as built.** `text_sure_alone` is removed (settings, config, tests): in mode `on` only text and model
  agreeing go straight through; a stale `text_sure_alone` in the config is refused as an unknown setting.
- **line_named for a caller's line too.** The policy window read (`serving.pipeline._extract_policy_windows`)
  adds the `line_named` hint for any single no-schema line whose request brings no hint of its own - caller,
  detectors or classifier - so every entry point (Azure worker, testing server, RunPod handler, evaluation)
  sends what training sends.
- **Package flags.** `package:line_without_pages` (G15, noted: read over the declarations page only),
  `package:common_failed` (G19), `package:no_parts` (a map with no line is read whole against
  `_fallback.json`, never a crash). An image-only package keeps its hinted lines with no pages of their own.
- **Part model in the Azure worker.** `both` / `adapter` read with the release's LoRA served by name on the
  same vLLM (`lora_on_base`, `read_package(adapter_model=)`); with none, `both` reads base only flagged
  `package:no_adapter_to_compare` and `adapter` is refused. The served package result carries
  `package_merge.package_summary` under `package` (one summary, not two).
- **Text detector.** Underlying-insurance schedules (`title_context.skip_sections`) name no parts; declarations
  headings tolerate qualifier and filler words (`heading_cores`); a business named insured (`insured`) sends a
  shared indirect clue to the commercial line; a tie is never broken by name (detector and decision).
  Model-note flags are found anywhere in a note (G6). The package map reads the detector's real signal names
  (`package:*`, `section_title`, `mention`, `indirect:*`); a mention or a section heading no other evidence
  supports never starts a part.
- **Training.** `load_labeled_documents` loads package golds; `merged_windows` scores each package read on its
  own; a whole-package merged score (`merged_package_documents`) waits for a decision (per read vs merged
  whole). `lob_detection.line_question_rows` is in configs/training/unified.yaml, off. The line question is
  its own task `lob_detection` (32,768 / 1,024, full resolution like extract: the serving engine resizes every page to
  the extraction budget, so training and serving see the same pixels); the doc-type classifier's `classify` budget is
  unchanged.

## 9. Reviews R1 / R2 (2026-12-03, F1)

- **Straight through** needs the text detector to have read every page and still agree (R1 H1); phase 2 checks a
  detected line again on the full text (`lob:full_read_differs`). Any flag but `lob:detected_text`,
  `lob:detected_model` and `lob:model_quote_neighbour_page` holds the job (R1 H2).
- **Model quotes** make a line sure only when printed on the cited page and either credited to that line by the text
  detector or two words or more, not digits only, and not credited to another line (R1 M1). Only cited pages and
  their neighbours are read (R1 M2). Two sure lines of one confusable group are no package (R1 L4).
- **Caller checks** read every page: a caller's part of a package is flagged `lob:package` and held (R1 M3); a
  caller's `commercial_package` with no parts but a sure single line is `lob:caller_disagrees` (R1 M4a). A package
  that cannot be read part by part here (no base model, a merged engine) is read once against `_fallback.json`,
  flagged `lob:package_read_unavailable`, held - never refused (R1 M4b).
- **Package result**: `package.comparison` (the adapter's answers under part model `both`), `package.unmerged_parts`
  (parts of non-common-model lines), `package.part_values` (part-vs-part conflicts, `package:part_value_conflict`);
  part field flags are prefixed by their read (`part_2/...`); look-alike rows across reads are flagged
  `package:possible_duplicate_rows` (copies read only from the declarations page are kept once);
  `FIDEON_PACKAGE_MAX_PARTS` (8) flags `package:many_parts`. Part reads are held to their read pages' printed text
  (image-only included); `fields_verified` says whether that check ran. Package reads bypass the serving plan's
  fallback routing. The declarations page is a common page or none; common pages that may hold a part's schedule
  are shared with that part (`PackageMap.shared_pages`, `package:page_shared`).
- **Training**: the line question is its own task `lob_detection` at full resolution (the serving engine's pixels);
  package reads are scored by their `line`, a package document as `commercial_package`; repeat passes and
  `reading_key` keep reads apart; render rotation and rehearsal use the document's line. Import refuses package
  golds that disagree with their map.
- **Prompt hash (R2 L1)**: `prompt_input_files` hashes the base-only prompts too (`prompts/lob_detection/*`,
  `prompts/package/confirm_lines.jinja`): editing one refuses every promoted release at start-up. Left so on
  purpose - the safe direction while `line_question_rows` may train the detection prompt.
- **L3 (R1)**: an Azure caller job's phase-1 fields are served before the caller check, which runs on the full text
  in phase 2; its final result carries the finding.

## 10. Package scoring in the quality gate (user decision 2026-12-03)

Per read: the common read and each part are scored against their own gold and schema
(`evaluation.validation_generation.merged_windows` groups by read; scores are keyed by the read's line). A
merged-whole score is a later, second number, to be added before packages go live in production
(`merged_package_documents` raises until then).

