# Extraction routine: fix instructions for Claude Code

Written 2026-11-22 from a static review of `fine-tuning-main_6.zip` (archive dated 2026-11-20).
Companion document: "Extraction routine review: flaws, architecture and team fix guide". Finding
numbers here (P1..P8, R1..R8, A1, A2, and the solution-architecture items S1..S10) are the same
as there. The diagrams are Mermaid: GitHub and most editors draw them; as text they still read top
to bottom.

**Nothing in the repository was run during the review.** Every finding below was proven by reading
files and by `grep`. Line numbers are from the archive and may have moved. Re-check each one before
you edit.

---

## 0. How to use this file

**If you are a person:** open Claude Code in the repository root. Paste section 1 (ground rules) and
ONE work package from section 3 or section 4. Review the result. Then move to the next. Do not paste the whole
file as one task.

**If you are Claude Code:** read section 1 first. It is binding for every work package. Then do only
the work package you were given.

---

## 1. Ground rules (binding for every work package)

1. **The repository's `CLAUDE.md` wins.** Where this file and `CLAUDE.md` disagree, follow `CLAUDE.md`.
   In particular:
   - Do not commit and do not push unless the user asks. When asked, use the configured identity and
     no assistant attribution of any kind.
   - State only what you have checked. Give the file and line, or the command and its output, with
     every claim. If something is not known, say "not checked yet" and name the check.
   - Explain in simple terms first. Commands come last.
   - "Fixed" means it was run. Say what it was run on, and what was not run.
2. **Prove the flaw before you touch it.** Each work package has a "Re-check first" step. Run it and
   show the output. If the flaw is not there any more, stop and report that. Do not fix from memory.
3. **Never edit the client's files.** Everything under `configs/canonical schema/` is the client's.
   What this repository changes for the model goes in `configs/model_view.yaml` or in code.
4. **Never hand-edit generated prompt files.** `testing/prompts/*.prompt.txt` are written by
   `python -m testing.render_prompts --write`.
5. **A change to a served prompt is a new prompt version.** Work packages P1 to P5 change what the
   model reads. Each of them must:
   - bump `PROMPT_TEMPLATE_VERSION` (and `FAST_LAYOUT_VERSION` when the fast layout changes) in
     `common/prompts.py`;
   - regenerate the reference prompts;
   - say plainly in the report: "this needs a corpus rebuild and a training cycle; the adapter
     trained on the old prompt is refused by the new hash".
   Do P1 to P5 together, as one prompt version, not one by one.
6. **Work packages R1 to R8, P7, A1 and A2 must not change any served prompt or answer.** Prove it:
   `python -m testing.render_prompts --check` passes and `common.prompts.prompt_hash()` prints the
   same value before and after.
7. **Ask before deciding.** Items marked **DECISION** need the user's answer. Lay out the options in
   plain words and stop. Do not pick one silently.
8. **Small changes.** One work package, one branch, one reviewable diff. No drive-by refactors.
9. **Tests.** Add a test that fails before your change and passes after. Run
   `pytest -q -m "not gpu and not azure"` and `ruff check .` and report the result. If you could not
   run them, say so.

---

## 2. Order of work

| Phase | Work packages | Changes a served prompt? | Needs a retrain? |
| --- | --- | --- | --- |
| 1. Make the checks honest | R4, R5, R3, R2, R8 | No | No |
| 2. Make the measurement honest | R1, P7, R6 | No | No |
| 3. Fix the prompts for the next corpus | P1, P2, P3, P4, P5 | Yes | Yes, once, for all five |
| 4. Move the code | A1, then A2 | No (prove it) | No |
| 5. Settle the dormant items | P6, P8, R7 | P6 and P8 yes, when switched on | With the profile they belong to |
| Alongside, as each is decided | S1 to S10 (section 4) | No | No |

```mermaid
flowchart LR
  P1["Phase 1: honest checks<br/>R4 R5 R3 R2 R8"] -->|each guard seen to fire once| P2["Phase 2: honest numbers<br/>R1 P7 R6"]
  P2 -->|routine reads as production| P3["Phase 3: ONE prompt version<br/>P1 P2 P3 P4 P5"]
  P3 -->|rebuild corpus, retrain, pass gate| P4["Phase 4: move the code<br/>A1 then A2"]
  P4 -->|prompt hash unchanged| P5["Phase 5: dormant items<br/>P6 P8 R7"]
```

Each arrow label is the proof that lets the next phase start. Only the arrow out of Phase 3 costs a
training cycle.

No time estimates are given. None was measured.

---

## 3. Work packages

### Phase 1

#### R4. The production image switches off the prompt-length guard

**What is wrong, in plain words.** A safety check compares the number of tokens the model server
counted with what the pages should cost. It needs code from the `training` folder. The production
image does not contain that folder. So in production the check fails to start, writes one debug
line, and never runs.

**Re-check first.**

```
grep -n "from training" inference_core/prompt_tokens.py        # expected: lines 45 and 96
grep -n "COPY\|Not training" azure_service/Dockerfile           # expected: no "COPY training/"
sed -n 903,920p serving/pipeline.py                             # expected: except Exception -> log.debug -> return
grep -rn "from training\|import training" common serving inference_core calibration azure_service evaluation/metrics
```

**Change.**

1. Read `training/length_check.py`. Move the pure helpers the guard uses (`png_size`, `image_tokens`,
   `TOKENS_PER_MESSAGE`, `TOKENS_PER_IMAGE_WRAPPER`, `RESIZE_FACTOR`, `LengthCheckError`) into a new
   module under `common/` (suggested: `common/token_math.py`). They import only the standard
   library, so nothing else needs to move.
2. In `training/length_check.py`, import those names from the new module, so every existing caller
   keeps working.
3. Point `inference_core/prompt_tokens.py` at the new module.
4. In `serving/pipeline.py` `_check_prompt_tokens`: when the check cannot run, log once per document
   at WARNING and record it in the window's stat (for example `stat["prompt_check"] = {"ran": False,
   "why": ...}`). It must still never fail a window.
5. `evaluation/metrics/coverage_metrics.py:368` imports `training.vit_gate`. `evaluation/` is copied
   into the image. Find out whether any code the worker reaches can call that line. Report what you
   find. Do not move it unless it is reachable.

**New test.** `tests/test_production_image_imports.py`:
- Parse the `COPY` lines of `azure_service/Dockerfile` to get the folders the image holds.
- Copy exactly those folders into a temporary directory.
- In a subprocess with `PYTHONPATH` set to that directory only, import `azure_service.worker`,
  `serving.fields_first`, `serving.pipeline`, and call
  `inference_core.prompt_tokens.expected_prompt` on a one-image message.
- Fail on any `ModuleNotFoundError`.
This test must fail before step 3 and pass after.

**Done when.** The new test passes; `grep -rn "from training" inference_core serving common calibration`
prints nothing; the report states whether `coverage_metrics.py:368` is reachable.

---

#### R5. The CI secret scan fails by its own pattern

**What is wrong.** The scan fails the build when the text `AccountKey=` appears anywhere. It appears
in 16 lines of 10 committed files, all placeholders.

**Re-check first.**

```
sed -n 80,95p .github/workflows/ci.yml
grep -rInE '(AccountKey=|SharedAccessSignature|BEGIN [A-Z ]*PRIVATE KEY)' . --exclude-dir=.git --exclude-dir=.github | wc -l   # expected: 16
```

Also open the CI run history and report whether the `secrets-scan` job is red today.

**Change.** Replace the pattern with ones that match real secrets, not the words:
- a storage key: `AccountKey=` followed by 86 or more base64 characters;
- a SAS signature: `sig=` followed by 40 or more URL-safe characters;
- a private key block: keep the existing `BEGIN ... PRIVATE KEY` pattern.
The Azurite development key in `azure_service/DEPLOY.md:534` is public and well known. Allow it by
exact file and line pattern, with a comment saying why. Do not allow-list whole folders.

**Done when.** The new command prints nothing on a clean tree and exits 0. Then prove it can fire:
add a fake 88-character key to a scratch file, run the command, show that it is caught, and delete
the scratch file.

---

#### R3. Failed documents vanish from the exit code and the averages

**What is wrong.** `testing/run_extraction.py` exits 0 unless every document failed (line 575). The
mean accuracy is over scored documents only (lines 339-343).

**Re-check first.** `sed -n 339,343p testing/run_extraction.py; sed -n 572,576p testing/run_extraction.py`

**DECISION.** This changes documented behaviour (`IMPL-12` says "exit 1 only when every document
failed"). Proposed: exit 1 when any document failed, unless `--allow-failures N` is given and the
failures are at most N. Ask the user to confirm before changing the exit code.

**Change (after confirmation).**
1. Add `--allow-failures` (default 0).
2. In `summary.json`, beside every mean, write its counts: `scored`, `failed`, `not_scored`.
3. Print one closing line: "read X, scored Y, failed Z, not scored W".
4. Update `IMPL-12` and the README command block to match.

**Done when.** A test with one failing document out of two shows exit code 1 and the counts in the
summary.

---

#### R2. A second run overwrites the first

**What is wrong.** Results go to `results/<tag>/<source_id>.json` and `metrics/<tag>/summary.json`.
The mode, the tenant and the run are not in the path. A second run of the same model replaces the
first; the registry keeps both rows pointing at one file.

**Re-check first.** `sed -n 255,257p testing/run_extraction.py; sed -n 496p testing/run_extraction.py`
and list every reader of these paths:
`grep -rn "results_dir(\|metrics_dir(\|RECORD_FILE\|extraction_registry" --include=*.py . | grep -v "^./tests"`

**DECISION.** Proposed layout: `testing/results/<tag>/<run_id>/` and `testing/metrics/<tag>/<run_id>/`,
where `run_id` is a UTC timestamp plus the mode (for example `20261122T0931Z-image_only`). Each run
folder holds a `run.json` with: model tag, adapter, mode, path (see R1), tenant, corpus, split,
document count, `prompt_hash()`, git commit. `test_record.csv` stays per tag and gains a `run_id`
column. Ask the user to confirm the layout, because `testing_record` and the team workbook read
these files.

**Change (after confirmation).** Implement the layout; write registry rows with `run_id`; write the
registry atomically (temporary file, then rename), as `write_whole` already does in the job server.

**Done when.** A test runs the batch twice with two modes and finds both result sets on disk, each
with its `run.json`.

---

#### R8. The CI coverage gate leaves out the serving path

**Re-check first.** Read the "Tests" and "Coverage gate" steps of `.github/workflows/ci.yml`. Confirm
that no `--cov=serving...` appears.

**Change.** Measure today's coverage of `serving.pipeline`, `serving.policy_merge`,
`serving.printed_values` and `serving.fields_first`. Report the four numbers. Add them to the gate
with a threshold at the measured value rounded down, so coverage can only go up. Do not invent a
threshold.

**Done when.** The CI file lists the four modules and the report shows the measured numbers.

---

### Phase 2

#### R1. The test routine does not read documents the way production does

**What is wrong.** `IMPL-12` says the routine "mirrors the exact production inference path". It does
not:

| | `testing.run_extraction` | Production (`azure_service/worker.py`) |
| --- | --- | --- |
| Model reads | text + image by default (line 536) | image only, first (`serving/fields_first.py:319`) |
| Entry | `serving.pipeline.extract` | `read_fields`, then `add_full_text` |
| Confidence | identity; every field flagged (lines 469-474) | the release's calibrators |
| Line of business | from the gold label's metadata (line 428) | sent by the caller |

**Re-check first.** Show each line above. Then read how the gate already reads a stored document
"as served": `evaluation/golden_eval.py` (look for `borrowed_printed_check`, `_recalibrate`,
`IMAGE_ONLY_MODE`). The gate's reading is the reference. Do not write a third implementation.

**DECISION.** Two options to put to the user:
- (a) `run_extraction --as-served --release <id>`: image-only reading, held to the stored page text,
  with the release's calibrators and thresholds, by calling the same functions the golden eval
  calls. Default stays as today.
- (b) the same, and `--as-served` becomes the default; the old behaviour is `--path standard`.

**Change (after the choice).** Implement the option by reuse. Record the path and the calibration
source in `run.json` (R2) and in every metrics file. Rewrite the Goal paragraph of `IMPL-12` to say
exactly which paths the routine can run and which one production uses.

**Done when.** A CPU test with the echo backend shows that `--as-served` produces the same answer
object as the golden eval's reading for the same stored document.

---

#### P7. Reference prompts do not cover what is trained or served

**What is wrong.**
- Reference prompts cover seven personal lines (`common/schemas.py:118`). Cycle 2 trained `gl`,
  `bopgl`, `boppr`, `wc`. None has a reference file.
- Window prompts are rendered in `ocr_plus_image` only (`testing/render_prompts.py:88`). Production
  reads `image_only` first.
- Sixteen whole-schema policy files (`policy*.prompt.txt` without a group) show a request serving
  never sends: every policy is read in windows (`serving/pipeline.py:1930-1938`).
- `Documentation/Prompts/` is in the standard format at an older schema version, and nothing in the
  repository generates it.

**Re-check first.** `ls testing/prompts | grep -c "gl\.\|wc\.\|bopgl\|boppr"` (expected 0);
`sed -n 86,89p testing/render_prompts.py`; `head -3 Documentation/Prompts/gl/system_prompt.gl.decl.ocr_plus_image.txt`.

**Careful.** Do NOT change `SNAPSHOT_LINES`. `tests/test_schema_contract.py:688` asserts it has
seven entries, and release-routing tests use it. Add a separate tuple in `testing/render_prompts.py`
(suggested `REFERENCE_WINDOW_LINES`) that holds the seven plus `gl`, `bopgl`, `boppr`, `wc`.

**Change.**
1. Render window prompts for every line of the new tuple, every group `groups_for(lob)` returns,
   in both `REFERENCE_MODES`.
2. Update the stale comment at `testing/render_prompts.py:42-44` ("the primary production mode").
3. **DECISION:** the sixteen whole-schema policy files. Options: keep only `policy.prompt.txt`
   (a test reads it), or keep all and mark them "not sent by serving" in the banner. Ask.
4. **DECISION:** `Documentation/Prompts/`. Options: delete it and point to `testing/prompts/`, or
   add `python -m testing.render_prompts --docs` that writes it. Ask.

**Done when.** `python -m testing.render_prompts --check` passes with the new files; `prompt_hash()`
is unchanged (reference files are not prompt input); the report lists the new files.

---

#### R6. The specs are behind the code and mostly changelog

**Step 1: corrections with no decision needed.** Re-check each, then fix the text:

| Where | Says | The code says |
| --- | --- | --- |
| `IMPL-12` line 40 | window groups `decl`, `arrays`, `lineblk` | files are `decl`, `arrays`, `forms` (+ `lineblk` on lines that have a remainder) |
| `IMPL-12` line 13 | mirrors the exact production path | see R1 |
| `IMPL-12` line 1 | title "SPEC 12" | line 7 warns not to confuse it with Fideon SPEC_12; title it "IMPL-12" |
| `serving/pipeline.py` lines 8-16 | "page-route if the document is long" | every page is read in windows (line 1920) |
| `configs/schema_sections.yaml` lines 168-170 | `lineblk` asks nothing outside GL | `wc` leaves it `countersignature`, `wc`; `boppr` leaves it `countersignature`, `claims_made_terms` |
| `configs/shared/sequence.yaml:31`, `configs/shared/vision.yaml:38` | classifier reads page 1 | `CLASSIFIER_PAGES = 2` (`serving/doc_type_classifier.py:283`) |
| `common/prompts.py:11`, `prompts/system_prompt_template.jinja:9` | `test_prompt_parity` | no test has that name; name the real ones (`tests/test_parity.py`, `tests/test_serving_parity.py`) |
| `prompts/system_prompt_template.jinja:20` | `test_prompt_carries_descriptions_but_no_alias_strings` | real names: `test_no_alias_string_reaches_the_prompt`, `test_the_prompt_files_carry_no_alias_strings` |
| `README.md` lines 807, 894, 896 | spike pending, fast format unmeasured, pilot unrun | `Training Records/Cycle 2/` holds a full report dated 2026-11-17. Ask the user what the status lines should say now; do not guess. |

Careful: the two `.jinja` edits above are inside `{#- ... -#}` comments. Confirm with
`render_prompts --check` that no rendered prompt changed.

**Step 2: DECISION.** Split each `IMPL-NN` file into the current specification (rewritten in place
when code changes) and a changelog (dated history, appended). `scripts/combine_specs.py` builds
`IMPL_ALL_COMBINED.md` and must follow. Also: `azure_service/` is the production service and has no
spec of its own. Ask the user whether to add one. Do not restructure sixteen files without a yes.

**Step 3: a check that keeps it true.** Add `tests/test_doc_references.py`: collect every
`tests/test_*.py` path and every `test_*` name mentioned in `Documentation/Implementation MDs/IMPL-*.md`,
`README.md`, `prompts/**/*.jinja` and module docstrings; fail when one does not exist in `tests/`.
Show the list it finds on the first run.

---

### Phase 3 (one prompt version; see ground rule 5)

Before any Phase 3 edit, write down the current `prompt_hash()` and `PROMPT_TEMPLATE_VERSION`.

Where each prompt flaw sits in one production request (fast format, in the order the model reads it):

```mermaid
flowchart TB
  S["1. System message: the same for every group"] --> U["2. Pages of this window: image, page marker, OCR text"]
  U --> R
  subgraph R["3. Request block, sent last"]
    R1["Keys to read here, and keys read by other requests"]
    R2["Fields: key, kind, meaning"]
    R3["Value kinds: what the value holds"]
    R4["Codes: each code with its meaning"]
  end
  R --> A["4. Answer: compact JSON, held to the schema by the grammar"]
  F4(["P4: says no text, then page text"]) -.-> S
  F1(["P1: forbids what form_refs asks for"]) -.-> R1
  F5(["P5: descriptions quote printed labels"]) -.-> R2
  F3(["P3: says raw and parsed, the keys are r and v"]) -.-> R3
  F2(["P2: printed names stand in as meanings"]) -.-> R4
```

What one prompt edit sets in motion, and why P1 to P5 travel together:

```mermaid
flowchart LR
  E1["1 Edit template or meaning"] --> E2["2 Render and read the prompt"] --> E3["3 Bump the version: prompt hash changes"]
  E3 --> E4["4 Rebuild the corpus"] --> E5["5 Train the adapter"] --> E6["6 Pass the gate"] --> E7["7 Shadow check"] --> E8["8 Promote, by a person"]
```

#### P1. The schedules request contradicts itself on form numbers

**What is wrong.** The request tells the model that a value belonging under `forms_and_endorsements`
is "read there: leave it out here". The same request asks for `coverages[].form_refs`: the form
numbers printed with a coverage. For an endorsement coverage these are the same numbers
(`gl.coverage_codes.yaml:17`).

Cycle 2 scored `coverages[].form_refs` at 2% over 1,420 values. **It is not proven that this
sentence is the cause.**

**Re-check first, and investigate before editing.**

```
grep -n "leave it out here\|form_refs" testing/prompts/policy_homeowners.arrays.prompt.txt   # lines 96 and 118
grep -n "leave it out here" prompts/fast/group.jinja prompts/doc_types/policy.jinja
```

Then answer these three questions with data, and report them before changing anything:
1. In the training rows, do the targets of `arrays` windows carry `form_refs` when the gold has
   them? (Read how window targets are built; show one real row if a corpus is at hand.)
2. In v4's stored gate answers: how many `form_refs` are missing in the answer, present but
   different, present and equal?
3. For the "different" ones: show five pairs of gold and answer. Is it the edition, spacing, or a
   different form?
If no corpus or stored answers are reachable from where you run, say so and ask the user for them.

**Change (only if 1-3 point at the prompt).** The templates must not name fields in prose
(`prompts/doc_types/policy.jinja` header). So render the exception from the schema:
- pass the template a list of the slice's "printed plain-string" fields
  (`common/model_view.py` `PRINTED_STRING_FIELDS`), when the slice holds any;
- when the list is not empty, the read-elsewhere sentence ends with: a value printed beside an entry
  of this request is still written in that entry's own field (name the fields from the list).
Apply the same change to `prompts/fast/group.jinja` and `prompts/doc_types/policy.jinja`.

**Done when.** The rendered `arrays` prompt states the exception; a new test asserts that no
rendered request both lists a section under "read by other requests" and holds a printed-string
field without the exception sentence.

---

#### P2. Coverage codes carry a printed name, not a meaning

**What is wrong.** The prompt says "Choose by meaning, not by the printed name". The codes are then
shown with one carrier's printed name (`common/model_view.py` around lines 232-236 builds each
code's description from `name`). `configs/coverage_code_meanings.yaml` was created to fix this: it
has 137 `meaning:` entries, all empty, and no code reads it.

**Re-check first.**

```
grep -c "meaning: ''" configs/coverage_code_meanings.yaml
grep -rn "coverage_code_meanings" --include=*.py .          # expected: nothing
grep -n "PERSONAL ARTICLES COVERAGE\|Liabili$" "configs/canonical schema/LOB Schema/homeowners.coverage_codes.yaml"
```

**This package has a human part.** The meanings must be written by someone who knows the coverages.
Claude Code must NOT write them from general knowledge and ship them. It may draft them for review,
clearly marked as drafts, only if the user asks.

**Change.**
1. The meanings file lists the shared codes and the seven personal lines only. It holds no `GL_`,
   `WC_`, `BOPGL_` or `BOPPR_` code (`grep -c "GL_\|WC_\|BOPGL_\|BOPPR_" configs/coverage_code_meanings.yaml`
   prints 0). Extend the template for `gl`, `bopgl`, `boppr` and `wc` first, from their
   `*.coverage_codes.yaml`, and tell the user these four lines are the ones to fill first: they are
   the lines Cycle 2 trained.
2. Wire the file in: where a code's description is built, use `meaning` (plus `tell_apart` when
   present) if it is filled, else fall back to `name` as today.
3. Add the file to `common.prompts.prompt_input_files()` so the prompt hash covers it.
4. Add a test, parametrised over the trained lines, that fails when a code is rendered with an empty
   meaning. Mark it expected-to-fail until the meanings are delivered, and say so in the report.

**Done when.** With a filled meaning for one code in a scratch copy, the rendered prompt shows the
meaning; with it empty, it shows the name; the hash changes when the file changes.

---

#### P3. The fast format names its answer keys two ways

**What is wrong.** The fast system message teaches keys `r`, `v`, `p`. The request block explains
kinds with the words `raw` and `parsed` (copied from the client's schema).

**Re-check first.**

```
grep -n '`raw`\|`parsed`\|page_ref\|in parsed' testing/prompts/policy_homeowners.decl.prompt.txt testing/prompts/policy_homeowners.arrays.prompt.txt
```
Expected: 12 lines in the first file, 11 in the second.

**Investigate one thing first.** `AdditionalField` shows `page_ref: [integer]`. Read
`common/canonical.py` (`to_compact_answer`, `COMPACT_KEYS`) and find out whether a compact answer
keeps the key `page_ref` inside an additional-field entry. If it does, the prompt is right there and
only needs a clear sentence saying so. Report what you find.

**Change.** In `common/prompts.py` (`_CompactListing`), translate the long names in every meaning
and kind line of a fast-layout prompt: `` `raw` `` to `` `r` ``, `` `parsed` `` to `` `v` ``, and the
bare phrase "in parsed" to "in `v`". Do not touch the client's schema. Bump `FAST_LAYOUT_VERSION`.

**New test.** No fast-layout prompt contains `` `raw` `` or `` `parsed` ``; `page_ref` appears only
where the answer really carries that key.

---

#### P4. The image-only prompt contradicts itself

**What is wrong.** It says "You are given page images and no OCR text", then "Each page is given as
its image followed immediately by that page's own text".

**Re-check first.**

```
grep -n "no OCR text\|own text" testing/prompts/policy_homeowners.image_only.prompt.txt   # lines 8 and 13
sed -n 24,40p prompts/fast/system.jinja
sed -n 48,64p prompts/system_prompt_template.jinja
```

**Change.** Move the sentence inside the mode switch. With OCR: keep it. Image-only: "Each page is
given as its image followed by its page marker, `<page N of M>`." Keep the sentence about skipped
numbers in both.

**DECISION.** The same sentence is in the standard template, which also renders ACORD and Loss Run
prompts. Those are frozen by `tests/test_old_style_prompts_frozen.py`. Options: fix the fast template
now and the standard one later with new fingerprints, or fix both now. Ask.

---

#### P5. Field descriptions quote printed labels

**What is wrong.** The template header forbids quoting "any surface label a document might use"
(`prompts/system_prompt_template.jinja:15-20`). Descriptions, which are most of the prompt, do quote
them: 42 of 486 descriptions in the four trained lines, including a carrier's own wording
(`'Navigators Pro - Claims Department'`). The tests exempt whatever the schema says
(`tests/test_schema_contract.py:242`).

**Re-check first.** Write a small script that walks the model view of `gl`, `bopgl`, `boppr`, `wc`
and prints every description containing a quoted capitalised phrase. Show the count and the list.

**DECISION.** Put both options to the user:
- (a) keep the rule: rewrite those descriptions by role in `configs/model_view.yaml`, and extend the
  test to fail on a quoted printed phrase in any description the model sees;
- (b) relax the rule: change the header to say that short examples in descriptions are allowed, and
  forbid only carrier names.
Do not rewrite 42 descriptions without the choice. Either way, remove carrier names.

---

### Phase 4 (no behaviour change; prove it)

Guard rails for both packages: before you start, save `prompt_hash()`, the window plan id
(`policy_windows.window_plan_id`), and the full test result. After every step, all three must be
identical. Work in small steps; each step is one diff.

#### A1. Runtime code imports build-time code

**Re-check first.**

```
grep -rn "from data_pipeline\|from training\|from evaluation\|from testing\|from scripts\|from orchestration" --include=*.py serving inference_core common calibration azure_service
grep -n "from serving" data_pipeline/dataset_builder/policy_windows.py calibration/post_text.py
```

**The target.** Arrows mean "imports". Nothing imports upward.

```mermaid
flowchart TB
  E["Entry points: azure_service, testing routine, evaluation gate"] --> X["extraction/ : route, plan, prompt, generate, merge, ground, score, validate"]
  X --> C["contracts/ : schemas, prompt pack, window plan, label rules, token maths"]
  X --> D["adapters/ : model client, OCR client, Blob store"]
  B["Build time only, never in the production image: data_pipeline, training, evaluation, orchestration"] -.-> X
  B -.-> C
```

**Change, in this order.**
1. Create `contracts/` (or a name the user prefers: ask). It may import only the standard library
   and `common`.
2. Move, one at a time, keeping a re-export at the old path so callers keep working:
   - the window planner functions serving uses (`plan_windows`, `pages_to_read`, `window_plan_id`)
     and the `_halves`/`_Planned` pair that the planner takes back from `serving.pipeline`;
   - the label-rule helpers serving uses (`apply_label_rules`, `split_form_edition`, `edition_mm_yy`,
     and the private `_envelopes`, `_pages`, `_SYSTEM`), made public;
   - the row-identity helpers (`ROW_IDENTIFIERS`, `_infer_key_fields`);
   - `_overall_confidence`, to wherever both `calibration` and `serving` may import it.
3. Add `tests/test_layering.py`: parse imports with `ast` (no new dependency) and fail when
   `common`, `contracts`, `inference_core`, `calibration`, `serving` or `azure_service` imports from
   `data_pipeline`, `training`, `evaluation`, `orchestration`, `testing`, `scripts` or `pilot`.
   Start with an explicit allow-list of today's violations and remove entries as you fix them. The
   list may only shrink.
4. When the list is empty for the worker's path, propose removing the unneeded `COPY` lines from
   `azure_service/Dockerfile`. Propose; do not remove without a yes.

#### A2. The core is one function

`serving.pipeline.extract` is 455 lines with 17 parameters (lines 1772-2226).

**Change.** Split it into stages that already exist as comment blocks in the function: route,
resolve line and release, read (windows or one call), conventions and printed values, confidence,
completeness, envelope and full text, validation, every-key output. Each stage becomes a function
with a typed input and output in its own module. Replace the keyword arguments with one settings
object (suggested `ReadSettings`) built once per entry point; the worker, the test routine and the
gate each load a named profile instead of passing flags.

Do this only after A1, and only with the parity guard rails above. The public function `extract`
keeps its name and signature until every caller has moved.

---

### Phase 5 (dormant today)

#### P6. "null" means two things in the standard template
`prompts/system_prompt_template.jinja` line 82 says "wherever these instructions say to output null,
omit the field", and lines 112 and 115 say an unreadable date or unsupported enum is null. The
schema keeps such a value with `parsed` null. The fast template says this correctly (`prompts/fast/system.jinja`
lines 77, 80). Fix the standard wording before the standard profile is used again for canonical
policies: a field not stated is left out; a value printed but not parseable keeps `raw` with
`parsed` null.

#### P8. The classifier prompt and its input disagree
The prompt says "Decide from the whole document" (`prompts/doc_type_classifier_prompt.jinja` lines
28, 47); the classifier gets two pages (`serving/doc_type_classifier.py:283`). The document-type
confidence is read from the model's own answer (line 200), while the same file says of the line's
confidence "never a number the model writes about itself" (line 76). Before `routing.detect_lob` is
switched on: (1) make the prompt say what it is given; (2) take the type's confidence from token
log-probabilities; (3) count the prompt's tokens against the 4,096 cap in
`configs/shared/sequence.yaml`; (4) run `scripts/measure_lob_detection.py` and report the result.

#### R7. Two entry points treat a schema-invalid answer differently
`serving/pipeline.py` lines 18-19 say a schema-invalid answer is an error. `serving/vllm_entrypoint.py:796`
uses the default (`strict_schema=True`); `serving/fields_first.py:322` passes `False`, so the Azure
worker serves the answer flagged `schema:invalid`. **DECISION:** ask the user which behaviour
production should have. Then make it one named setting in `configs/inference/vllm_serving.yaml`,
read by both, and correct the docstring.

---

## 4. Solution architecture work packages (S1 to S10)

These are recommendations, not proven defects. Each rests on a fact in the repository, cited with
it. Most need a decision from the user before any code. For those, Claude Code's job is to gather
the facts, lay out the options in plain words, and stop.

```mermaid
flowchart LR
  subgraph AZ["Azure: owns the documents, jobs and results"]
    API["API: key and upload"] --> Q["Job queue: retry, dead letter (S5)"] --> W["Workers: stateless, many (S2)"]
    API --> BL["Blob store: PDF, job, result"]
    W --> PIN["Release pins: one checked set (S1)"]
    W --> TEL["Telemetry: stage times, flags (S4)"]
  end
  subgraph RP["RunPod: model servers"]
    V["vLLM: base + LoRA adapter"]
    M["MinerU API: one pinned version"]
    SQ["Server-side queue: GPU turns live here (S2)"]
  end
  W -->|"HTTPS, short-lived read-only page links (S9)"| RP
  AZ --> FB["Feedback loop (S7): reviewed corrections become gold labels, the frozen real set grows towards 150"]
```

| # | Recommendation | Needs a decision first? | Code change? |
| --- | --- | --- | --- |
| S1 | One set of release pins, written into every result | No | Yes, small |
| S2 | Stateless workers; GPU turn-taking at the servers | Yes | After the decision |
| S3 | A latency budget per stage, agreed and reported | Yes (the target) | Yes, reporting |
| S4 | Telemetry that leaves the process | Yes (the backend) | Yes |
| S5 | Failure handling rehearsed before go-live | No | Tests and a runbook |
| S6 | Rollback as a pair: image plus adapter | No | Yes, small |
| S7 | Grow the real frozen set before more tuning | Yes (counts per line) | A report only |
| S8 | A published API contract | No | Yes, small |
| S9 | One recorded decision on where documents may travel | Yes | A checklist |
| S10 | A decision log | Yes (backfill or not) | Files only |

#### S1. One set of release pins, written into every result

**The fact.** The worker checks the prompt hash and the window plan at start
(`azure_service/runtime.py:178-179`). A served result names its model and release
(`azure_service/worker.py:446-455`), but not the prompt hash, the schema version or the OCR version.
To learn those, a reader must resolve the release through the registry.

**Re-check first.** `sed -n 446,455p azure_service/worker.py; sed -n 160,180p azure_service/runtime.py`

**Change.** Add one `pins` block to the result and to the job's status record: base model id and
revision, release id, `prompt_hash()`, window plan id, format profile, OCR version and tier, the
line's schema version, and where the calibration came from. Build it once at worker start, from the
values the start-up checks already read. No prompt changes.

**Done when.** A test asserts every key is present and non-empty in a result produced with the
in-memory stand-ins.

#### S2. Stateless workers; GPU turn-taking at the servers

**The fact.** Whose turn the GPU is, the model's or MinerU's, is held in an in-process lock
(`serving/fields_first.py:74-79`, `GpuTurns`). That is why the README says "One worker per GPU"
(`README.md:716`). A second worker on the same GPU would not see the first one's lock.

**DECISION.** Write a one-page options note, with the facts above, and stop:
- (a) separate GPUs for the model and for OCR, so no turn-taking is needed;
- (b) a small queue in front of each server, so the servers own the order and workers scale freely;
- (c) keep one worker per GPU, and write the limit into the deployment guide.
No code until the user chooses.

#### S3. A latency budget per stage

**The fact.** The stated target is a 200-page scan's fields in 2 minutes (`README.md:108`). The last
measurement recorded in the code is a 224-page document's fields in 400 s, 367 s of it in the model
(`testing/write_speed_probe.py:3`, dated 2026-11-13). The README says "No latency SLA is agreed"
(line 877). Not checked: whether later speed fixes changed that figure.

**DECISION.** Ask the user for the target per page-count band (for example up to 20, 21 to 100, over
100 pages).

**Change (after the answer).** Make `testing/latency_check.py` and the shadow report print each
stage (render, model, verification, full text) beside its budget, and mark the ones over. Do not
gate on it until the user says so.

#### S4. Telemetry that leaves the process

**The fact.** Stage timings and window statistics are computed for every job. No metrics or tracing
library is imported in `azure_service/` or `serving/`
(`grep -rn "opentelemetry\|appinsights\|prometheus\|statsd" azure_service serving` prints nothing).

**DECISION.** Ask which backend the team uses (Azure Monitor, Application Insights, OpenTelemetry,
or logs only for now).

**Change.** Add a small telemetry interface with a do-nothing default, so tests stay offline. Emit
five numbers per job: seconds per stage, queue age, windows failed, values removed as not printed,
and guards that could not run (see R4). Never emit document content, names or values: the
repository's rule is no PII in logs.

#### S5. Failure handling rehearsed before go-live

**The fact.** A job is failed after 3 deliveries (`azure_service/settings.py:198-199`). The service
is "Not yet run against real Azure" (`README.md:717`).

**Change.** With the in-memory stand-ins, add three tests and write down, in a new
`azure_service/RUNBOOK.md`, what the caller sees in each case:
1. the model server stops answering in the middle of a job;
2. the worker stops between the fields and the full text;
3. a PDF that fails on every delivery.
If a test for a case already exists, name it in the runbook instead of adding one. Add a way to list
the jobs that were given up.

#### S6. Rollback as a pair: image plus adapter

**The fact.** The README's rollback line says: serve v2 again, and "Run it from v2's code"
(`README.md:120`). So a rollback needs the right code as well as the right adapter.

**Re-check first.** Read `registry_utils/releases.py` and report what a release bundle records today.

**Change.** Record the git commit and, once images are built, the container image digest in the
release bundle. Make the rollback command print the pair it expects and refuse a mismatch.

#### S7. Grow the real frozen set before more tuning

**The fact.** The production tier needs at least 150 real policies (`README.md:102-104`). Cycle 2's
final test had 9 real policies, 1 to 4 per line (Cycle 2 training report, sections 5 and 8). The
per-line numbers are indicative only.

**Change.** A report, no code: with `scripts/show_eval_set.py`, count the real frozen policies per
line today and print them beside the 150 target. **DECISION:** ask the user for a target count per
line and for who reviews. `SPEC_11` and `SPEC_14` describe the correction loop; they were not read
in the review, so read them before proposing anything.

#### S8. A published API contract

**The fact.** The API is described in README prose (section "Production on Azure").

**Change.** Export the OpenAPI document from the FastAPI app in `azure_service/api.py`, commit it
beside the code, and add a test that fails when the committed file and the app disagree. Put the
result's schema version in the result (it comes with S1).

#### S9. One recorded decision on where documents may travel

**The fact.** Page images leave Azure for the RunPod servers. The README lists three conditions that
code cannot enforce: the two regions near each other, a data processing agreement that covers
insurance documents, and the model server's request logging left off.

**DECISION.** Two options to put to the user: keep two clouds, with those three conditions as a
written start-up checklist that a person signs; or serve the model inside Azure. Record the choice
and the reason (see S10). List which conditions the code already enforces (HTTPS only, links that
expire) and which it cannot.

#### S10. A decision log

**The fact.** Decisions live as dated comments in code and specs ("decision 2026-10-19"). No
decisions folder exists.

**Change.** Create `Documentation/decisions/` with a one-page template: the decision, the date, who
decided, the options that were refused, and what would reopen it. Count the dated decisions the
repository cites today and show the list. **DECISION:** ask whether to backfill all of them or only
the ones still in force.

---

## 5. Report format for every work package

Use this shape, in simple words (the repository's `CLAUDE.md` asks for it):

```
What was wrong:        one or two plain sentences.
Proof it was there:    command + output, or file:line.
What I changed:        files and a one-line reason each.
How I checked it:      the test or command, what it ran on, and its result.
What I did not run:    say it plainly.
Does a served prompt change?   yes/no. If yes: old and new PROMPT_TEMPLATE_VERSION and prompt_hash.
Needs your decision:   the open choices, as options.
```

## 6. Kick-off prompt to paste (edit the work package name)

```
Read CLAUDE.md, then EXTRACTION_FIX_INSTRUCTIONS.md (wherever it was saved) sections 1 and 2.
Do work package R4 only. First run its "Re-check first" commands and show me the output.
If the flaw is no longer there, stop and tell me. Do not commit or push.
When you finish, report in the format of section 5.
```
