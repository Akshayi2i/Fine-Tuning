# Schema-perturbation training (Step 2 design)

- **Date:** 2026-12-10
- **Status:** design only. Nothing here is built. It is gated by the decision record
  [`Documentation/decisions/2026-12-10-new-fields-without-retrain.md`](../decisions/2026-12-10-new-fields-without-retrain.md):
  it is adopted **only** if it is proven to lower no known-field accuracy on a generalization test, and
  it runs **after** Step 0 (the read-only rename probe, pod checklist §7) tells us how much
  schema-following v4 already has. If Step 0 shows v4 already follows renamed keys, most of this is
  unnecessary.
- **Objective it serves:** *train the model to be schema-following, not schema-memorizing* — read the
  canonical schema from the system prompt and map the document onto whatever keys it defines, so a
  renamed, moved, added, removed, or restructured key is handled by reading the prompt.

## In plain words

Today every training example shows the model the **same** schema. So the model can succeed by learning
"this document → these fixed keys" — memorizing the schema rather than reading it. If we instead show a
**slightly different schema on each example** — a key renamed here, an optional field dropped there, a
section reordered — and make the answer we train against match that changed schema exactly, then the
only way for the model to score well is to actually *read the schema in the prompt and follow it*. That
is the behaviour we want.

Three rules keep this safe:

1. **The answer always matches the shown schema.** Prompt schema and target JSON are perturbed from one
   shared recipe, so they can never disagree.
2. **Serving is never perturbed.** Perturbation is a training-only switch, off by default. At inference
   the model always sees the real canonical schema.
3. **We hold some changes out of training entirely** and test on them. That held-out set is the
   generalization test the > 95% bar is measured on. Known-field accuracy on that same test must not
   drop, or the whole step is skipped.

## The one idea, precisely

Inject the perturbation at a **single seam** so every prompt path inherits it and the target is
transformed from the same recipe.

### Single seam: `resolved_schema`

Every prompt surface funnels through `common.schemas.resolved_schema(doc_type, acord_form, lob,
sections)`:

- standard layout — [`render_system_prompt`](../../common/prompts.py) (common/prompts.py:214) calls
  [`schema_json_for_prompt`](../../common/prompts.py) (:121) **and**
  [`output_shape_for_prompt`](../../common/prompts.py) (:165), each resolving the schema;
- fast layout — `render_group_block` (common/prompts.py:349) and `compact_fields_for_prompt` (:406),
  also from `resolved_schema`.

So the recommended seam is: add an optional `perturbation=None` argument to `resolved_schema`. When
present, it returns the perturbed schema view; when absent (serving, eval, validation, every current
caller), it returns exactly today's schema — byte-for-byte. One leaf function, every renderer inherits
it, no renderer needs its own branch.

The per-row perturbation recipe is computed once (see below) and threaded from `build_training_row`
down through `build_messages` → `render_system_prompt` → the two helpers → `resolved_schema`, as an
explicit parameter (default `None`). Explicit threading, not a hidden global, matches this codebase's
single-source-of-truth style and keeps the parity tests meaningful.

> **Alternative considered:** a `contextvar` set around the row render, to avoid adding the parameter at
> each layer. Rejected as the default because it hides state the parity tests are meant to see. Keep it
> only as a fallback if the threading proves too invasive — and if used, a test must prove serving never
> sets it.

### The recipe object

A new module — proposed `data_pipeline/dataset_builder/schema_perturb.py` — owns the whole transform.
Given `(resolved_schema_result, golden_json, seed, config, held_out_set)` it returns:

```
SchemaPerturbation(
    rename_map:    {canonical_key -> shown_key},   # (b) rename / move
    dropped_keys:  {canonical_key, ...},           # (a) drop optional
    order:         [shown_key, ...],               # (c) reorder
    nest_ops:      [...],                           # (d) structural (wrap/flatten a sub-object)
    seed:          int,
)
```

- The **schema render** applies the recipe to `resolved_schema`'s output (rename, drop, reorder, nest).
- The **target transform** in `build_training_row` applies the *same* recipe to `golden_json` — a value
  under `policy_number` moves to the shown key, a dropped key's value is removed, nested values are
  wrapped/flattened to match. One recipe drives both, so they always agree.

## The four change types and their guards

Driven by the user's locked scope (add / rename-move / remove-reorder / nested / "and more"):

| Type | Operation | Guard |
|---|---|---|
| (a) Add / drop optional | Drop ~15% of *optional* keys from schema **and** target per row | Identity/required fields never dropped |
| (b) Rename / move | Remap some keys to an equivalent name/location, gloss carried over | Required-field keys never renamed (protect accuracy on what matters most) |
| (c) Remove / reorder | Reorder the shown keys; remove a subset | Removed keys removed from target too, so "don't emit removed keys" is trained |
| (d) Nested / structural | Wrap a flat group into a sub-object, or flatten one | Only on groups that already have a nested analogue in the schema; never on coverage/array rows that scoring depends on |

**Always protected (never perturbed):** identity and required fields — `policy_number`, named insured,
policy dates, and the per-line required set (`required_fields(...)`, common/prompts.py:265). These are
the fields the > 95% bar protects; perturbing them would trade the thing we are trying to keep.

**Rates** live in config (below), start conservative, and are tuned inside the pilot against the gate —
not guessed.

## The held-out generalization test

Some perturbations are **never shown in training** and appear only in the test:

- A fixed set of **held-out rename targets** — e.g. the fields Step 0 probes (`naic_code`,
  `producer_code`, `web_address`) are renamed *only* in the test, never in training.
- One or two **optional fields** never perturbed in training, perturbed in the test.
- The test documents are from **held-out carriers/templates** (the pipeline already tracks
  `held_out_carrier_match`, IMPL-02) so layout generalization and schema generalization are measured
  together.

This held-out set **is** the generalization surface from the decision record. A memorizing model scores
low on it; a schema-following model scores high. Known-line new-layout + schema-change targets aim for
> 95%; genuinely new lines/doc-types are reported directionally, not promised at 95% (honest limit from
the decision record).

## Scoring changes

Scorer: [`evaluation/metrics/field_accuracy.py`](../../evaluation/metrics/field_accuracy.py), driven by
`evaluation/run_eval.py` and gated in `evaluation/gating.py`.

- For a perturbed row, score the answer against the **perturbed** target keys (the recipe is recorded
  per row, so the scorer knows the shown-key names).
- Add a **follow-rate** metric for held-out renames: did the value land under the new key name? (This is
  the direct measure of schema-following — the same measure Step 0 produces for v4.)
- Report **known-field accuracy on the generalization test** separately. This is the number the gate
  reads.

## Config and manifest

- **Config** — add a default-off block to `configs/training/unified.yaml`, e.g.:

  ```yaml
  schema_perturbation:
    enabled: false          # off until the pilot; serving/eval never read it
    drop_optional_rate: 0.15
    rename_rate: 0.10
    reorder: true
    nest_rate: 0.05
    held_out_fields: [naic_code, producer_code, web_address]
    seed: 20261210
  ```

  Tuned within the pilot alongside epochs/rank (existing sweeps
  `configs/sweeps/phase2_epochs.yaml`, `phase3_rank.yaml`).

- **Manifest** — record the regime like `modality_mix` is recorded today
  (`data_pipeline/dataset_builder/corpus_manifest.py`; the per-epoch seeded draw pattern already exists
  in `sample_modes.py`). A run trained on one perturbation regime must refuse a corpus drawn with
  another, exactly as the modality mix does (IMPL-00 §, `modality_mix_target`).

## Files this touches (build list, when adopted)

1. `data_pipeline/dataset_builder/schema_perturb.py` — **new**; owns the recipe + schema transform +
   target transform. Fully unit-testable with no model.
2. `common/schemas.py` — `resolved_schema(..., perturbation=None)`; `None` ⇒ unchanged output.
3. `common/prompts.py` — thread `perturbation` through `render_system_prompt`, `schema_json_for_prompt`,
   `output_shape_for_prompt`, `render_group_block`, `compact_fields_for_prompt`.
4. `inference_core/input_builder.py` — `build_training_row` computes the recipe (seeded per row) and
   applies the target transform to `golden_json`; passes the recipe into `build_messages`.
5. `evaluation/metrics/field_accuracy.py` + `run_eval.py` — score against the perturbed keys; add the
   follow-rate metric.
6. `data_pipeline/dataset_builder/corpus_manifest.py` — record the perturbation regime + seed.
7. `configs/training/unified.yaml` — the default-off block.
8. Tests — the parity byte-identity test (below), recipe unit tests, scorer tests.

## Risks to verify BEFORE the pilot (not assumed away)

1. **Parity.** The single-assembly-path tests (`check_resolution_parity` in build_messages,
   common/prompts.py; `tests/test_inference_core.py`, `tests/test_package_training_rows.py`) must still
   pass. The design keeps serving/eval on `perturbation=None`, so they should be byte-identical — but
   that is a claim to **prove** with a new test: *for every current caller, output with no perturbation
   equals today's output byte-for-byte.*
2. **Prompt fingerprint.** `prompt_hash` (common/prompts.py:828) hashes prompt **files + template text +
   `python_prompt_text()`**, not the per-request schema. A runtime parameter that defaults to `None`
   must not change `python_prompt_text()` output — verify the hash is unchanged after the code lands
   with perturbation off. The serving cold-start guard (`serving/vllm_entrypoint.py:498/517`) is
   therefore **not** touched by training perturbation; it only matters later when we want to *serve* a
   genuinely changed canonical schema (that is Step 5, separate).
3. **Fast layout.** Cycle-3 trains under the fast format profile for policy windows. The perturbation
   must reach the fast-layout renderers too (`render_group_block`, `compact_fields_for_prompt`) — the
   single `resolved_schema` seam covers this, but it must be tested on a fast-layout row, not only a
   standard one.
4. **Target transform correctness.** The recipe applied to `golden_json` must produce a valid document
   under the perturbed schema (nested moves especially). Unit-test the transform against the real golds
   before any training run.
5. **Coverage/array rows.** Structural perturbation must never touch coverage tables or other array rows
   the scorer and the client contract depend on. Restrict (d) to groups with a safe nested analogue.

## Rollout order (gated)

1. **Step 0 first** — the read-only rename probe (pod checklist §7). Measures v4's existing follow rate.
   If high, stop here.
2. **Build the recipe module + the parity/fingerprint tests** — no training; prove rules 1–2 above.
3. **Pilot on one or two lines** with perturbation on, conservative rates, held-out set fixed.
4. **Gate** (decision record): on the generalization test, follow-rate on held-out changes rises **AND**
   known-field accuracy does not fall vs the v4 gate. If accuracy drops at all → **skip**, fall back to
   normal retrain for new fields.
5. **Only if the gate passes** — widen to all lines; later, Step 5 relaxes the serving guard for
   additive optional fields.

## What is verified vs assumed

- **Verified now (file:line):** single prompt entrypoint and that it renders both schema and output
  shape (common/prompts.py:214, 268, 277); both from `resolved_schema` (:137, :189); shared build path
  (inference_core/input_builder.py:347, 366–368); `prompt_hash` hashes files/template not per-request
  schema (common/prompts.py:828–852); serving guard location (serving/vllm_entrypoint.py:498, 517);
  existing schema-subset precedent `model_view`/`_drop_fields` (common/model_view.py:232, 343);
  scorer and gate files (evaluation/metrics/field_accuracy.py, evaluation/gating.py); manifest + mix
  precedent (data_pipeline/dataset_builder/corpus_manifest.py, sample_modes.py, common.constants).
- **Assumed, to prove during build:** the five risks above — parity byte-identity, hash unchanged with
  perturbation off, fast-layout coverage, target-transform correctness, array-row safety.
