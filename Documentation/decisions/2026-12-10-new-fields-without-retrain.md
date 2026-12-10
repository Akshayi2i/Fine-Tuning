# New canonical fields from the prompt — pursued only with zero accuracy loss

- **Date:** 2026-12-10
- **Decided by:** the user. Requirement: add a field to the canonical schema and have the model
  extract it into the right key from the system-prompt schema, ideally **without a dedicated retrain
  for that field**. Hard constraint: **known-field accuracy must stay > 95% — at any cost. Any step
  that lowers accuracy is skipped.**
- **Where it is written:** this file; the Step 0 experiment in `Documentation/POD_SESSION_CHECKLIST_cycle3.md`
  §7; the schema-in-prompt design (`common/aliases.py` glosses, arch §0c); the cold-start prompt-hash
  guard (`serving/vllm_entrypoint.py`); the training config (`configs/training/unified.yaml`).

## Objective (user, 2026-12-10)

**Train the model to be schema-following, not schema-memorizing.** The model should read the canonical
schema from the system prompt and map the document onto *whatever* keys that schema defines — so a key
that is renamed, moved, or newly added is handled by *reading the prompt*, not by reproducing a fixed
set of keys memorized in training. Step 2 (schema perturbation) is the training mechanism for this. The
objective is pursued **only** within the accuracy rule below — a more schema-following model is not
worth one point of known-field accuracy.

## What "schema-following" must cover (locked by the user, 2026-12-10)

Three choices fix the scope and how it is judged:

1. **The target is measured on a generalization test, not the frozen test set.** The > 95% bar is
   scored on documents the model never trained on **and** on schema changes it never trained on. On
   that surface a memorizing model scores low, so "maximize accuracy" and "do not memorize" become the
   same objective instead of competing ones. This replaces "score the fixed schema on the fixed set" as
   the acceptance surface for every gated step below.

2. **The schema changes to follow are broad:** add new optional fields, rename / move keys, remove /
   reorder keys, nested / structural changes — and more as real documents demand. Step 2 must therefore
   train renames and moves, not only optional-key dropout. The earlier "no key shuffling" caution was a
   design worry about the pipeline's fixed prompt fingerprint; it is **superseded** by this requirement.
   The fingerprint / parity impact of per-sample schema perturbation is now something to **verify in the
   Step 2 design before the pilot**, not to assume away.

3. **New documents span both** unseen layouts of **known lines** and genuinely **new lines / document
   types.** Honest limit on the number: 95% on the generalization test is a realistic target for *known
   lines* (new carriers/layouts + schema changes). A **new line or document type with zero training
   data is extrapolation** — schema-following training does not guarantee 95% there. So the target is
   **95% on the generalization test for known lines; new lines/types are tracked directionally and are
   not promised at 95% until they have training data** (the always-safe fallback covers them: add the
   line's data in a normal cycle).

## Phasing: cycle 3 now, schema-following next cycle (agreed with the user, 2026-12-10)

Schema-following is **not** built into cycle 3. Agreed sequence:

1. **Cycle 3 — current approach.** Train the cycle-3 model (v5) fresh from base on the fixed schema for
   the ≥ 95% accuracy target. This also builds template / layout generalization (many carriers,
   held-out-carrier scoring). No perturbation, no new code, no accuracy risk.
2. **Step 0 in the cycle-3 pod session.** Run the read-only rename probe on v5 (pod checklist §7) to
   measure how strongly v5 follows vs memorizes the schema keys. Read-only; shapes the next cycle.
3. **Build the Step 2 code meanwhile** (laptop, no GPU), so the switch is ready and proven (parity +
   fingerprint + fast-layout + transform + array safety) before the next cycle's corpus build.
4. **Next cycle — changed approach.** Build the corpus with schema-perturbation on and train for
   schema-following. **Base = v5 (incremental: continue the promoted adapter), with fresh-from-base
   kept as the fallback.** Starting from v5 preserves its known-schema accuracy (protective for the
   ≥ 95% rule); the risk is that v5's fixed-key prior from cycle 3 is harder to loosen than learning
   following cleanly from base — Step 0 measures that prior, and the gate decides. **The gate governs
   the base choice:** adopt whichever base gives follow-rate up AND known-field accuracy no lower than
   v5's.
5. **Interim new fields** (before the next cycle) are handled by the always-safe fallback (a normal
   retrain) or the Step 4 few-shot bridge — deferring loses no capability.

Why this phasing: cycle 3 ships safely for the accuracy target with no risk from unproven perturbation;
schema-following is built and proven under the gate without pressure on a paid run; the same 629
documents and golds are reused (no re-labeling).

## The decision

Pursue the capability in ordered steps, **cheapest and safest first**, with a measured gate at each.
The governing rule overrides everything below: **no step is adopted if it lowers accuracy on the
trained schema, measured against the v4 gate. If it costs any accuracy, skip it.**

Each step is tagged by its accuracy risk.

**Step 0 — Measure whether v4 is already schema-following. [ACCURACY-SAFE: read-only, changes no model.]**
Primary test: take fields v4 extracts reliably (`naic_code`, `producer_code`, `web_address` — all
objective and populated in many golds), **rename** each key in the probe schema (e.g. `naic_code` ->
`carrier_naic_identifier`) with an equivalent gloss, run v4 offline, and measure how often the value
lands under the new key name. Value under the new key = schema-following; empty/absent = memorizing.
The gold's existing value is the answer key (free). Optional secondary test: a genuinely new, printed,
unmodelled field. If v4 already follows the renamed keys well, most steps below are unnecessary. This
probes v4's behaviour only — it does not retrain or change the served model, so no accuracy risk.
Runbook: pod checklist §7.

**Step 1 — Harden gloss quality. [ACCURACY-SAFE for the trained model; lands with the next cycle.]**
A new field's description is its only extraction rule, so require every field to carry a clear,
self-contained gloss and block empty/placeholder descriptions. This does not change the trained model
(a gloss edit only takes effect when a cycle is built on it), so it cannot lower current accuracy.

**Step 2 — Schema-perturbation training. [ACCURACY-GATED: pilot, adopt ONLY if proven zero regression.]**
On each training sample, perturb the schema while keeping the prompt schema and the target JSON in exact
agreement, covering every change type the user requires: (a) drop ~15% of the *optional* keys; (b)
rename / move some keys to an equivalent name or location; (c) remove or reorder keys; (d) vary nested
structures (sub-objects / arrays). Keep identity / required fields present and correct. Hold a set of
perturbations out of training entirely — renamed keys and one or two optional fields the model never
sees perturbed — as the generalization test. Hooks: prompt rendering (`common/prompts`
`resolved_schema`), the target builder (`inference_core/input_builder.build_training_row`), scoring
(score against the perturbed schema, ignore truly-dropped keys), and the corpus manifest (record the
perturbation regime like `modality_mix`). **Verify first, do not assume:** all perturbation must flow
through the single build/eval/serve assembly path so the parity tests still hold; the serving cold-start
fingerprint guard is a separate check relaxed only in Step 5. Confirm the parity/fingerprint impact
before the pilot runs.
**Gate (both required), measured on the generalization test:** on held-out carriers/templates AND
held-out schema changes (renamed / added / removed keys the model never trained on), (1) the model
follows the changed schema — values land under the renamed/new key, removed keys are not emitted — AND
(2) known-field accuracy on that same generalization test does not fall versus the v4 gate. **If
known-field accuracy drops at all, this step is skipped** — the accuracy constraint wins over the
no-retrain convenience.
Detailed design (hooks, recipe, held-out set, scoring, parity/fingerprint risks, rollout):
[`Documentation/designs/2026-12-10-schema-perturbation-training.md`](../designs/2026-12-10-schema-perturbation-training.md).

**Step 3 — Fine-tuning strength. [epochs/rank MEASURED; general-QA mix SKIP-unless-proven.]**
Current baseline is 3 epochs / LoRA rank 64 (`configs/training/unified.yaml`), with sweep machinery
(`configs/sweeps/phase2_epochs.yaml`, `phase3_rank.yaml`). Tune within the Step 2 pilot against the same
gate. The suggested 5–10% general-document-QA mix risks diluting domain accuracy and is **not adopted
unless a measurement proves it does not lower known-field accuracy.**

**Step 4 — Few-shot bridge. [ACCURACY-SAFE for trained fields; optional stopgap.]**
For an urgent field before the next cycle, allow an optional in-context example in the prompt for that
one field — but first test that the adapter actually honours it (fine-tuned models often ignore
in-context examples). Changes the prompt fingerprint and costs page-budget tokens; a patch, not the
solution.

**Step 5 — Relax the cold-start guard. [ONLY after Step 2 is proven.]**
Today the pipeline refuses to serve a changed schema (`serving/vllm_entrypoint.py:517`) because the
degradation is silent. Once generalization is proven with no accuracy loss, allow *additive* optional
fields whose glosses pass the Step 1 check, while still refusing changes to trained fields.

## The always-safe fallback

If the measured steps do not deliver new-field capability without an accuracy cost, a new field is
added by a **normal retrain cycle** — which never lowers known-field accuracy — or bridged with
Step 4, rather than compromising accuracy. The requirement never overrides the > 95% constraint.

## Options refused

- Shipping schema dropout or a general-QA mix without a no-regression measurement — rejected; it
  violates the accuracy constraint.
- Relaxing the cold-start guard before Step 2 is proven — rejected for the same reason.

## What would reopen it

- Step 0 shows v4 already generalizes to a new field (then Steps 2–3 are unnecessary).
- A measured dropout pilot proving zero accuracy loss on the trained schema.
