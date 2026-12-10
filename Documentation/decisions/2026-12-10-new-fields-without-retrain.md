# New canonical fields from the prompt — pursued only with zero accuracy loss

- **Date:** 2026-12-10
- **Decided by:** the user. Requirement: add a field to the canonical schema and have the model
  extract it into the right key from the system-prompt schema, ideally **without a dedicated retrain
  for that field**. Hard constraint: **known-field accuracy must stay > 95% — at any cost. Any step
  that lowers accuracy is skipped.**
- **Where it is written:** this file; the Step 0 experiment in `Documentation/POD_SESSION_CHECKLIST_cycle3.md`
  §7; the schema-in-prompt design (`common/aliases.py` glosses, arch §0c); the cold-start prompt-hash
  guard (`serving/vllm_entrypoint.py`); the training config (`configs/training/unified.yaml`).

## The decision

Pursue the capability in ordered steps, **cheapest and safest first**, with a measured gate at each.
The governing rule overrides everything below: **no step is adopted if it lowers accuracy on the
trained schema, measured against the v4 gate. If it costs any accuracy, skip it.**

Each step is tagged by its accuracy risk.

**Step 0 — Measure what v4 already does. [ACCURACY-SAFE: read-only, changes no model.]**
Add one clearly-described new field, run the existing v4 adapter offline on documents that print its
value, and measure how often v4 places it in the new key. v4 never trained on it, so any success is
pure prompt-following. If v4 already does this well, most of the steps below are unnecessary. This is
a probe of v4's behaviour — it does not retrain or change the served model, so it carries no accuracy
risk. Runbook: pod checklist §7.

**Step 1 — Harden gloss quality. [ACCURACY-SAFE for the trained model; lands with the next cycle.]**
A new field's description is its only extraction rule, so require every field to carry a clear,
self-contained gloss and block empty/placeholder descriptions. This does not change the trained model
(a gloss edit only takes effect when a cycle is built on it), so it cannot lower current accuracy.

**Step 2 — Schema-dropout training. [ACCURACY-GATED: pilot, adopt ONLY if proven zero regression.]**
On each training sample, randomly drop ~15% of the *optional* keys from both the prompt schema and the
target JSON; hold ~5 fields out of training entirely as the generalization test. Keep identity/required
fields always present. **No key shuffling** — it fights the pipeline's fixed prompt fingerprint and
parity tests. Hooks: prompt rendering (`common/prompts` `resolved_schema`), the target builder
(`inference_core/input_builder.build_training_row`), scoring (ignore held-out keys), and the corpus
manifest (record the dropout regime like `modality_mix`).
**Gate (both required):** held-out-field recall rises, AND known-field accuracy does not fall versus
the v4 gate. **If known-field accuracy drops at all, this step is skipped** — the accuracy constraint
wins over the no-retrain convenience.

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
