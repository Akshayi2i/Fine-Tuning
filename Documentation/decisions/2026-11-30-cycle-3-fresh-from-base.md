# Cycle 3 trains fresh from the base

- **Date:** 2026-11-30
- **Decided by:** the user
- **Where it is written:** Documentation/Review Docs/Extraction routine review - response and plan (23 Nov 2026).docx (§4, Phase 3) and this entry

## The decision

Cycle 3 trains a fresh adapter on the base model (Qwen3-VL-8B) with `--fresh`, not continued from
v4's adapter. It is the fresh path the incremental-training decision already allows for the case
where the parent cannot be continued (see 2026-10-23-incremental-training.md).

## Why

1. The prompt changed. v4 was trained on prompt version 7.2.0; the code now runs 8.1.0 (the P1-P5
   fixes for cycle 3). v4's adapter is refused by the new prompt hash and cannot be served from the
   new code, so it cannot be continued under the new input format either.
2. Cycle 3 is a re-labelled, rebuilt corpus (labelling rules R1-R11, one-insured-one-split), not
   documents added to the same data — and continuing the promoted adapter is only for the latter.
3. The corpus is rebuilt regardless, so the prompt fixes ride along at no extra training cost.

## Options refused

Continue from v4's promoted adapter (incremental: new documents each epoch plus a rehearsal sample
of the old). Refused because the prompt and the labelling both changed, so v4's weights were tuned
to an input and a label convention cycle 3 no longer uses.

## What would reopen it

A later cycle that only adds more real policies on the same prompt version and the same labelling
rules — there, continuing the promoted adapter is the cheaper, intended path.
