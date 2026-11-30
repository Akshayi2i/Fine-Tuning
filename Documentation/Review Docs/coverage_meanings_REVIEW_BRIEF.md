# Coverage-code meanings — reviewer brief

**For:** a coverage/underwriting expert.
**From:** the Fideon fine-tuning team.
**Written:** 2026-11-30.
**Deadline:** before cycle 3's training corpus is built (these feed the model's prompt).

## What this is, in one paragraph

Our model reads a policy and, for every coverage it finds, picks a **code** (e.g. `GL_LIQUOR_LIABILITY`).
To help it choose, the prompt shows it a short description of each code. Today that description is **one
insurance carrier's printed wording**, which makes the model misread or copy wording when a different
carrier phrases the same coverage differently. We want to replace that with a **neutral, carrier-neutral
sentence saying what the coverage actually is**. We drafted those sentences; **you are the check.** We
must not ship insurance definitions written from general knowledge without an expert's sign-off.

## What you're reviewing

Eight files in this folder, one table each. Every row has the code, how it prints today (reference),
a **DRAFT meaning**, sometimes a **DRAFT tell_apart** (how to distinguish a look-alike code), and an
**`OK?`** column for you.

Please review **in this order** (most training data first = most impact):

| Order | File | Codes | Note |
| --- | --- | --- | --- |
| 1 | `coverage_meanings_DRAFT_gl.md` | 87 | general liability |
| 2 | `coverage_meanings_DRAFT_boppr.md` | 130 | BOP property |
| 3 | `coverage_meanings_DRAFT_wc.md` | 3 | workers' comp |
| 4 | `coverage_meanings_DRAFT_bopgl.md` | 127 | BOP general liability |
| 5 | `coverage_meanings_DRAFT_auto.md` | 13 | commercial auto |
| 6 | `coverage_meanings_DRAFT_shared.md` | 19 | codes several lines reuse |
| 7 | `coverage_meanings_DRAFT_dwelling_fire.md` | 17 | **see decision 1 below** |
| 8 | `coverage_meanings_DRAFT_health.md` | 38 | **see decision 2 below** |

## How to review (you do not need to be technical)

For each row:
- Read the DRAFT meaning. Mark the **`OK?`** column:
  - **`y`** — correct as written.
  - **`edit`** — you changed the meaning (or tell_apart) in the cell; type your wording in.
  - **`?`** — unsure, or needs discussion; add a note.
- You can edit the text right in the cell. Keep a meaning to **one neutral sentence** of *what the
  coverage is* — not how one carrier prints it, and **no carrier names**.
- `tell_apart` is optional — only where two codes are easily confused. Add or fix as you see fit.

## Three decisions I specifically need from you

1. **`dwelling_fire` is out of sync.** The live config has 14 codes; the current schema has 21 (the
   `DF_COV_*` codes replaced older `HO_` ones). Please confirm the **current** code list is right before
   we wire it — the draft uses the current (21) list.
2. **Does `health` even belong here?** `health` is New York statutory / group-accident **benefit
   amounts** (DBL, PFL, disability, AD&D), not property/liability coverages with form numbers. Tell us
   whether the coverage-code-meaning approach fits health at all, or whether health should just keep the
   printed-name fallback.
3. **Anything missing or wrong-headed.** If a code's drafted meaning is simply wrong, or a coverage you'd
   expect isn't listed, flag it — better now than after training.

## What happens with your answers

- Rows you mark `y` or `edit` get transferred into the model's live config and used from cycle 3 on.
- Rows left `?` stay on the printed-name fallback (harmless) until resolved.
- You do **not** have to finish all eight at once — lines 1–5 are the highest value; 7 and 8 can wait on
  your two decisions.

Thank you — this directly improves how accurately the model reads coverages.
