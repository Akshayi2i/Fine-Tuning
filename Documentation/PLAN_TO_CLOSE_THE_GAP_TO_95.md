# Plan to close the gap to 95%+

- **Written:** 2026-12-07. Times in IST; the pod clock is UTC.
- **Goal (sourced):** `served_field_match ≥ 0.95` on real policies —
  [decisions/2026-11-18-95-target.md:9](decisions/2026-11-18-95-target.md#L9).
- **This is a goal, not a gate value.** The number the gate actually blocks on stays **0.85**
  (`gating.PILOT_FLOORS`), per the same decision. Missing 0.95 does not stop a release; it is the
  bar we are working the product up to.

---

## In plain words

The model reads an insurance policy and fills in an answer sheet. "95%" means: out of everything it
should have pulled out, at least 95 in 100 match the correct answer — measured on the **real served
pipeline**, not an estimate, on **real** policies.

The last real number we have is about **0.78**. The target is **0.95**. But that 0.78 is **old** — it
was measured before this autumn's fixes. So the first job is not to guess the gap; it is to **measure
it again** on current code, because most of the known causes have already been worked.

The plan below is the one approved on 2026-11-18: **measure → fix the answer keys → fix the scorer and
serving → more real data + an honest test → change training one knob at a time → cycle 3.** Each step
says what it fixes, where it stands today, and what would *prove* it is done — not just claim it.

---

## Where we are now (only what is measured)

| Thing | Value | Source |
|---|---|---|
| Last real served number (v4) | **0.7778** | [checklist §3a:176-178](POD_SESSION_CHECKLIST_cycle3.md#L176-L178) |
| Offline *estimate* with serving fixes (2026-11-20, pre recent fixes) | 0.8089 (estimate, not served) | same |
| Target | 0.95 | [95-target.md:9](decisions/2026-11-18-95-target.md#L9) |
| Gate floor (what actually blocks) | 0.85 | same |
| **Current served gap** | **NOT MEASURED** | the served check has not been re-run |

**The honest state:** we cannot put a number on today's gap, because the scorer, label and serving
fixes all landed *after* 0.78 was measured, and their combined served effect has not been run. The
whole plan therefore starts by measuring, not assuming.

---

## The plan, phase by phase

### Phase 0 — Measure what we really miss (the go/no-go)
**What it does:** turns "we think we closed it" into a real number, and tells us *what kind* of gap is
left. The served check on the pod (`scripts.check_served_fixes`, [checklist §3a](POD_SESSION_CHECKLIST_cycle3.md#L160)):

- **≥ 0.90** → the remaining gap is **mostly data** (answer keys, more examples).
- **0.83 – 0.90** → **data + model** (also needs training changes).
- **< 0.83** → a **design** problem (something structural to rethink).

**Status: NOT DONE — numbers not yet taken** ([checklist §3a:158-160](POD_SESSION_CHECKLIST_cycle3.md#L158-L160)).
Needs a pod (~30–60 min, ~$6–12) and the read-only storage login in the laptop `.env`.
**This is the single most valuable next action.** Everything after it is sized by its result.

### Phase 1 — Repair the answer keys (golds)
**What it does:** many past "misses" were the model being right while the answer key was blank.
On v3's own training documents, **75% of the values it was marked for "inventing" were actually
printed on the page** (2026-11-09 finding). A blank key cannot be beaten by any amount of training.

**Status: largely DONE in code, completed by the cycle-3 data.**
- Prepared golds swept for printed amounts they omitted (commit `6f22242`).
- Per-line gold/label fixes pushed (auto, gl, boppr, health — see the 2026-12-07 decision docs).
- Cycle-3 re-labelling rules approved (R1–R9).
- **Remaining:** the cycle-3 corpus itself is being re-labelled to these rules (the 629-doc set).

### Phase 2 — Fix the scorer and serving
**What it does:** stop the scorer marking a right answer wrong for how it is written, and stop the
served pipeline throwing away correct work.

**Status: DONE in code (served effect not yet measured).**
- Coverage names and form titles scored by meaning, out of the headline score (`88364f2`).
- States matched by name or code; percentages matched by number (`ccd1e98`).
- Earlier: money-vs-code, dates, health-plan pieces, premium/vehicle rows, package part golds
  (2026-12-07 decision docs and the recent commits on `main`).
- Serving fixes pushed (offline estimate moved 0.7778 → 0.8089, 2026-11-20 — an estimate).
- Where measured at the scorer level the jumps were real: boppr 0.9716 → 0.9889, health 0.9208 →
  0.9665, auto up to ~0.999. **These are scorer-on-specific-docs numbers, not a served aggregate** —
  Phase 0 is what converts them into a served number.

### Phase 3 — More real policies and an honest test set
**What it does:** enough real examples to train on, and enough *test* examples to prove the result.

**Status: data arriving; test-set limit accepted.**
- Cycle-3 corpus: **629 real policies across 28 lines** (final set, 2026-12-03) — waiting on template
  counts. This is **the one hard blocker** for the whole cycle.
- `scripts.eval_set_power` built to size the real test set per line.
- **Known limit (recorded 2026-12-07):** per-line 95% **cannot be proven** with 629 docs — about 63
  test docs spread over 28 lines is too few per line to show 95% statistically. So the target was
  **redefined**: *achieve it everywhere, prove it in aggregate, and show each line moving the right
  way with the n we have.* (This decision is not yet in a `decisions/` doc — worth writing up.)

### Phase 4 — Change training one knob at a time
**What it does:** improve the model itself, measuring each change so we keep only what helps.

**Status: set up, not run.**
- Cycle 3 trains **fresh from the base** (`--fresh`), because the prompt (8.1.0) and the labels
  changed (decided 2026-11-30).
- A benchmark step and three batch settings to try one at a time are staged ([checklist §5](POD_SESSION_CHECKLIST_cycle3.md#L257)).
- The capacity gambles (copies per epoch, continue-vs-fresh, a 4B model) are **held** until after
  cycle 3 (accuracy-first: no change that risks accuracy to save cost).

### Phase 5 — Cycle 3
**What it does:** the real retrain on the pod, end to end, on the repaired data.

**Status: BLOCKED on the 629-doc data.** The pod runbook is ready
([POD_SESSION_CHECKLIST_cycle3.md](POD_SESSION_CHECKLIST_cycle3.md), [POD_SESSION_CYCLE3_COMMANDS.md](POD_SESSION_CYCLE3_COMMANDS.md)).
One correctness gate inside it: re-splitting the data to remove split leaks **changes the frozen test
set** — stop and confirm with Akshay before re-freezing.

---

## What has to be true to call 95% reached (the redefined bar, 2026-12-07)

1. **Achieve it everywhere** — no line left obviously low.
2. **Prove it in aggregate** — the pooled served number across real test policies clears 0.95 with
   its confidence interval, not by luck on a handful of docs.
3. **Per line, directional with n** — each line shown moving the right way, with its sample size
   stated honestly (we do not pretend 63 docs prove per-line 95%).

---

## Critical path (what actually gates what)

1. **Phase 0 served check** (pod) — gives the first real post-fix number and buckets the gap. *Do this
   first; it sizes everything else.*
2. **The 629-doc data with template counts** — unblocks Phases 3 and 5. *The one hard external blocker.*
3. **Lock three decisions** (none block the data arriving, but lock before the run): schema 1.7.0
   `additional_fields`; the FT-03/FT-02 gate numbers (leave off or set); the split re-freeze.
4. **Cycle 3 on the pod** — retrain on repaired data, then re-measure served accuracy against the
   redefined bar.

## What is done vs open — one glance

| Phase | Status |
|---|---|
| 0 Measure | **Open** — needs a pod + storage login (highest value) |
| 1 Golds | Code done; completed by the cycle-3 corpus |
| 2 Scorer + serving | **Done in code**; served effect unmeasured |
| 3 Data + honest test | Data arriving (629, blocked on template counts); test limit accepted |
| 4 Training knobs | Staged, not run |
| 5 Cycle 3 | **Blocked on the data** |

**One-line summary:** the known causes of the old gap are largely fixed in code; the next real step is
to **measure** (Phase 0) and to **get the 629-doc data** — and whether that clears 0.95 is an open
measurement, not a claim.
