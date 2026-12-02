# Real test-policy intake — growing the frozen exam (FT-02)

Why: the frozen test set is the exam. On v4 it held **9 real policies**, whose score has a wide one-sided
lower bound, so a real gain cannot be told from noise. This is the checklist for growing it, per line of
business, until each line's score is trustworthy. The *number* of real policies to require per line is the
user's to set (decision [S7, 2026-11-25](decisions/2026-11-25-real-test-policies-per-line-review-s7.md)); this
tells you how many that is, and how to add them.

Nothing here runs on the pod. Collecting and reviewing real policies is a person's work.

## 1. See how many each line needs (the tool does the arithmetic)

```
python scripts/eval_set_power.py --version v4        # or --file <downloaded eval report>.json
```
It prints, per line: the real policies it has now, the mean, the spread, the measured lower bound, and how
many real policies the line needs for that bound to sit within 2, 3 and 5 points of the mean. Example from
v4's figures (sd 0.188): **within 3 points ~107, within 2 ~241, within 5 ~39**. A line that varies less needs
fewer.

- [ ] Run it. **Rank the lines shortest-of-real-policies first** — the "policies" column against the
      "within 0.03" column. Those are the lines to collect for first.
- [ ] Pick the target gap (2/3/5 points) with the product owner and set
      `FIDEON_REAL_TEST_POLICY_FLOOR` to the count that gap implies. While it is unset the tool says
      "real-policy floor: not set" and nothing is enforced (the 2026-11-04 rule still stands).

## 2. What a policy needs before it can enter the frozen set

Each real policy added to the exam needs:

- [ ] The **PDF** and its **per-page OCR** (`page_N.md`) from the pinned MinerU version
      ([ocr-in-data-prep], same as serving) and the page images.
- [ ] A **reviewed answer key** (gold JSON): a named reviewer, a date, and a review record
      ([decision 2026-10-22](decisions/2026-10-22-review-records.md)). A gold with no review record is not
      eligible — the exam's answers must be trusted more than the model's.
- [ ] Its **line of business** and **carrier** in the metadata, so the tool and the gate can size and report
      it per line, and so a held-out carrier is marked.
- [ ] It must **not** duplicate an insured already in train ([one insured, one
      split](decisions/2026-11-20-one-insured-one-split.md)) — run `python -m scripts.split_leaks` after
      adding.

## 3. How a policy enters the frozen set (frozen once, grown each cycle, never trained on)

- [ ] Add it to the cycle's data and build the corpus as usual (it joins the test split).
- [ ] Freeze it into the eval set: `python -m orchestration.run freeze-eval-set --corpus <v>` then
      `--mark-reviewed` (on the pod; 🛑 confirm — this sets the permanent yardstick).
- [ ] The frozen set is **grown**, not rebuilt: a policy once frozen stays, and new ones are added each cycle.
      It is **never used for training, tuning, selection or reward** (the exam cannot be studied for).
- [ ] Check what is in it: `python scripts/show_eval_set.py` (line, carrier, held-out, scan, pages, forms).

## 4. Already handled (don't rebuild)

- **Seen vs never-seen templates are already reported apart**: `template_seen_in_train` is set when a frozen
  document freezes ([freeze_eval_set.py](../evaluation/freeze_eval_set.py), `template_seen`), carried on each
  golden document ([golden_eval.py](../evaluation/golden_eval.py)), and scored as `template_seen_match`
  ([run_eval.py](../evaluation/run_eval.py)). Near-identical PDFs are kept in test as a consistency check
  (decision 2026-11-04).

## 5. Still a code change (follow-up, not in this checklist)

Enforcing the floor — a line below `FIDEON_REAL_TEST_POLICY_FLOOR` being refused the **production** tier — is a
release-behaviour change in `evaluation.gating.tier_evidence`, to be made with its own red-green test. Until
then the floor is reported (by the tool) but not enforced by the gate.
