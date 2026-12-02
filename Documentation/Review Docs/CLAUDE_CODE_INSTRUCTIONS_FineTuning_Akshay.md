# Claude Code instructions: fine-tuning repository (Akshay)

**Sprint 10 carry-over: what Sprint 9 did not complete, plus what the playbooks ask for**

1 December 2026. For Akshay, in the `fine-tuning` repository. Source: the Sprint 9 verification
of 1 Dec 2026 ("Sprint 9 Improvements, Verified"), read against fine-tuning-main (8), and the
eight referable playbooks.

## Where Sprint 9 ended

Two full cycles ran on GPU. v4 (cycle 2) trained on 836 policies and reads about 77-79% of
details right on 99 unseen documents, against 54% before. That is the largest measured movement
of the sprint. Four things stop it from counting as delivered:

1. v4 is under the 0.85 floor: 0.778 served on the 9 real test policies, lower bound 0.671.
2. The real frozen test set is 9 policies. 150 were asked for.
3. On 4 Nov the gate became "a flag, not a bar".
4. Nothing hands the adapter to the cascade. Fine-tuning and FideonSLM serve on different vLLM
   versions and build the request with different prompt versions.

## How to use this file

- One package per Claude Code session, in the order of the table. Paste the **session preamble**
  first, then the package's **prompt**.
- Each package has the gap with its evidence, the prompt, the acceptance test, and what a person
  must do. Anything that needs a pod, Blob or real policies is a person's step.
- Decisions are yours and the product owner's. Where a package needs one, the session writes
  the options as a decision page and stops.

## Session preamble (paste at the start of every session)

```
Read CLAUDE.md fully first. Its rules stand over this prompt: commits and pushes are mine alone
with no assistant attribution, push only when I ask, proven facts only, explain in simple terms,
time estimates calculated and never guessed.

Rules for this session:
1. CHECK FIRST. Read the files named in the task and tell me what already exists, with file and
   line. If the task is already done, say so and stop.
2. You have no GPU, no pod and no Blob account here. Never write that something ran on a pod or
   was measured. Write the command a person runs and leave the result blank.
3. Never invent a number: a floor, a ceiling, a count of policies, a time. A value with no
   measurement is left unset and listed as a decision for me.
4. A decision gets its own page in Documentation/decisions/ in the folder's format (date,
   decided by, where written, the decision, options refused, what would reopen it). Write it
   as PROPOSED with 'Decided by' blank, and stop. Never change a past decision page: a new page
   supersedes it and says which one.
5. The frozen eval set is never used for training, tuning, selection or reward. Any change that
   could let it leak is refused.
6. Every gate or guard test is proved red once by removing the thing it guards. Show me the red
   run, then the green one.
7. pytest -q stays green on CPU with no live Azure account.
8. End with: files changed, tests added (red then green), what a person must run on the pod,
   and anything you could not prove.
```

## Packages

| # | Package | Sprint 9 state | Needs first |
|---|---|---|---|
| FT-01 | The gate is a bar again | Regressed on 4 Nov | Owner decision |
| FT-02 | Real frozen test policies, with a floor per line | 9 of the 150 asked | Real policies |
| FT-03 | Invented-value ceiling and run-to-run floor | Measured, not set | - |
| FT-04 | One serving pin, parity test and spike report kept | Not run on the pod | Agreement with Sagar |
| FT-05 | Release bundle contract for the SLM rung | Not started | FT-04, and Sagar's SL-02 |
| FT-06 | Close the weak fields before cycle 3 | Named, not fixed | - |
| FT-07 | Corrections intake (stage 11) | Returns "skipped" | Written tenant terms |
| FT-08 | Data access and purge | Partly | - |
| FT-09 | Pilot protocol and first Azure deployment | Unrun | A pod, an Azure subscription |
| FT-10 | Evidence the playbooks ask for | Not checked | - |

---

## FT-01. The gate is a bar again

**Gap.** `Documentation/decisions/2026-11-04-a-failed-gate-is-a-flag.md`: a gate failed on quality
"no longer stops package or promotion". The Sprint 8 Honours page asked for a v1 through the gate
"with no override", and its rule is "a gate with no bypass flag". The named override already
exists (`--override-approver`, `--override-reason`, `--override-gate`), so nothing is lost by
making the gate bind again.
Playbook: QA, three rules that are not negotiable: hold a safety gate as binding under release
pressure. "Making a safety gate advisory for one sprint" is the named anti-pattern.

**Prompt.**
```
Task FT-01. Prepare the decision, then make a failed quality gate stop promotion again.

1. Read Documentation/decisions/2026-11-04-a-failed-gate-is-a-flag.md,
   2026-10-26-what-is-gated-and-who-promotes.md, evaluation/gating.py (promotion_gate,
   PILOT_FLOORS and the override path) and the package, shadow and promote commands in
   orchestration/.
2. Tell me, with file and line, every place a failed gate is turned into a flag, and what the
   override path already records.
3. Write a PROPOSED decision page that supersedes the 4 Nov one:
   - a gate failed on quality stops promotion
   - the release may still be packaged as GATED-FAILED so it can be read and compared, and it
     cannot be promoted or served as the tenant's release
   - the only way past is the named override with an approver and a reason of 20+ characters,
     recorded on the gate decision, the release and the promotion record
   - a gate that could not decide still stops, as today
   Give the two options refused (keep the flag, or remove the override too) and stop for me.
4. After I confirm: implement it. Tests, each proved red once:
   - a release that fails a floor cannot be promoted without the override
   - with the override it is promoted and the record names the approver and the reason
   - shadow --promote-by still promotes a clean pass only
5. Update README section 2 and 2c to say what now happens. Change nothing else.
```

**Accepted when.** The three tests are red on today's code and green after. The 4 Nov page is
untouched and the new page names it as superseded.

**A person does.** You and the product owner sign the decision page.

---

## FT-02. Real frozen test policies, with a floor per line

**Gap.** `2026-11-25-real-test-policies-per-line-review-s7.md`: 9 real test policies, served
0.778, lower bound 0.671. With v4's spread, a lower bound within 3 points of the mean needs
about 107 real policies and within 2 points about 241. The floor per line "is the user's to
set" and is not set. `2026-11-04-the-exam-is-the-test-split.md` says "No minimum test size".
Playbook: Measurement (how big does a movement have to be to be real).

**Prompt.**
```
Task FT-02. Make the size of the real test set a checked fact, and plan the intake.

1. Read the two decision pages above, README 'The eval set: freeze it once',
   scripts/show_eval_set.py and how the gate computes the one-sided lower bound.
2. Write scripts/eval_set_power.py: from a gate report it prints, per line of business, the
   number of REAL test policies, the mean, the spread and the lower bound, and how many real
   policies that line needs for a bound within 2, 3 and 5 points. Show the arithmetic. It reads
   existing reports only. Test it on a fixture.
3. Add a config value for the floor of real test policies per line. It ships UNSET. While it is
   unset the gate report says 'real-policy floor: not set' on its first line. Once set, a line
   under its floor cannot be reported at production tier, and the report names the line.
   Tests proved red once.
4. Report templates seen and never seen in training apart on every release report (check
   whether this already exists and say where).
5. Write a PROPOSED decision page: the floor per line (leave the number blank), that the real
   set is frozen once and grown each cycle and never trained on, and what replaces 'no minimum
   test size'. Stop.
6. Write the intake checklist for a person: which lines are shortest of real policies first
   (from step 2), what a reviewed answer key needs, and how a policy enters the frozen set.
```

**Accepted when.** `eval_set_power.py` gives about 107 and about 241 from the 25 Nov figures
(9 policies, spread 0.188) on the fixture. The floor is unset and the report says so.

**A person does.** Sets the floor per line. Collects and reviews the real policies. Freezes the
set before cycle 3.

---

## FT-03. Invented-value ceiling and run-to-run floor

**Gap.** `evaluation/gating.py`: "No ceiling on hallucination_rate and no floor on
run_to_run_agreement yet: the user sets them after the first measured run." Cycle 2 measured
both: about 1 invented value in 100 and about 99% the same answer on a second read. An invented
value can be auto-accepted, so it is the error that matters most.
Playbook: Developer (model governance).

**Prompt.**
```
Task FT-03. Turn two measured numbers into gated ones, with the values left to me.

1. Read evaluation/gating.py around PILOT_FLOORS and the non-inferiority margins,
   scripts/check_invented_values.py and Documentation/decisions/2026-10-24-printed-values-only.md.
2. From the cycle 2 gate report in the repo (tell me which file you used), print the measured
   hallucination_rate and run_to_run_agreement with their sample sizes. If the report is not in
   the repo, say so and give me the command that prints them on the pod.
3. Add both as absolute gates read from config: a ceiling for hallucination_rate and a floor for
   run_to_run_agreement. Both ship UNSET, and while unset the existing non-inferiority rule
   applies and the report says 'ceiling not set'. Tests proved red once.
4. Report the invented-value rate per line and for templates never seen in training.
5. Write a PROPOSED decision page with the measured values and the options (set at the measured
   value, or tighter). Leave the chosen numbers blank and stop.
```

**Accepted when.** With the config unset behaviour is unchanged. With a value set, a candidate
over the ceiling fails the gate, proved red then green.

**A person does.** Sets the two values.

---

## FT-04. One serving pin, parity test and spike report kept

**Gap.** This repo: vLLM 0.11.0, transformers 4.57.6 (`requirements-serve.lock`). FideonSLM's
live stack: vLLM 0.26.0, transformers 5.14.1. README: `tests/test_parity.py` "has not run there
yet", and of `scripts/phase0_spike.py` "no report of a run of it is in this repo". Also open: a
stock `vllm serve 0.11.0` "cannot start with the adapter".
Playbook: Operations (model and provider operations: the model is a dependency you govern).

**Prompt.**
```
Task FT-04. Make the pin a shared, tested fact and make the two pod checks leave a record.

1. Read requirements-serve.lock, pyproject.toml (serve extra), configs/inference/vllm_serving.yaml,
   scripts/phase0_spike.py, tests/test_parity.py, inference_core/vllm_site and
   Documentation/decisions/2026-10-23-production-on-azure.md.
2. Write Documentation/interfaces/serving_pin.md: the ONE pin both repositories serve on
   (vLLM, transformers, torch, base model revision, MinerU version and tier). Fill in this
   repo's values, leave FideonSLM's column for Sagar, and list each difference and what it
   costs: thresholds calibrated on one pin do not carry to another, so a change of pin means
   re-calibrate and re-gate.
3. Add a test that fails when the lock files disagree with serving_pin.md.
4. Make phase0_spike.py and the parity test write a dated report file
   (Documentation/Testing Records/pod_checks/<date>_<name>.json) with the pin, the GPU, pass or
   fail per check and the token counts compared. Add them to Documentation/POD_SESSION_CHECKLIST_cycle3.md so
   the files are pulled back and committed.
5. On the 'cannot start with the adapter' problem: read what was proven on 2026-11-11 and write
   the options (move to the newer pin, or the FIDEON_VLLM_PATCH site patch) with what each
   needs re-run. PROPOSED decision page. Stop.
```

**Accepted when.** The pin test fails when a lock file is edited away from the pin. The two
scripts write a report on a dry run with fake results.

**A person does.** Agrees the pin with Sagar (his package SL-03). Runs the spike and the parity
test on the pod on that pin and commits the two reports. Re-calibrates and re-gates if the pin
moved.

---

## FT-05. Release bundle contract for the SLM rung

**Gap.** `contracts/served_release.py` checks the OCR pin for this repo's own pod. FideonSLM's
`vlm_server/config.py` expects `/models/lora/policy_check_v1` and reads no bundle. The prompt
versions differ: `8.1.0` here, `v2.2-per-route` and `7.2.0` in FideonSLM. An adapter trained on
one request shape reads another at serving.
Playbook: Architecture (composable by contract).

**Prompt.**
```
Task FT-05. Write the handoff contract and the check a server runs at load.

1. Read contracts/served_release.py, scripts/served_adapter.py, common/prompts.py
   (PROMPT_TEMPLATE_VERSION and the renderer), contracts/window_plan.py, stage_push in
   orchestration/pipeline_dag.py and what a release bundle holds today.
2. Write Documentation/interfaces/release_bundle_v1.md: every field a server must check before
   it loads the adapter: base model revision, adapter path and sha256, LoRA rank, prompt
   template version and prompt hash, window plan version, MinerU version and tier, serving pin
   (FT-04), calibrators, gate decision and any override, reward_version (empty until
   alignment exists), tenant and data-rights record.
3. Write a dependency-free module contracts/bundle_check.py with one function a server calls:
   verify(bundle, serving) -> list of mismatches. A non-empty list means do not load. It must
   be copyable into FideonSLM unchanged. Tests proved red once: wrong prompt hash, wrong window
   plan, wrong base revision, wrong OCR pin, a failed gate with no override.
4. Write golden request fixtures: for three small synthetic documents, the exact bytes of the
   request this repo trains on. FideonSLM's renderer must reproduce them byte for byte, or the
   two renderers are not one. Synthetic content only.
5. The serving question is a decision, not a build: this repo has azure_service/ and its own pod
   path, and the architecture names FideonSLM /v1 as the one GPU service. Write the options as
   a PROPOSED decision page (who serves the adapter as the SLM rung, and what the other path is
   then for). Stop.
```

**Accepted when.** `bundle_check.verify` refuses each of the five mismatches. The fixtures are
synthetic and byte-stable across two runs.

**A person does.** You and Sagar accept the contract. The architecture owner decides who serves.

---

## FT-06. Close the weak fields before cycle 3

**Gap.** Cycle 2 results summary: workers' compensation 62%, business owner property 74%, and "a
handful of specific details (for example, which policy forms apply to each coverage) are almost
always missed. Fixing these is the quickest route to the 85% target."
Playbook: Engineering (proving it works).

**Prompt.**
```
Task FT-06. Find out why the weak fields are weak, one proven cause at a time.

1. Read the cycle 2 reports in 'Training Records/Cycle 2/', scripts/show_eval_errors.py,
   scripts/check_golds.py, scripts/label_conventions.py, scripts/missed_form_check.py and the
   decision pages on labelling rules (2026-11-04, 2026-11-19, 2026-11-23).
2. Write scripts/weak_field_report.py: from a gate report it ranks fields by missed count per
   line and sorts each miss into one of: gold wrong or inconsistent, value not in the text the
   model was given (OCR or window), value in the text and missed, answer cut by the decoder
   limit, scoring rule. It only classifies what it can prove from files and prints 'not
   classified' for the rest. Fixture test.
3. Give me the table for forms-per-coverage, workers' compensation and business owner property
   BEFORE proposing any fix. Follow the repo rule: no fix is planned on a cause that is not
   proven.
4. For each proven cause, propose ONE change and the check that will show it worked on the val
   split. Never tune on the frozen test set.
5. List the candidate label-noise items for a person's review queue. Golds are never changed by
   the session.
```

**Accepted when.** The report classifies every miss or says "not classified". No training config
changed without a proven cause beside it.

**A person does.** Reviews the label queue. Approves the one-change-at-a-time plan for cycle 3.

---

## FT-07. Corrections intake (stage 11)

**Gap.** `orchestration/pipeline_dag.py`: `stage_feedback` returns "skipped". Reviewer corrections
made in Fideon OS never reach a corpus, so the model cannot learn from the customers it serves.
Playbook: Developer (the second pipeline: learning as a governed artefact).

**Prompt.**
```
Task FT-07. Build the intake for reviewer corrections. It stays off until terms exist.

1. Read stage_feedback and stage_labeling in orchestration/pipeline_dag.py, the review-record
   rules (Documentation/decisions/2026-10-22-review-records.md), the labelling review tool and
   Documentation/Fideon Specs/SPEC_11 and SPEC_14.
2. Write Documentation/interfaces/corrections_intake_v1.md: the file a correction arrives as
   (tenant, document id, field path, the value the model gave, the value the reviewer set, page
   reference, reviewer, date, the release that produced the answer). No document text beyond
   the field value.
3. Build the importer behind a switch that defaults to off. It refuses a correction with no
   reviewer, no date or no page reference, a tenant with no written-terms record, and any
   document that is in the frozen eval set. A correction becomes a CANDIDATE gold in a review
   queue. It is never a gold until a named reviewer accepts it.
4. Every candidate carries its tenant, so a tenant's purge removes its corrections and marks
   every later adapter that trained on them. Show me how the purge chain is recorded today
   first.
5. Tests proved red once for each refusal in step 3.
6. Alignment (DPO) is NOT part of this task and is not to be started: it is due only after an
   adapter passes the floor with no override.
```

**Accepted when.** Each refusal is red then green. With the switch off, `stage_feedback` behaves
as today.

**A person does.** Agrees written terms with each tenant before the switch goes on. Agrees the
export of corrections with the platform team.

---

## FT-08. Data access and purge

**Gap.** `.env.example` now steers to a container SAS and refuses half a SAS login, but a
connection string with the account key is still accepted, and an account SAS "reaches every
container in the account, raw PDFs included, from every pod that holds it".
`2026-11-25-where-documents-may-travel-review-s9.md` leaves the conditions "on a checklist a
named person signs before go-live".
Playbooks: Developer (data, RAG and memory governance). Operations (data operations: the agent's
copies are in more places than you think).

**Prompt.**
```
Task FT-08. Narrow what a pod can reach, and make the purge chain checkable.

1. Read artifact_registry/sas.py, blob_client.py and paths.py, scripts/check_env_file.py,
   scripts/scan_secrets.py, azure_service/retention.py and GO_LIVE_CHECKLIST.md.
2. Tell me every credential form the code accepts today and what each can reach.
3. Add a strict mode, default off, set on by the pod bootstrap: it refuses an account key and an
   account-wide SAS, and accepts only a container SAS with an expiry inside N days (N from
   config, unset means 'report only'). Tests proved red once.
4. Check that adapter and release paths carry the tenant. Where one does not, list it. Do not
   move anything in Blob.
5. Write scripts/purge_report.py: for a tenant, list every corpus version, adapter and release
   that used its documents, read from the run registry and manifests. It deletes nothing.
6. List every place a document or its text is copied (pod volume, staging, logs, test results)
   so the go-live checklist can name each one.
```

**Accepted when.** Strict mode refuses an account key in a test. `purge_report.py` prints the
chain for a fixture tenant.

**A person does.** Rotates the account key. Issues container SAS tokens. Signs the go-live
checklist.

---

## FT-09. Pilot protocol and first Azure deployment

**Gap.** README: "The pilot protocol is unrun" (`pilot_report` reports INCOMPLETE until
experiments A, B and C each write a report). "The Azure service has not run on Azure."

**Prompt.**
```
Task FT-09. Prepare both runs so a person can do each in one sitting. Run nothing.

1. Read pilot/ (pilot_run, zero_shot_baseline, pilot_report), IMPL-15, azure_service/DEPLOY.md,
   RUNBOOK.md and GO_LIVE_CHECKLIST.md.
2. For the pilot: one checklist with the exact commands for experiments A, B and C on the
   current corpus, the inputs each needs, a calculated time estimate from the measured rates
   in the cycle 2 records (show the arithmetic, mark what is an assumption), and where each
   report is saved and committed.
3. For Azure: list every item DEPLOY.md says is 'checked on the first deployment' as a numbered
   test with its pass condition and a blank result column. Add a smoke script that, given the
   service URL, checks health, auth refusal, one synthetic job end to end and the 2-minute
   timing, and prints a record block.
```

**Accepted when.** Both checklists exist with blank results. The smoke script passes against the
in-memory stand-ins.

**A person does.** Runs the pilot on a pod. Deploys once to Azure and fills in the results.

---

## FT-10. Evidence the playbooks ask for

**Gap.** Not Sprint 9 asks. Each is named in a playbook and was not checked in the review.
Playbooks: QA (a test that cannot fail is not a test). Developer (model governance). Measurement
(the paired-metric register).

**Prompt.**
```
Task FT-10. Four small pieces of evidence. Check each first and build only what is missing.

1. Proof of red for the gate. For each floor and each refusal in evaluation/gating.py, is there
   a test that fails when that one check is removed? Print the table of check, test, proven red
   (yes / no). Add the missing ones.
2. A model card per release, generated from the bundle and the gate report: data sources and
   their share, lines and carriers covered, templates seen and never seen, the metrics with
   their sample sizes and bounds, known weak fields, what it must not be used for. Fields it
   cannot read print 'not recorded'.
3. Paired metrics on every report, so one number is never read alone: field match with
   invented-value rate, recall on printed values with null rate, accuracy with seconds and GPU
   cost per document.
4. The five monitoring numbers of decision 2026-11-25 (review S4): check they are emitted as
   one log line each with ids and never values. Add a test that a document's content, name or
   value can never appear in them.
```

**Accepted when.** The proof-of-red table has no "no". The model card generates from the cycle 2
bundle fixture.

---

## Not in Sprint 10

| Item | Why it waits | What brings it forward |
|---|---|---|
| Alignment stage (DPO, then GRPO) | Preference tuning on an adapter under its floor only teaches style | An adapter passes the gate with no override, and the error analysis shows invented or confusable values near the top |
| Redacted golden set for the open-LLM rung | Needs labelled real pages, a provider and a signed DPA | The redaction gateway ADR is accepted |
| Sentence-encoder fine-tuning | The trainer sits in FideonSLM. One trainer is Sagar's package SL-05 | That decision |
| Rank ablation (16 / 32 / 64) | One change at a time before cycle 3 | FT-06's causes are closed |

## Reporting

At the end of the sprint report, per package: built, run on the pod (with the committed report
file), or decided (with the decision page). A number with no committed report is not reported.
