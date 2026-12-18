"""Check time change 11 on the pod: do three reading engines a GPU give the same answers as one, and faster?

What it answers, in plain words:

* **Same answers?** Two runs with one engine a GPU can already differ a little (a near-tie can go either way).
  That is the *normal difference*. The run with three engines must stay inside it: no more readings whose answer
  neither one-engine run gave than the one-engine runs differ on between themselves; a field score no lower
  than the one-engine runs' average by more than they differ from each other; a made-up-value rate no higher
  than the higher of theirs by more than they differ. Two one-engine runs that agree on every answer leave a
  normal difference of 0: then the three-engine run must give the same answers too (accuracy first: a change
  the engines alone cause is not taken on 400 questions).
* **Faster?** Its time under the faster one-engine run's.

The three passes read the selection's own sample (``evaluation.validation_sample_rows`` questions, 400 in the
shipped config) of one finished checkpoint, with the code checkpoint selection reads it with
(``checkpoint_eval.generate_sharded``, the engines of one card started one at a time), in the order one engine,
three engines, one engine: a warm-up advantage then helps neither side. Exit code 0 = PASS (keep
``evaluation.engines_per_gpu: 3``), 1 = FAIL (set it to 1), 2 = the passes cannot be compared.

Every pass reads on the cards selection, calibration and the gate read on (``CUDA_VISIBLE_DEVICES``, else every
card, up to ``distributed.gpus``): all four on a four-GPU machine, so the change is checked as the run uses it
(user, 2026-12-19: every test on the four GPUs). ``--gpus 0,1`` names others.

    python -m scripts.check_engine_counts --checkpoint <run>/checkpoint-NNNN \\
        --val-path <the corpus's validation split key> --images-root <the corpus's train images dir> \\
        --work-dir /workspace/engine_check

Every pass's answers, scores and time are written to ``--work-dir`` (``verdict.json``), so a verdict can be
looked at again. Built 2026-12-18 (the review of the 16 time changes: "only if the 400-question comparison
passes"); it replaces the runbook's by-hand comparison of two ``scores-sample-*.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

#: The passes, in the order they run: one engine, the candidate, one engine again.
ORDER = (("one_engine_first", 1), ("three_engines", None), ("one_engine_second", 1))
SCORE = "field_normalized_match"
INVENTED = "hallucination_rate"


class CannotCompare(ValueError):
    """Passes that do not answer the same readings, or a pass that failed."""


def answer_text(generation: Any) -> str:
    """One reading's answer as text that two runs can be compared on: its parsed answer (the halves of a window
    read again as two, in page order), or what went wrong."""
    halves = getattr(generation, "halves", None) or []
    if halves:
        return json.dumps([answer_text(half) for half in halves])
    if getattr(generation, "extraction", None) is not None:
        return json.dumps(generation.extraction, sort_keys=True, ensure_ascii=False)
    return "no answer: " + str(getattr(generation, "failure_kind", None) or getattr(generation, "error", None))


def answers(generations: Sequence[Any]) -> dict[str, str]:
    """``{reading key: answer text}`` of one pass."""
    from evaluation.validation_generation import reading_key

    return {reading_key(generation.row): answer_text(generation) for generation in generations}


def compare(passes: dict[str, dict[str, Any]], *, scorer: Callable[[Sequence[Any]], dict[str, Any]] | None = None
            ) -> dict[str, Any]:
    """The verdict on three passes: ``passes[name] = {"generations": [...], "seconds": float}`` for every name of
    :data:`ORDER`. ``scorer`` (default: the gate's own ``score_generations``) turns a pass into its metrics."""
    if scorer is None:
        from evaluation.validation_generation import score_generations as scorer
    missing = [name for name, _ in ORDER if name not in passes]
    if missing:
        raise CannotCompare(f"no pass named {missing}")
    first, three, second = (answers(passes[name]["generations"]) for name, _ in ORDER)
    if not (set(first) == set(three) == set(second)) or not first:
        raise CannotCompare("the passes do not answer the same readings (or answer none)")
    metrics = {name: {k: float(v) for k, v in scorer(passes[name]["generations"]).items()
                      if isinstance(v, (int, float))} for name, _ in ORDER}
    for name in metrics:
        for key in (SCORE, INVENTED):
            if key not in metrics[name]:
                raise CannotCompare(f"pass {name} has no {key}")

    normal_changes = sum(first[key] != second[key] for key in first)
    new_answers = sum(three[key] != first[key] and three[key] != second[key] for key in first)
    a, b, c = (metrics[name][SCORE] for name, _ in ORDER[0:1] + ORDER[2:3] + ORDER[1:2])
    score_floor = (a + b) / 2 - abs(a - b)
    ia, ib, ic = (metrics[name][INVENTED] for name, _ in ORDER[0:1] + ORDER[2:3] + ORDER[1:2])
    invented_ceiling = max(ia, ib) + abs(ia - ib)
    faster_than = min(passes["one_engine_first"]["seconds"], passes["one_engine_second"]["seconds"])
    checks = {
        "same_answers": new_answers <= normal_changes,
        "score_kept": c >= score_floor - 1e-12,
        "no_more_invented": ic <= invented_ceiling + 1e-12,
        "faster": passes["three_engines"]["seconds"] < faster_than,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "readings": len(first),
        "answers_the_one_engine_runs_differ_on": normal_changes,
        "answers_neither_one_engine_run_gave": new_answers,
        "field_score": {"one_engine_first": a, "one_engine_second": b, "three_engines": c,
                        "lowest_allowed": score_floor},
        "made_up_rate": {"one_engine_first": ia, "one_engine_second": ib, "three_engines": ic,
                         "highest_allowed": invented_ceiling},
        "seconds": {name: passes[name]["seconds"] for name, _ in ORDER},
        "metrics": metrics,
    }


def describe(verdict: dict[str, Any]) -> str:
    checks = verdict["checks"]
    word = lambda ok: "ok" if ok else "FAILED"  # noqa: E731
    score, made_up, seconds = verdict["field_score"], verdict["made_up_rate"], verdict["seconds"]
    return "\n".join([
        f"{'PASS' if verdict['passed'] else 'FAIL'}: three engines a GPU on {verdict['readings']} questions"
        + (f", read on {len(verdict['gpus'])} card(s) ({','.join(verdict['gpus'])})" if verdict.get("gpus") else ""),
        f"  same answers [{word(checks['same_answers'])}]: {verdict['answers_neither_one_engine_run_gave']} answer(s) "
        f"neither one-engine run gave; the one-engine runs differ on {verdict['answers_the_one_engine_runs_differ_on']}",
        f"  field score [{word(checks['score_kept'])}]: three engines {score['three_engines']:.4f}, one engine "
        f"{score['one_engine_first']:.4f} / {score['one_engine_second']:.4f}, lowest allowed {score['lowest_allowed']:.4f}",
        f"  made-up values [{word(checks['no_more_invented'])}]: three engines {made_up['three_engines']:.4f}, one "
        f"engine {made_up['one_engine_first']:.4f} / {made_up['one_engine_second']:.4f}, highest allowed "
        f"{made_up['highest_allowed']:.4f}",
        f"  time [{word(checks['faster'])}]: three engines {seconds['three_engines']:.0f} s, one engine "
        f"{seconds['one_engine_first']:.0f} s / {seconds['one_engine_second']:.0f} s",
        "  -> keep evaluation.engines_per_gpu: 3" if verdict["passed"] else "  -> set evaluation.engines_per_gpu: 1",
    ])


def cards(named: str | None) -> list[str]:
    """The cards the passes read on: those ``--gpus`` names (``"0,1,2,3"``), else the ones selection, calibration
    and the gate read on - ``CUDA_VISIBLE_DEVICES`` or every card, no more than training uses
    (``distributed.gpus``). Empty off a GPU machine."""
    if named is not None:
        return [card.strip() for card in named.split(",") if card.strip()]
    from common.adapter import ADAPTER
    from common.config import training_config
    from evaluation.checkpoint_eval import scoring_gpus
    from training.train import training_gpus

    distributed = training_config(ADAPTER.training_config).get("distributed") or {}
    return scoring_gpus()[: training_gpus(distributed)]


def run_pass(*, rows: list[dict[str, Any]], checkpoint: str, val_path: str, images_root: str | None,
             sample_rows: int, gpus: list[str], engines: int, work_dir: Path, name: str) -> dict[str, Any]:
    """One pass of ``rows`` on ``engines`` engines of each card of ``gpus``, as checkpoint selection reads its
    sample."""
    from evaluation.checkpoint_eval import generate_sharded
    from inference_core.engine_slots import slots

    started = time.monotonic()
    made = generate_sharded(rows=rows, val_path=val_path, images_root=images_root, sample_rows=sample_rows,
                            full=False, full_modes=None, checkpoints=[checkpoint],
                            gpus=slots(gpus, per_gpu=engines), work_dir=work_dir / name, kind="engines")
    seconds = time.monotonic() - started
    done = made.get(checkpoint)
    if done is None or done.error or done.generations is None:
        raise CannotCompare(f"pass {name} ({engines} engine(s)) failed: {getattr(done, 'error', 'no result')}")
    return {"generations": done.generations, "seconds": seconds}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", required=True, help="a finished checkpoint (adapter directory)")
    parser.add_argument("--val-path", required=True, help="the corpus's validation split, as selection reads it")
    parser.add_argument("--images-root", default=None, help="the corpus's train images directory")
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--gpus", "--gpu", dest="gpus", default=None,
                        help="the cards the passes read on, e.g. 0,1,2,3 (default: the cards selection reads on - "
                             "every card of the machine, all four on a four-GPU one)")
    parser.add_argument("--engines", type=int, default=None,
                        help="engines a GPU to test (default: evaluation.engines_per_gpu, 3 shipped)")
    parser.add_argument("--rows", type=int, default=None,
                        help="questions a pass (default: evaluation.validation_sample_rows, 400 shipped)")
    args = parser.parse_args(argv)
    from orchestration.detach import detach_module_if_needed

    if detach_module_if_needed("scripts.check_engine_counts", argv):
        return 0
    from artifact_registry.blob_client import BlobClient
    from common.adapter import ADAPTER
    from common.config import training_config
    from evaluation.checkpoint_eval import corpus_text, pass_rows
    from evaluation.validation_generation import read_rows
    from inference_core.engine_slots import engines_per_gpu
    from training.stage_data import localize_rows

    evaluation = training_config(ADAPTER.training_config).get("evaluation") or {}
    engines = args.engines or engines_per_gpu()
    sample_rows = args.rows or int(evaluation.get("validation_sample_rows") or 400)
    if engines < 2:
        parser.error("--engines must be 2 or more: one engine is what it is compared with")
    gpus = cards(args.gpus)
    if not gpus:
        parser.error("no GPU to read on: this machine shows none (or --gpus named none)")
    print(f"reading on {len(gpus)} card(s): {','.join(gpus)}", flush=True)
    client = BlobClient()
    rows = pass_rows(read_rows(corpus_text(client, args.val_path)), sample_rows=sample_rows, full=False)
    if args.images_root:
        rows = localize_rows(rows, client, args.images_root)
    passes = {}
    try:
        for name, count in ORDER:
            passes[name] = run_pass(rows=rows, checkpoint=args.checkpoint, val_path=args.val_path,
                                    images_root=args.images_root, sample_rows=sample_rows, gpus=gpus,
                                    engines=count or engines, work_dir=args.work_dir, name=name)
            print(f"{name}: {len(passes[name]['generations'])} readings in {passes[name]['seconds']:.0f} s", flush=True)
        verdict = compare(passes)
    except CannotCompare as exc:
        print(f"cannot compare: {exc}", file=sys.stderr)
        return 2
    verdict["engines"] = engines
    verdict["gpus"] = gpus
    record = {k: v for k, v in verdict.items() if k != "metrics"} | {"metrics": verdict["metrics"]}
    args.work_dir.mkdir(parents=True, exist_ok=True)
    (args.work_dir / "verdict.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(describe(verdict))
    return 0 if verdict["passed"] else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
