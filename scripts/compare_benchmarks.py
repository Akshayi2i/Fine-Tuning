"""Compare a training benchmark with a speed switch on against today's setup run twice (time changes 7, 8, 9).

What it answers, in plain words:

* **Does the model learn the same?** Two runs of today's setup already differ a little, step by step
  (the GPU adds its own rounding). That difference is the *normal gap*. The run with the switch on must
  stay inside it: its loss, step by step, no further from the average of today's two runs than they are
  from each other, times ``--tolerance`` (1.5 by default: a chosen margin, not a measured one; one pair
  of today's runs measures the normal gap only roughly).
* **Is it faster?** Its mean step time against today's (the slower of the two not counted for it).
* **Does it fit?** With ``--peak-share`` (0.88 for change 8): its peak memory under that share of the card.

Each run is a ``python -m training.train --benchmark-steps 30 ...`` on the pod; it writes ``benchmark.json``,
which names its ``logging.jsonl``. Copy each run's ``benchmark.json`` aside before the next one (they share a
folder). Exit code 0 = PASS, 1 = FAIL, 2 = the runs cannot be compared.

    python scripts/compare_benchmarks.py --base today-1.json --base today-2.json --candidate lora16.json
    python scripts/compare_benchmarks.py --base today-1.json --base today-2.json --candidate recompute.json \
        --peak-share 0.88
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

TOLERANCE = 1.5


class CannotCompare(ValueError):
    """Runs that do not measure the same thing."""


def step_losses(log_path: str | Path) -> dict[int, float]:
    """Each optimizer step's loss from ms-swift's ``logging.jsonl`` (``logging_steps: 1``)."""
    losses: dict[int, float] = {}
    for line in Path(log_path).read_text(encoding="utf-8").splitlines():
        try:
            entry = json.loads(line)
            step = int(str(entry.get("global_step/max_steps", "")).split("/")[0])
            loss = float(entry["loss"])
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
        losses[step] = loss
    return losses


def load(path: str | Path, log: str | Path | None = None) -> dict[str, Any]:
    """A benchmark.json, with its step losses read from its log (or ``log``, where the log was moved)."""
    result = json.loads(Path(path).read_text(encoding="utf-8"))
    where = log or result.get("log")
    if not where or not Path(where).is_file():
        raise CannotCompare(f"{path}: its logging.jsonl ({where}) is not there; pass it with --*-log")
    result["losses"] = step_losses(where)
    if not result["losses"]:
        raise CannotCompare(f"{path}: {where} holds no step loss")
    result["path"] = str(path)
    return result


def mean_gap(a: dict[int, float], b: dict[int, float], steps: list[int]) -> float:
    return statistics.fmean(abs(a[s] - b[s]) for s in steps)


def compare(first: dict[str, Any], second: dict[str, Any], candidate: dict[str, Any], *,
            tolerance: float = TOLERANCE, peak_share: float | None = None) -> dict[str, Any]:
    """The verdict and every number it rests on."""
    for run in (second, candidate):
        if run.get("steps") != first.get("steps") or run.get("corpus_version") != first.get("corpus_version"):
            raise CannotCompare(f"{run['path']} ran {run.get('steps')} steps on {run.get('corpus_version')}, "
                                f"{first['path']} {first.get('steps')} on {first.get('corpus_version')}")
        if run.get("rows_per_step") != first.get("rows_per_step"):
            raise CannotCompare(f"{run['path']} took {run.get('rows_per_step')} rows a step, "
                                f"{first['path']} {first.get('rows_per_step')}")
    steps = sorted(set(first["losses"]) & set(second["losses"]) & set(candidate["losses"]))
    if len(steps) < 5:
        raise CannotCompare(f"only {len(steps)} step(s) logged by all three runs")
    base = {s: (first["losses"][s] + second["losses"][s]) / 2 for s in steps}
    normal = mean_gap(first["losses"], second["losses"], steps)
    gap = mean_gap(candidate["losses"], base, steps)
    # If each run's step-to-step noise is independent and of one size s: A-B has spread s*sqrt(2), and
    # C-(A+B)/2, for a run that changes nothing, s*sqrt(1.5) - so on average 0.87 of the normal gap.
    loss_ok = gap <= tolerance * normal if normal > 0 else gap == 0

    def mean_step(run: dict[str, Any]) -> float | None:
        return (run.get("step_seconds") or {}).get("mean")

    base_seconds = [mean_step(first), mean_step(second)]
    faster_than = min(s for s in base_seconds if s) if all(base_seconds) else None
    seconds = mean_step(candidate)
    faster = bool(seconds and faster_than and seconds < faster_than)
    verdict: dict[str, Any] = {
        "steps_compared": len(steps),
        "normal_gap": round(normal, 5),
        "candidate_gap": round(gap, 5),
        "tolerance": tolerance,
        "loss_inside_normal_gap": loss_ok,
        "today_mean_step_seconds": base_seconds,
        "candidate_mean_step_seconds": seconds,
        "saved_share": round(1 - seconds / statistics.fmean(base_seconds), 4) if seconds and all(base_seconds)
        else None,
        "faster": faster,
    }
    passed = loss_ok and faster
    if peak_share is not None:
        peak, card = candidate.get("peak_memory_gib"), candidate.get("gpu_memory_gib")
        share = peak / card if peak and card else None
        verdict.update(peak_memory_gib=peak, gpu_memory_gib=card,
                       peak_share=round(share, 4) if share is not None else None,
                       peak_share_limit=peak_share, fits=share is not None and share < peak_share)
        passed = passed and verdict["fits"]
    verdict["speed_switches"] = candidate.get("speed")
    verdict["verdict"] = "PASS" if passed else "FAIL"
    return verdict


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", action="append", required=True, help="today's setup: give it twice")
    parser.add_argument("--base-log", action="append", default=None, help="each --base run's logging.jsonl, "
                        "in the same order, when it is no longer where benchmark.json says")
    parser.add_argument("--candidate", required=True, help="the run with the switch on")
    parser.add_argument("--candidate-log", default=None)
    parser.add_argument("--tolerance", type=float, default=TOLERANCE)
    parser.add_argument("--peak-share", type=float, default=None, help="change 8: 0.88")
    args = parser.parse_args(argv)
    if len(args.base) != 2:
        parser.error("give --base twice: today's setup run two times")
    logs = args.base_log or [None, None]
    try:
        first, second = (load(path, log) for path, log in zip(args.base, logs, strict=True))
        verdict = compare(first, second, load(args.candidate, args.candidate_log), tolerance=args.tolerance,
                          peak_share=args.peak_share)
    except CannotCompare as exc:
        print(f"cannot compare: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(verdict, indent=2))
    return 0 if verdict["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
