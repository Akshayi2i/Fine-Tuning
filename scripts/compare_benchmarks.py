"""Compare a training benchmark with a speed switch on against today's setup run twice (time changes 7, 8, 9).

What it answers, in plain words:

* **Does the model learn the same?** Two runs of today's setup already differ a little, step by step
  (the GPU adds its own rounding). That difference is the *normal gap*. The run with the switch on must
  stay inside it: its loss, step by step, no further from the average of today's two runs than they are
  from each other, times ``--tolerance`` (1.5 by default: a chosen margin, not a measured one; one pair
  of today's runs measures the normal gap only roughly).
* **No steady drift?** (Added 2026-12-18 after the review of the 16 changes: the gap test alone weighs a
  steady push against random noise and can pass a small loss that is always a little higher.) The candidate's
  loss minus today's average, step by step, signed, averaged over every step: under no change it is about 0,
  give or take its standard error, which today's two runs measure. Neighbouring steps of one run lean the
  same way, so the error is read from block averages, not single steps (code review 2026-12-18: single steps
  made it too small and failed harmless runs): the steps are cut into blocks of ``--block-steps`` in a row
  (20 by default, so 10 blocks at 200 steps; never fewer than 5 blocks), today's step-by-step difference is
  averaged in each block, and the error is the spread of those block averages, times 0.87 as above, over the
  square root of the number of blocks. FAIL when that average is more than ``--drift-limit`` standard errors
  from 0 (3 by default: a chosen limit; with 10 blocks about 15 false alarms in 1,000 for a run that changes
  nothing, t-distribution with 9 degrees of freedom) AND further from 0 than ``--drift-floor`` of today's
  average loss.
* **The floor** (``--drift-floor``, 0.002 = 0.2% by default) is a judgement, not a measurement: a steady
  difference that small is not counted as a change. For scale, measured on 13 Dec 2026 (Training Records,
  speed test, 30 steps): today's loss was about 0.178, so the floor is about 0.0004, and two runs that
  should learn the same differed by 0.0007 to 0.0011 a step on average. The gap test uses it as well: the
  candidate's gap may always be as large as the floor.
* **Today's two runs identical at every step?** Then there is no measured noise, and the rule is the floor
  alone: PASS the loss tests only if the candidate's average signed difference and its gap both stay within
  it. (Until 2026-12-18 that case could not be compared, exit 2.)
* **Long enough?** At least ``--min-steps`` steps logged by all three runs (200 by default, the review's
  figure); a shorter comparison cannot be judged (exit 2).
* **Is it faster?** Its mean step time against today's (the slower of the two not counted for it).
* **Does it fit?** With ``--peak-share`` (0.88 for change 8): its peak memory under that share of the card.

Each run is a ``python -m training.train --benchmark-steps 200 ...`` on the pod, with the same seed
(``seed`` in the training config, 42) and the same rows in the same order; it writes ``benchmark.json``,
which names its ``logging.jsonl``. Copy each run's ``benchmark.json`` aside before the next one (they share a
folder). Exit code 0 = PASS, 1 = FAIL, 2 = the runs cannot be compared. Not checked here: answers on
validation documents (a benchmark run saves no adapter).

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
#: Standard errors the candidate's average signed difference may be from 0 (a chosen limit).
DRIFT_LIMIT = 3.0
#: Steps every run must have logged (the review of 2026-12-18: 200, not 30).
MIN_STEPS = 200
#: Spread of C - (A+B)/2 against A - B for a run that changes nothing: sqrt(1.5) / sqrt(2).
NO_CHANGE_RATIO = (1.5 ** 0.5) / (2 ** 0.5)
#: Steps in a row averaged together for the drift's standard error (neighbouring steps lean the same way).
BLOCK_STEPS = 20
#: Never fewer blocks than this, whatever the step count.
MIN_BLOCKS = 5
#: A steady difference, or a gap, under this share of today's average loss is not counted (a judgement).
DRIFT_FLOOR = 0.002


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


def blocks(values: list[float], block_steps: int = BLOCK_STEPS) -> list[list[float]]:
    """``values`` cut into runs of steps in a row: ``len // block_steps`` of them, never fewer than
    :data:`MIN_BLOCKS` (nor more than one a step), as equal as can be."""
    count = min(len(values), max(MIN_BLOCKS, len(values) // max(1, block_steps)))
    size, extra = divmod(len(values), count)
    cut, start = [], 0
    for i in range(count):
        end = start + size + (1 if i < extra else 0)
        cut.append(values[start:end])
        start = end
    return cut


def drift(first: dict[int, float], second: dict[int, float], candidate: dict[int, float],
          steps: list[int], limit: float = DRIFT_LIMIT, *, block_steps: int = BLOCK_STEPS,
          floor: float = DRIFT_FLOOR) -> dict[str, Any]:
    """The candidate's average signed difference from today's average, in standard errors measured by
    today's two runs from block averages. ``steady_drift`` when it is more than ``limit`` of them from 0
    and further from 0 than ``floor`` of today's average loss; with no measured noise (today's two runs
    identical), when it is further than the floor alone."""
    signed = [candidate[s] - (first[s] + second[s]) / 2 for s in steps]
    noise = [first[s] - second[s] for s in steps]
    mean_difference = statistics.fmean(signed)
    noise_blocks = [statistics.fmean(block) for block in blocks(noise, block_steps)]
    error = statistics.stdev(noise_blocks) * NO_CHANGE_RATIO / len(noise_blocks) ** 0.5
    floor_loss = floor * statistics.fmean((first[s] + second[s]) / 2 for s in steps)
    beyond_floor = abs(mean_difference) > floor_loss
    if error == 0:
        z = None
        steady = beyond_floor
    else:
        z = mean_difference / error
        steady = abs(z) > limit and beyond_floor
    return {"mean_signed_difference": round(mean_difference, 6), "standard_error": round(error, 6),
            "blocks": len(noise_blocks), "standard_errors_from_zero": None if z is None else round(z, 2),
            "limit": limit, "floor_loss": round(floor_loss, 6), "no_measured_noise": error == 0,
            "direction": "higher" if mean_difference > 0 else "lower" if mean_difference < 0 else "none",
            "steady_drift": steady}


def compare(first: dict[str, Any], second: dict[str, Any], candidate: dict[str, Any], *,
            tolerance: float = TOLERANCE, peak_share: float | None = None,
            drift_limit: float = DRIFT_LIMIT, min_steps: int = MIN_STEPS, block_steps: int = BLOCK_STEPS,
            drift_floor: float = DRIFT_FLOOR) -> dict[str, Any]:
    """The verdict and every number it rests on."""
    for run in (second, candidate):
        if run.get("steps") != first.get("steps") or run.get("corpus_version") != first.get("corpus_version"):
            raise CannotCompare(f"{run['path']} ran {run.get('steps')} steps on {run.get('corpus_version')}, "
                                f"{first['path']} {first.get('steps')} on {first.get('corpus_version')}")
        if run.get("rows_per_step") != first.get("rows_per_step"):
            raise CannotCompare(f"{run['path']} took {run.get('rows_per_step')} rows a step, "
                                f"{first['path']} {first.get('rows_per_step')}")
    steps = sorted(set(first["losses"]) & set(second["losses"]) & set(candidate["losses"]))
    if len(steps) < max(5, min_steps):
        raise CannotCompare(f"only {len(steps)} step(s) logged by all three runs; at least {max(5, min_steps)} "
                            "are needed (--benchmark-steps 200)")
    base = {s: (first["losses"][s] + second["losses"][s]) / 2 for s in steps}
    normal = mean_gap(first["losses"], second["losses"], steps)
    gap = mean_gap(candidate["losses"], base, steps)
    # If each run's step-to-step noise is independent and of one size s: A-B has spread s*sqrt(2), and
    # C-(A+B)/2, for a run that changes nothing, s*sqrt(1.5) - so on average 0.87 of the normal gap.
    # The floor: a gap under it always passes, so identical runs of today still give a rule.
    floor_loss = drift_floor * statistics.fmean(base.values())
    loss_ok = gap <= max(tolerance * normal, floor_loss)
    steady = drift(first["losses"], second["losses"], candidate["losses"], steps, drift_limit,
                   block_steps=block_steps, floor=drift_floor)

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
        "floor_loss": round(floor_loss, 6),
        "loss_inside_normal_gap": loss_ok,
        "drift": steady,
        "today_mean_step_seconds": base_seconds,
        "candidate_mean_step_seconds": seconds,
        "saved_share": round(1 - seconds / statistics.fmean(base_seconds), 4) if seconds and all(base_seconds)
        else None,
        "faster": faster,
    }
    passed = loss_ok and not steady["steady_drift"] and faster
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
    parser.add_argument("--drift-limit", type=float, default=DRIFT_LIMIT,
                        help="standard errors the average signed difference may be from 0")
    parser.add_argument("--min-steps", type=int, default=MIN_STEPS, help="steps every run must have logged")
    parser.add_argument("--block-steps", type=int, default=BLOCK_STEPS,
                        help="steps in a row averaged together for the drift's standard error")
    parser.add_argument("--drift-floor", type=float, default=DRIFT_FLOOR,
                        help="share of today's average loss under which a steady difference or gap is not counted")
    args = parser.parse_args(argv)
    if len(args.base) != 2:
        parser.error("give --base twice: today's setup run two times")
    logs = args.base_log or [None, None]
    try:
        first, second = (load(path, log) for path, log in zip(args.base, logs, strict=True))
        verdict = compare(first, second, load(args.candidate, args.candidate_log), tolerance=args.tolerance,
                          peak_share=args.peak_share, drift_limit=args.drift_limit,
                          min_steps=args.min_steps, block_steps=args.block_steps,
                          drift_floor=args.drift_floor)
    except CannotCompare as exc:
        print(f"cannot compare: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(verdict, indent=2))
    return 0 if verdict["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
