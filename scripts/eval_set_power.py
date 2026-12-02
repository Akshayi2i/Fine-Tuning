"""How many REAL test policies each line of business needs for a score we can trust: no model, no GPU.

The frozen test set is small - 9 real policies on v4 - so its score has a wide one-sided lower bound (the gate's
own, decision 2026-10-26). A score with a wide bound cannot tell a real gain from noise. This reads an eval
report that was already produced and, per line of business, prints:

* the number of REAL test policies scored (``per_document_lines`` tells which line each is);
* their mean served_field_match and the spread (sample standard deviation) across policies;
* the measured one-sided lower bound on the mean (``evaluation.bootstrap.mean_lower_bound``, the gate's own);
* how many real policies that line would need for the lower bound to sit within 2, 3 and 5 points of the mean.

The projection is the standard sample-size formula for a one-sided normal bound, with the arithmetic shown:

    n = ceil( ( z * sd / gap ) ^ 2 )        z = the one-sided 95% normal quantile (~1.645)

It assumes the next policies vary about as much as these (the sd carries over); fewer are needed if cycle 3's
policies vary less. On v4's figures (9 policies, sd 0.188) it reproduces decision 2026-11-25 (review S7):
within 3 points ~107, within 2 ~241, within 5 ~39.

    python scripts/eval_set_power.py --version v4            # reads Blob (needs the AZURE_* settings)
    python scripts/eval_set_power.py --file report.json      # a downloaded eval report

Reads existing reports only; changes no gold, no score, nothing frozen. The number of real policies to require
per line is the user's to set (decision 2026-11-25; config FIDEON_REAL_TEST_POLICY_FLOOR, unset here).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from evaluation.gating import SERVED_FIELD_MATCH, real_test_policy_floor

#: The gaps between the mean and its one-sided lower bound to size for: "within 2, 3 and 5 points".
GAPS = (0.02, 0.03, 0.05)

#: The confidence of the one-sided lower bound, matching the gate's tier bound (evaluation.gating.TIER_CONFIDENCE).
CONFIDENCE = 0.95


def _z(confidence: float) -> float:
    """The one-sided normal quantile for ``confidence`` (1.6449 at 0.95)."""
    return statistics.NormalDist().inv_cdf(confidence)


def policies_needed(sd: float | None, gap: float, confidence: float = CONFIDENCE) -> int | None:
    """The real-policy count for a one-sided lower bound within ``gap`` of the mean: ``ceil((z*sd/gap)**2)``.

    ``None`` when the spread is unknown (one policy, no sd). ``0`` when there is no spread at all (every policy
    the same score): the bound is the mean at any size, so no more are needed.
    """
    if sd is None or gap <= 0:
        return None
    if sd <= 0:
        return 0
    return math.ceil((_z(confidence) * sd / gap) ** 2)


def _find(report: Any, key: str) -> dict[str, Any]:
    """The first ``key`` dict anywhere in a report (top level in an EvalReport; nested in a ``_from_blob`` list)."""
    if isinstance(report, dict) and isinstance(report.get(key), dict):
        return report[key]
    stack = [report]
    while stack:
        node = stack.pop(0)
        if isinstance(node, dict):
            if isinstance(node.get(key), dict):
                return node[key]
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return {}


def _weighted_mean(scores: list[float], weights: list[float]) -> float:
    total = sum(weights)
    if total <= 0:
        return statistics.fmean(scores) if scores else 0.0
    return sum(s * w for s, w in zip(scores, weights)) / total


def line_power(members: list[tuple[str, float, float]], confidence: float = CONFIDENCE,
               gaps: tuple[float, ...] = GAPS) -> dict[str, Any]:
    """One line's power: ``members`` are ``(source_id, served_field_match, weight)`` for its real policies."""
    from evaluation.bootstrap import mean_lower_bound

    scores = [s for _id, s, _w in members]
    weights = [w for _id, _s, w in members]
    n = len(scores)
    # The spread is per policy (one score each), as decision 2026-11-25 states it, so the projection is not
    # swayed by how many fields a policy happens to hold.
    sd = statistics.stdev(scores) if n >= 2 else None
    bound = mean_lower_bound(SERVED_FIELD_MATCH, scores, weights, confidence=confidence).lower if n else None
    mean = _weighted_mean(scores, weights)
    return {
        "policies": n,
        "mean": round(mean, 4),
        "sd": None if sd is None else round(sd, 4),
        "lower_bound": None if bound is None else round(bound, 4),
        "gap_now": None if bound is None else round(mean - bound, 4),
        "needed_within": {f"{gap:.2f}": policies_needed(sd, gap, confidence) for gap in gaps},
    }


def by_line(report: Any, confidence: float = CONFIDENCE, gaps: tuple[float, ...] = GAPS) -> dict[str, Any]:
    """Per line of business, and an ``all`` row pooling every real policy. Only real documents carry a
    per-document served score and a line, so synthetic twins never enter here."""
    scores = _find(report, "per_document").get(SERVED_FIELD_MATCH, {})
    weights = _find(report, "per_document_weights").get(SERVED_FIELD_MATCH, {})
    lines = _find(report, "per_document_lines")
    groups: dict[str, list[tuple[str, float, float]]] = defaultdict(list)
    pooled: list[tuple[str, float, float]] = []
    for source_id, score in scores.items():
        try:
            value = float(score)
        except (TypeError, ValueError):
            continue
        member = (source_id, value, float(weights.get(source_id, 1.0) or 1.0))
        groups[str(lines.get(source_id) or "unknown")].append(member)
        pooled.append(member)
    out = {lob: line_power(members, confidence, gaps)
           for lob, members in sorted(groups.items(), key=lambda kv: kv[0])}
    return {"all": line_power(pooled, confidence, gaps), **out} if pooled else {}


def render(summary: dict[str, Any], confidence: float = CONFIDENCE, gaps: tuple[float, ...] = GAPS,
           floor: int | None = None) -> str:
    z = _z(confidence)
    out = [f"Real test policies needed per line, for a one-sided {confidence:.0%} lower bound within a gap of "
           "the mean",
           f"  n = ceil( ( z * sd / gap ) ^ 2 ),  z = {z:.4f}  (one-sided {confidence:.0%})",
           "  real-policy floor: " + ("not set (decision 2026-11-25 review S7 - the number is the user's to "
                                       "set)" if floor is None else f"{floor} per line"),
           ""]
    header = f"  {'line':10} {'policies':>8} {'mean':>7} {'sd':>7} {'lower':>7} {'gap':>6}  " \
             + "  ".join(f"within {gap:.2f}" for gap in gaps)
    out.append(header)
    for lob, p in summary.items():
        needed = "  ".join(f"{str(p['needed_within'][f'{gap:.2f}']):>11}" for gap in gaps)
        sd = "n/a" if p["sd"] is None else f"{p['sd']:.3f}"
        lb = "n/a" if p["lower_bound"] is None else f"{p['lower_bound']:.3f}"
        gap_now = "n/a" if p["gap_now"] is None else f"{p['gap_now']:.3f}"
        out.append(f"  {lob:10} {p['policies']:>8} {p['mean']:>7.3f} {sd:>7} {lb:>7} {gap_now:>6}  {needed}")
    if floor is not None:
        short = [lob for lob, p in summary.items() if lob != "all" and p["policies"] < floor]
        out.append("")
        out.append(f"  below the floor of {floor}: " + (", ".join(short) if short else "none"))
    out.append("")
    out.append("  'within 0.03' is how many real policies that line needs for the lower bound to sit within 3 "
               "points of the mean, etc. It assumes the next policies vary about as much as these.")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--version", help="the release whose stored eval report to read, e.g. v4")
    source.add_argument("--file", help="a downloaded eval report (JSON)")
    parser.add_argument("--tenant", default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if args.file:
        report = json.loads(Path(args.file).read_text(encoding="utf-8"))
    else:
        from scripts.show_eval_errors import _from_blob

        report = _from_blob(args.version, args.tenant)
    summary = by_line(report)
    floor = real_test_policy_floor()
    if args.json:
        print(json.dumps({"real_test_policy_floor": floor, "by_line": summary}, indent=2, ensure_ascii=False))
    else:
        print(render(summary, floor=floor) if summary
              else "The report holds no per-document served scores on real documents, so there is nothing to "
                   "size. (A set of synthetic twins alone has no real reading - evaluation.gating.tier_evidence.)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
