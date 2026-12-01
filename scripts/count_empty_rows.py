"""Count 'empty' vs 'stated' training rows in a corpus epoch file.

A training row (one group of fields over one window of pages) whose target states no value is an
'empty' row - it teaches the model "nothing here for this group on these pages" and still costs a full
read of its pages. This counts their share, so a later decision on training a fraction of them
(speed/cost review #12) rests on a number, not a guess. No GPU, seconds per file.

    python -m scripts.count_empty_rows /workspace/staging/<corpus>/train/epoch_1.jsonl
    python -m scripts.count_empty_rows path/to/epoch_1.jsonl path/to/epoch_2.jsonl --by-group

The target_state classifier is the gate's own (evaluation.validation_sample.target_state), so 'empty'
means exactly what the pipeline means by it.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from evaluation.validation_sample import target_state


def _group(row: dict) -> str:
    return str(row.get("sections") or row.get("task") or "unknown")


def count_file(path: Path, by_group: bool) -> tuple[Counter, Counter]:
    """Return (overall state counter, (group,state) counter) for one jsonl file."""
    states: Counter = Counter()
    per_group: Counter = Counter()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            state = target_state(row)
            states[state] += 1
            if by_group:
                per_group[(_group(row), state)] += 1
    return states, per_group


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Count empty vs stated training rows in epoch file(s).")
    parser.add_argument("files", nargs="+", help="one or more epoch .jsonl files")
    parser.add_argument("--by-group", action="store_true", help="also break the share down per field group")
    args = parser.parse_args(argv)

    total: Counter = Counter()
    groups: Counter = Counter()
    for name in args.files:
        path = Path(name)
        if not path.is_file():
            print(f"not a file: {path}", file=sys.stderr)
            return 2
        states, per_group = count_file(path, args.by_group)
        total.update(states)
        groups.update(per_group)
        print(f"{path.name}: {dict(states)}")

    rows = sum(total.values())
    if not rows:
        print("no rows read")
        return 1
    empty = total.get("empty", 0)
    print(f"\nTOTAL {rows} rows: "
          f"empty {empty} ({empty / rows:.1%}), "
          f"stated {total.get('stated', 0)} ({total.get('stated', 0) / rows:.1%}), "
          f"unknown {total.get('unknown', 0)}")
    if args.by_group:
        print("\nper group (empty share):")
        names = sorted({g for g, _ in groups})
        for g in names:
            e, s = groups.get((g, "empty"), 0), groups.get((g, "stated"), 0)
            n = e + s + groups.get((g, "unknown"), 0)
            print(f"  {g}: {e}/{n} empty ({e / n:.1%})" if n else f"  {g}: 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
