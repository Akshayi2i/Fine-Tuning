"""scripts/count_empty_rows.py: empty vs stated training rows, by the gate's own classifier."""
from __future__ import annotations

import json

from scripts.count_empty_rows import count_file


def _row(answer: str, sections: str = "decl") -> dict:
    return {"sections": sections,
            "messages": [{"role": "user", "content": "x"},
                         {"role": "assistant", "content": answer}]}


def test_counts_empty_stated_and_groups(tmp_path):
    path = tmp_path / "epoch_1.jsonl"
    rows = [
        _row('{"carrier": "Acme"}', "decl"),   # stated
        _row("{}", "decl"),                     # empty
        _row("{}", "forms"),                    # empty
        _row('{"forms": [{"number": "CG0001"}]}', "forms"),  # stated
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    states, per_group = count_file(path, by_group=True)
    assert states["stated"] == 2 and states["empty"] == 2
    assert per_group[("decl", "empty")] == 1 and per_group[("forms", "stated")] == 1


def test_a_blank_line_is_skipped(tmp_path):
    path = tmp_path / "epoch_2.jsonl"
    path.write_text(json.dumps(_row("{}")) + "\n\n", encoding="utf-8")
    states, _ = count_file(path, by_group=False)
    assert states["empty"] == 1 and sum(states.values()) == 1
