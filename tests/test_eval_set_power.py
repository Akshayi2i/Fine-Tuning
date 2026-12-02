"""scripts/eval_set_power.py: how many real test policies each line needs for a trustworthy score.

The projection reproduces decision 2026-11-25 (review S7): on v4's figures (9 policies, sd 0.188) a one-sided
95% lower bound within 3 points of the mean needs ~107 real policies, within 2 ~241 (240 by the formula, which
the review rounds), within 5 ~39. Reads a report's files; nothing is re-run.
"""

from __future__ import annotations

import json

import pytest

from evaluation.gating import GateError, real_test_policy_floor
from scripts.eval_set_power import by_line, main, policies_needed, render

# Nine real policies, one line, mean 0.778 and sample sd exactly 0.188 (four high, four low, one at the mean).
SCORES = [0.966, 0.966, 0.966, 0.966, 0.590, 0.590, 0.590, 0.590, 0.778]


def test_the_projection_matches_the_s7_figures():
    # sd 0.188: within 3 points ~107, within 2 ~240 (S7 rounds to 241), within 5 ~39.
    assert policies_needed(0.188, 0.03) == 107
    assert policies_needed(0.188, 0.02) == 240
    assert policies_needed(0.188, 0.05) == 39


def test_the_projection_handles_no_spread_and_one_policy():
    assert policies_needed(None, 0.03) is None       # one policy: no sd to project from
    assert policies_needed(0.0, 0.03) == 0            # every policy the same: the bound is the mean already


def _report(lines: dict[str, str]) -> dict:
    """An eval report carrying per-document served scores, their lines and weights, as run_eval writes them."""
    sids = [f"p{i}" for i in range(len(SCORES))]
    return {
        "per_document": {"served_field_match": dict(zip(sids, SCORES))},
        "per_document_weights": {"served_field_match": {sid: 10.0 for sid in sids}},
        "per_document_lines": {sid: lines[sid] for sid in sids},
    }


def test_by_line_sizes_each_line_from_the_report():
    sids = [f"p{i}" for i in range(len(SCORES))]
    summary = by_line(_report({sid: "gl" for sid in sids}))
    gl = summary["gl"]
    assert gl["policies"] == 9
    assert gl["mean"] == 0.778 and gl["sd"] == 0.188
    assert gl["needed_within"]["0.03"] == 107 and gl["needed_within"]["0.02"] == 240
    assert gl["needed_within"]["0.05"] == 39
    # A measured lower bound, below the mean, from the gate's own bootstrap.
    assert gl["lower_bound"] is not None and gl["lower_bound"] <= gl["mean"]
    # The pooled "all" row is the whole real set.
    assert summary["all"]["policies"] == 9


def test_two_lines_are_sized_apart():
    sids = [f"p{i}" for i in range(len(SCORES))]
    # First five policies wc, last four bopgl.
    lines = {sid: ("wc" if i < 5 else "bopgl") for i, sid in enumerate(sids)}
    summary = by_line(_report(lines))
    assert summary["wc"]["policies"] == 5 and summary["bopgl"]["policies"] == 4
    assert summary["all"]["policies"] == 9


def test_the_command_prints_the_table_and_says_the_floor_is_unset(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("FIDEON_REAL_TEST_POLICY_FLOOR", raising=False)
    sids = [f"p{i}" for i in range(len(SCORES))]
    (tmp_path / "r.json").write_text(json.dumps(_report({sid: "gl" for sid in sids})), encoding="utf-8")
    assert main(["--file", str(tmp_path / "r.json"), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["real_test_policy_floor"] is None
    assert out["by_line"]["gl"]["needed_within"]["0.03"] == 107


def test_the_text_report_names_the_lines_below_a_set_floor():
    sids = [f"p{i}" for i in range(len(SCORES))]
    summary = by_line(_report({sid: "gl" for sid in sids}))
    text = render(summary, floor=50)
    assert "real-policy floor: 50 per line" in text
    assert "below the floor of 50: gl" in text
    assert "real-policy floor: not set" in render(summary, floor=None)


def test_the_floor_config_ships_unset_and_refuses_a_bad_value():
    assert real_test_policy_floor({}) is None
    assert real_test_policy_floor({"FIDEON_REAL_TEST_POLICY_FLOOR": "120"}) == 120
    with pytest.raises(GateError):
        real_test_policy_floor({"FIDEON_REAL_TEST_POLICY_FLOOR": "lots"})
    with pytest.raises(GateError):
        real_test_policy_floor({"FIDEON_REAL_TEST_POLICY_FLOOR": "-3"})
