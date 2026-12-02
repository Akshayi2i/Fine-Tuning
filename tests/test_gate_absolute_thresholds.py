"""FT-03: a config-set ceiling on hallucination_rate and floor on run_to_run_agreement.

Both ship UNSET (decision 2026-10-24): while unset the two metrics are held to non-inferiority with the
promoted release alone, exactly as before, and the decision report says the bound is "not set". Once the user
sets a number through config, a candidate over the ceiling (or under the floor) fails the gate. Each guard is
shown red once by the thing it guards being absent (the unset cases) and present (the set cases).

Synthetic metrics only; no model, no pod.
"""

from __future__ import annotations

import pytest

from evaluation.gating import (
    AWAITING_ABSOLUTE_THRESHOLD,
    PILOT_FLOORS,
    GateError,
    absolute_floors,
    configured_thresholds,
    promotion_gate,
)
from tests.test_decision_gate_served_tier import _metrics

CEILING_ENV = "FIDEON_HALLUCINATION_RATE_CEILING"
FLOOR_ENV = "FIDEON_RUN_TO_RUN_AGREEMENT_FLOOR"


def test_the_two_metrics_ship_unset_so_the_floor_table_is_unchanged():
    assert set(AWAITING_ABSOLUTE_THRESHOLD) == {"hallucination_rate", "run_to_run_agreement"}
    assert "hallucination_rate" not in PILOT_FLOORS and "run_to_run_agreement" not in PILOT_FLOORS
    assert configured_thresholds({}) == {}
    assert absolute_floors({}) == PILOT_FLOORS


def test_while_unset_a_high_hallucination_rate_still_passes_on_non_inferiority():
    # First release, every other floor cleared, no ceiling set: a 50% invented rate and a 10% agreement
    # are not blocked - exactly today's behaviour, which the two bounds are meant to end.
    result = promotion_gate(_metrics(hallucination_rate=0.50, run_to_run_agreement=0.10), None)
    assert result.passed
    assert "hallucination_rate" not in result.failed_gates
    assert "run_to_run_agreement" not in result.failed_gates


def test_a_set_ceiling_blocks_a_candidate_over_it():
    floors = absolute_floors({CEILING_ENV: "0.02"})
    assert floors["hallucination_rate"] == 0.02
    over = promotion_gate(_metrics(hallucination_rate=0.03), None, floors=floors)
    assert not over.passed and "hallucination_rate" in over.failed_gates
    under = promotion_gate(_metrics(hallucination_rate=0.01), None, floors=floors)
    assert "hallucination_rate" not in under.failed_gates


def test_a_set_floor_blocks_a_candidate_under_it():
    floors = absolute_floors({FLOOR_ENV: "0.98"})
    assert floors["run_to_run_agreement"] == 0.98
    under = promotion_gate(_metrics(run_to_run_agreement=0.97), None, floors=floors)
    assert not under.passed and "run_to_run_agreement" in under.failed_gates
    over = promotion_gate(_metrics(run_to_run_agreement=0.99), None, floors=floors)
    assert "run_to_run_agreement" not in over.failed_gates


def test_the_config_feeds_the_default_gate(monkeypatch):
    # No floors= argument: the gate reads the config itself through absolute_floors().
    monkeypatch.setenv(CEILING_ENV, "0.02")
    blocked = promotion_gate(_metrics(hallucination_rate=0.05), None)
    assert not blocked.passed and "hallucination_rate" in blocked.failed_gates


def test_a_bad_threshold_is_refused_not_ignored():
    with pytest.raises(GateError):
        configured_thresholds({CEILING_ENV: "high"})
    with pytest.raises(GateError):
        configured_thresholds({FLOOR_ENV: "1.5"})
    with pytest.raises(GateError):
        configured_thresholds({CEILING_ENV: "-0.1"})


def test_the_report_says_the_bound_is_not_set_while_unset():
    result = promotion_gate(_metrics(hallucination_rate=0.01, run_to_run_agreement=0.99), None)
    report = result.report()
    assert "ceiling not set" in report
    assert "floor not set" in report
