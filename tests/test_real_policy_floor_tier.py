"""FT-02 follow-up: a line below the real-policy floor cannot be reported at production tier.

The floor ships UNSET (FIDEON_REAL_TEST_POLICY_FLOOR, evaluation.gating.real_test_policy_floor), so by default
the tier is decided exactly as before. Once the user sets it, a line of business with fewer real test policies
than the floor caps the release at INTERIM and is named in the tier reasons (decision 2026-11-25 review S7).

Synthetic metrics only; no model, no pod.
"""

from __future__ import annotations

from evaluation.gating import promotion_gate, release_tier, tier_evidence
from tests.test_decision_gate_served_tier import _metrics

FLOOR_ENV = "FIDEON_REAL_TEST_POLICY_FLOOR"

#: High and tight served scores: point 0.95 and a one-sided bound at 0.95 (identical values), so the tier is
#: production on quality alone and only the floor can change it.
PROD_SERVED = [0.95] * 40
PROD_METRICS = {"served_field_match": 0.95}


def test_without_a_floor_a_thin_line_is_still_production(monkeypatch):
    monkeypatch.delenv(FLOOR_ENV, raising=False)
    ev = tier_evidence(PROD_METRICS, PROD_SERVED, real_policies_by_line={"wc": 1, "gl": 50})
    assert ev.tier == "production"
    assert not any("floor" in r for r in ev.reasons)


def test_a_set_floor_caps_a_thin_line_to_interim_and_names_it(monkeypatch):
    monkeypatch.setenv(FLOOR_ENV, "10")
    ev = tier_evidence(PROD_METRICS, PROD_SERVED, real_policies_by_line={"wc": 1, "gl": 50})
    assert ev.tier == "interim"
    assert any("line wc" in r and "floor of 10" in r for r in ev.reasons)
    # gl is above the floor, so it is not named.
    assert not any("line gl" in r for r in ev.reasons)


def test_a_set_floor_with_every_line_above_it_stays_production(monkeypatch):
    monkeypatch.setenv(FLOOR_ENV, "10")
    ev = tier_evidence(PROD_METRICS, PROD_SERVED, real_policies_by_line={"wc": 12, "gl": 50})
    assert ev.tier == "production"


def test_the_gate_applies_the_floor_end_to_end(monkeypatch):
    monkeypatch.setenv(FLOOR_ENV, "10")
    result = promotion_gate(_metrics(served_field_match=0.95), None,
                            served_documents=PROD_SERVED, real_policies_by_line={"wc": 2, "gl": 50})
    assert result.passed            # the gate still passes on quality
    assert result.tier == "interim"  # but not production: wc is under the floor
    assert any("line wc" in r for r in result.tier_evidence.reasons)


def test_release_tier_passes_the_floor_through(monkeypatch):
    monkeypatch.setenv(FLOOR_ENV, "10")
    assert release_tier(PROD_METRICS, served_documents=PROD_SERVED, real_policies_by_line={"wc": 1}) == "interim"
    monkeypatch.delenv(FLOOR_ENV, raising=False)
    assert release_tier(PROD_METRICS, served_documents=PROD_SERVED, real_policies_by_line={"wc": 1}) == "production"
