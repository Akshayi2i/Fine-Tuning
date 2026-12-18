"""Time change 13 (2026-12-18): the golden eval reads the test once, image_only alone, and the gate
still flags what that leaves unmeasured (user, 2026-12-18)."""

from __future__ import annotations

import pytest

from evaluation import golden_eval
from evaluation.gating import promotion_gate
from tests.test_image_only_invention import _fake_extract, _golden

pytestmark = pytest.mark.shipped_test_reading


def test_shipped_the_test_is_read_once_in_the_mode_production_reads():
    assert golden_eval.golden_modes() == ("image_only",)
    assert golden_eval.run_to_run_check() is False


def test_each_document_is_read_once_and_nothing_twice(monkeypatch):
    calls: list[tuple[str, str, str]] = []
    _fake_extract(monkeypatch, calls)
    triples = golden_eval.evaluate([_golden("p1"), _golden("p2")], object(), object(), "/tmp")
    assert [(c[0], c[1]) for c in calls] == [("p1", "image_only"), ("p2", "image_only")]
    assert [m["modality_mode"] for _e, _g, m in triples] == ["image_only", "image_only"]


def test_made_up_values_are_still_measured_on_the_frozen_page_text(monkeypatch):
    from evaluation.run_eval import build_report

    _fake_extract(monkeypatch, [], image_only_number="ZZ-404-9")
    triples = golden_eval.evaluate([_golden()], object(), object(), "/tmp")
    metrics = build_report("v1", triples).gate_metrics()
    # 1 invented of the image_only reading's 2 checked values (every mode read: 1 of 6).
    assert metrics["hallucination_rate"] == pytest.approx(1 / 2)
    assert "ocr_arbitration_accuracy" not in metrics and "real_ocr_plus_image_accuracy" not in metrics
    assert "run_to_run_agreement" not in metrics


def test_the_gate_plans_and_keeps_only_those_readings():
    from evaluation.reading_cache import FIRST

    planned = golden_eval.planned_readings([_golden("p1"), _golden("p2")], golden_eval.gate_settings())
    assert planned == [("p1", "image_only", FIRST), ("p2", "image_only", FIRST)]


def test_reading_one_way_is_another_yardstick(monkeypatch):
    from evaluation.run_eval import yardstick_settings

    assert yardstick_settings()["golden_modes"] == ["image_only"]
    monkeypatch.setattr(golden_eval, "golden_modes", lambda: golden_eval.GOLDEN_MODES)
    assert "golden_modes" not in yardstick_settings()          # reports made before keep their fingerprint


def test_the_three_it_leaves_out_are_named():
    off = golden_eval.switched_off_metrics()
    assert set(off) == {"real_ocr_plus_image_accuracy", "ocr_arbitration_accuracy", "run_to_run_agreement"}
    assert all("time change 13" in why for why in off.values())


def test_the_gate_flags_each_even_with_no_baseline_that_measured_it():
    measured = {"field_exact_match": 0.9, "field_normalized_match": 0.9, "image_only_accuracy": 0.9,
                "hallucination_rate": 0.01, "served_field_match": 0.9}
    result = promotion_gate(dict(measured), None, switched_off=golden_eval.switched_off_metrics(),
                            require_all_measured=False)
    for name in ("real_ocr_plus_image_accuracy", "ocr_arbitration_accuracy", "run_to_run_agreement"):
        assert name in result.failed_gates
        assert sum(1 for gate, _ in result.blocks if gate == name) == 1
    assert any("time change 13" in reason for reason in result.blocking_reasons)


def test_a_metric_measured_after_all_is_not_flagged():
    metrics = {"field_exact_match": 0.9, "field_normalized_match": 0.9, "run_to_run_agreement": 0.97}
    result = promotion_gate(metrics, None, switched_off={"run_to_run_agreement": "off"}, require_all_measured=False)
    assert "run_to_run_agreement" not in result.failed_gates


def test_without_the_setting_all_three_are_read_and_nothing_is_switched_off(monkeypatch):
    import common.config

    real = common.config.training_config

    def unset(name):
        cfg = real(name)
        evaluation = dict(cfg["evaluation"])
        evaluation.pop("golden_modes", None)
        evaluation["run_to_run_check"] = True
        return {**cfg, "evaluation": evaluation}

    monkeypatch.setattr(common.config, "training_config", unset)
    assert golden_eval.golden_modes() == golden_eval.GOLDEN_MODES
    assert golden_eval.switched_off_metrics() == {}


@pytest.mark.parametrize(("value", "message"), [
    ("image_only", "a list"),
    ([], "a list"),
    (["image_only", "pdf"], "names"),
    (["ocr_plus_image"], "leaves out image_only"),
])
def test_a_setting_the_gate_cannot_read_by_is_refused(monkeypatch, value, message):
    import common.config

    real = common.config.training_config
    monkeypatch.setattr(common.config, "training_config",
                        lambda name: {**real(name), "evaluation": {**real(name)["evaluation"], "golden_modes": value}})
    with pytest.raises(golden_eval.GoldenEvalError, match=message):
        golden_eval.golden_modes()
