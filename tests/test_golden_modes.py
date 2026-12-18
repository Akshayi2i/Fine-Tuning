"""Time change 13, part only (2026-12-18, after the review of the 16 changes): the golden eval reads every
test policy in image_only and a second time for run_to_run_agreement; ocr_plus_image and noisy_ocr_image
each on a deterministic quarter. The full version (image_only once) stays possible by setting
``golden_modes: [image_only]`` and ``run_to_run_check: false``; the gate then still flags what that leaves
unmeasured (user, 2026-12-18)."""

from __future__ import annotations

import pytest

from evaluation import golden_eval
from evaluation.gating import promotion_gate
from tests.test_image_only_invention import _fake_extract, _golden

pytestmark = pytest.mark.shipped_test_reading

# With the shares at 0.25 (the deterministic subsets, golden_eval.in_share): p1 is read in image_only alone,
# p6 also in ocr_plus_image, p15 also in noisy_ocr_image, p19 in all three.
DOCS = ("p1", "p6", "p15", "p19")


def _full_version(monkeypatch):
    """The full version of change 13, as shipped earlier on 18 Dec: image_only once."""
    import common.config

    real = common.config.training_config

    def full(name):
        cfg = real(name)
        return {**cfg, "evaluation": {**cfg["evaluation"], "golden_modes": ["image_only"],
                                      "run_to_run_check": False}}

    monkeypatch.setattr(common.config, "training_config", full)


def test_shipped_every_mode_is_read_the_text_routes_on_a_quarter_and_the_repeat_on_every_policy():
    assert golden_eval.golden_modes() == golden_eval.GOLDEN_MODES
    assert golden_eval.run_to_run_check() is True
    assert golden_eval.run_to_run_share() == 1.0
    assert golden_eval.golden_ocr_share() == 0.25
    assert golden_eval.golden_noisy_share() == 0.25
    assert golden_eval.switched_off_metrics() == {}


def test_each_policy_is_read_in_image_only_and_twice_and_in_the_text_routes_on_its_share(monkeypatch):
    calls: list[tuple[str, str, str]] = []
    _fake_extract(monkeypatch, calls)
    golden_eval.evaluate([_golden(d) for d in DOCS], object(), object(), "/tmp", in_flight=1)
    read = sorted((c[0], c[1]) for c in calls)
    assert sorted(set(read)) == sorted([
        ("p1", "image_only"),
        ("p6", "ocr_plus_image"), ("p6", "image_only"),
        ("p15", "noisy_ocr_image"), ("p15", "image_only"),
        ("p19", "ocr_plus_image"), ("p19", "noisy_ocr_image"), ("p19", "image_only"),
    ])
    # The second reading (windows reversed) of every policy, in image_only.
    repeats = sorted(c[0] for c in calls if c[2] == "reversed")
    assert repeats == sorted(DOCS)
    assert all(c[1] == "image_only" for c in calls if c[2] == "reversed")


def test_the_gate_plans_and_keeps_those_readings():
    from evaluation.reading_cache import FIRST, REPEAT

    planned = golden_eval.planned_readings([_golden(d) for d in DOCS], golden_eval.gate_settings())
    assert planned == [
        ("p1", "image_only", FIRST), ("p1", "image_only", REPEAT),
        ("p6", "ocr_plus_image", FIRST), ("p6", "image_only", FIRST), ("p6", "image_only", REPEAT),
        ("p15", "noisy_ocr_image", FIRST), ("p15", "image_only", FIRST), ("p15", "image_only", REPEAT),
        ("p19", "ocr_plus_image", FIRST), ("p19", "noisy_ocr_image", FIRST), ("p19", "image_only", FIRST),
        ("p19", "image_only", REPEAT),
    ]


def test_the_text_and_picture_share_is_part_of_the_yardstick(monkeypatch):
    from evaluation.run_eval import yardstick_settings

    assert yardstick_settings()["golden_ocr_share"] == 0.25
    assert "golden_modes" not in yardstick_settings()
    monkeypatch.setattr(golden_eval, "golden_ocr_share", lambda: 1.0)
    assert "golden_ocr_share" not in yardstick_settings()      # reports made before keep their fingerprint


def test_two_reports_on_different_text_and_picture_shares_are_not_compared():
    from evaluation.run_eval import yardstick_difference

    record = {"tenant_id": "default", "frozen_at": "t", "frozen_from_corpus": "c", "scoring_fingerprint": "f",
              "eval_set_size": 74}
    why = yardstick_difference({**record, "golden_ocr_share": 1.0}, {**record, "golden_ocr_share": 0.25},
                               "default")
    assert why and "golden_ocr_share" in why


def test_made_up_values_of_a_policy_read_in_image_only_alone_are_still_measured(monkeypatch):
    from evaluation.run_eval import build_report

    _fake_extract(monkeypatch, [], image_only_number="ZZ-404-9")
    triples = golden_eval.evaluate([_golden("p1")], object(), object(), "/tmp", run_to_run=False)
    metrics = build_report("v1", triples).gate_metrics()
    # p1 is outside both quarters: only its image_only reading, 1 invented of its 2 checked values.
    assert metrics["hallucination_rate"] == pytest.approx(1 / 2)


def test_the_full_version_reads_once_in_image_only_alone(monkeypatch):
    _full_version(monkeypatch)
    calls: list[tuple[str, str, str]] = []
    _fake_extract(monkeypatch, calls)
    golden_eval.evaluate([_golden("p1"), _golden("p19")], object(), object(), "/tmp", in_flight=1)
    assert [(c[0], c[1]) for c in calls] == [("p1", "image_only"), ("p19", "image_only")]


def test_the_full_version_names_the_three_it_leaves_out(monkeypatch):
    _full_version(monkeypatch)
    off = golden_eval.switched_off_metrics()
    assert set(off) == {"real_ocr_plus_image_accuracy", "ocr_arbitration_accuracy", "run_to_run_agreement"}
    assert all("time change 13" in why for why in off.values())


def test_the_gate_flags_each_even_with_no_baseline_that_measured_it(monkeypatch):
    _full_version(monkeypatch)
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


@pytest.mark.parametrize("value", [0, -0.1, 1.5, "a quarter"])
def test_a_text_and_picture_share_out_of_range_is_refused(monkeypatch, value):
    import common.config

    real = common.config.training_config
    monkeypatch.setattr(common.config, "training_config",
                        lambda name: {**real(name), "evaluation": {**real(name)["evaluation"],
                                                                   "golden_ocr_share": value}})
    with pytest.raises(golden_eval.GoldenEvalError, match="golden_ocr_share"):
        golden_eval.golden_ocr_share()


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


def test_the_label_check_reads_every_document_in_ocr_plus_image_whatever_the_test_share(monkeypatch):
    """orchestration.label_noise reads every train document with ocr_share=1.0 (code review 2026-12-18):
    under the shipped 0.25 the same call without it would read p6 and p19 alone."""
    calls: list[tuple[str, str, str]] = []
    _fake_extract(monkeypatch, calls)
    documents = [_golden(d) for d in DOCS]
    golden_eval.evaluate(documents, object(), object(), "/tmp", modes=("ocr_plus_image",), run_to_run=False,
                         ocr_share=1.0, in_flight=1)
    assert sorted(c[0] for c in calls) == sorted(DOCS)
    calls.clear()
    golden_eval.evaluate(documents, object(), object(), "/tmp", modes=("ocr_plus_image",), run_to_run=False,
                         in_flight=1)
    assert sorted(c[0] for c in calls) == ["p19", "p6"]
