"""The OCR-page-reliability signal (calibration.features).

Computed and recorded for every field, but HELD OUT of the calibrator's fit
vector: a value read correctly off a garbled page's image and an invented one
share the same signature (agreement 0 on a reliability-0 page), so fitting on it
would let the calibrator auto-accept inventions. These tests pin that it is
computed, recorded, and still nameable by a stored calibrator - but not in
``feature_names()``. Backward compatible throughout: a calibrator fitted before
the signal existed still loads and reads only its own vector.
"""

from __future__ import annotations

from calibration.features import (
    OBSERVATIONAL_FEATURES,
    FieldFeatures,
    build_features,
    cited_page_reliability,
    refresh_text_features,
)

# Clean, >=30-token page text: no noise, ordinary word lengths -> reliability ~1.0.
CLEAN_PAGE = (
    "Commercial General Liability Declarations. Named Insured Acme Manufacturing "
    "Company LLC. Policy Number CPP1234567. Each Occurrence Limit is one million "
    "dollars and the General Aggregate Limit is two million dollars. Premium shown "
    "in the schedule attached to this policy form on the declarations page."
)
# Replacement-character soup: noise ratio well over the bar -> garbled -> 0.0.
GARBLED_PAGE = " ".join(["abcd�"] * 40)


# --- cited_page_reliability -------------------------------------------------

def test_no_page_text_is_none_not_zero():
    assert cited_page_reliability([1], None) is None
    assert cited_page_reliability([1], {}) is None


def test_a_clean_cited_page_reads_near_one():
    r = cited_page_reliability([1], {1: CLEAN_PAGE})
    assert r is not None and r > 0.9


def test_a_garbled_cited_page_reads_zero():
    assert cited_page_reliability([1], {1: GARBLED_PAGE}) == 0.0


def test_the_worst_cited_page_decides():
    # One clean, one garbled page, both cited: the value is only as good as the
    # worst page it leaned on.
    assert cited_page_reliability([1, 2], {1: CLEAN_PAGE, 2: GARBLED_PAGE}) == 0.0


def test_uncited_pages_are_ignored():
    # The value cites page 1 (clean); page 2 is garbled but not cited.
    r = cited_page_reliability([1], {1: CLEAN_PAGE, 2: GARBLED_PAGE})
    assert r is not None and r > 0.9


def test_cited_pages_too_short_to_judge_give_none():
    assert cited_page_reliability([1], {1: "Acme LLC"}) is None


def test_non_integer_page_refs_are_skipped():
    # A bad ref must not crash; with no usable cited page the signal is absent.
    assert cited_page_reliability(["not-a-page", None], {1: CLEAN_PAGE}) is None
    # A mix still reads the usable one.
    assert cited_page_reliability(["x", 1], {1: GARBLED_PAGE}) == 0.0


# --- named_values / feature_names -------------------------------------------

def test_the_pair_is_observational_not_in_the_fit_vector():
    # Held out of the fitted vector: a new calibrator must not learn on it.
    names = FieldFeatures.feature_names()
    assert "ocr_page_reliability" not in names
    assert "ocr_page_reliability_present" not in names
    # But recorded and nameable by a stored calibrator, so an experiment that
    # fitted it still loads and predicts.
    assert OBSERVATIONAL_FEATURES == ("ocr_page_reliability", "ocr_page_reliability_present")
    known = FieldFeatures.known_feature_names()
    assert "ocr_page_reliability" in known and "ocr_page_reliability_present" in known
    values = FieldFeatures(field_path="x", field_type="money", value="1").named_values()
    assert "ocr_page_reliability" in values and "ocr_page_reliability_present" in values


def test_a_stored_calibrator_that_names_the_held_back_pair_still_predicts():
    from calibration.feature_calibrator import FieldTypeCalibrator

    # An experiment fitted the signal before it was held back; it must still load
    # and predict, reading the pair from named_values().
    cal = FieldTypeCalibrator(
        field_type="money",
        feature_names=["min_logprob", "ocr_page_reliability", "ocr_page_reliability_present"],
        weights=[1.0, 0.5, 0.25], bias=0.0, instances=500,
    )
    f = build_features(field_path="premium", value="100", logprobs=[-0.1],
                       document={}, page_ref=[1], page_texts={1: GARBLED_PAGE})
    assert 0.0 <= cal.predict(f) <= 1.0


def test_absent_reliability_reads_neutral_with_presence_off():
    values = FieldFeatures(field_path="x", field_type="money", value="1",
                           ocr_page_reliability=None).named_values()
    assert values["ocr_page_reliability"] == 0.5
    assert values["ocr_page_reliability_present"] == 0.0


def test_present_reliability_reads_through_with_presence_on():
    values = FieldFeatures(field_path="x", field_type="money", value="1",
                           ocr_page_reliability=0.0).named_values()
    assert values["ocr_page_reliability"] == 0.0
    assert values["ocr_page_reliability_present"] == 1.0


# --- build_features wiring --------------------------------------------------

def test_build_features_scores_a_garbled_cited_page():
    f = build_features(field_path="premium", value="Acme", logprobs=[-0.1],
                       document={}, page_ref=[1], page_texts={1: GARBLED_PAGE})
    assert f.ocr_page_reliability == 0.0
    assert f.named_values()["ocr_page_reliability_present"] == 1.0


def test_build_features_image_only_leaves_it_absent():
    f = build_features(field_path="premium", value="Acme", logprobs=[-0.1],
                       document={}, page_ref=[1], page_texts=None)
    assert f.ocr_page_reliability is None


def test_a_null_value_has_no_reliability():
    f = build_features(field_path="premium", value=None, logprobs=[],
                       document={}, page_ref=[], page_texts={1: CLEAN_PAGE})
    assert f.is_null
    assert f.ocr_page_reliability is None


def test_refresh_fills_reliability_when_page_text_arrives():
    # Built image-only (absent), then the cited page's OCR arrives garbled.
    f = build_features(field_path="premium", value="Acme", logprobs=[-0.1],
                       document={}, page_ref=[1], page_texts=None)
    assert f.ocr_page_reliability is None
    refresh_text_features(f, {1: GARBLED_PAGE})
    assert f.ocr_page_reliability == 0.0


def test_refresh_leaves_a_null_absent():
    f = build_features(field_path="premium", value=None, logprobs=[],
                       document={}, page_ref=[], page_texts=None)
    refresh_text_features(f, {1: CLEAN_PAGE})
    assert f.ocr_page_reliability is None


# --- backward compatibility (the v4 calibrator must be unaffected) ----------

def test_a_calibrator_without_the_new_feature_still_predicts():
    from calibration.feature_calibrator import FieldTypeCalibrator

    # Fitted before the feature existed: names only its own vector.
    old = FieldTypeCalibrator(field_type="money", feature_names=["min_logprob"],
                              weights=[1.0], bias=0.0, instances=500)
    f = build_features(field_path="premium", value="100", logprobs=[-0.1],
                       document={}, page_ref=[1], page_texts={1: CLEAN_PAGE})
    p = old.predict(f)
    assert 0.0 <= p <= 1.0


def test_an_old_stored_calibrator_still_loads():
    from calibration.feature_calibrator import CalibratorSet

    payload = {
        "release_id": "v4", "serving_format": "bf16",
        "calibrators": {
            "money": {
                "field_type": "money", "method": "logistic", "enforced": True,
                "bias": 0.0, "instances": 500, "positive_rate": 0.5,
                "weights": {"min_logprob": 1.0, "ocr_agreement": 2.0},
            }
        },
    }
    cs = CalibratorSet.from_dict(payload)
    assert cs.calibrators["money"].feature_names == ["min_logprob", "ocr_agreement"]
