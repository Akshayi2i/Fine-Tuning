"""Lines read against _fallback.json and still trained, scored apart and served by the adapter
(configs/shared/fallback_lines.yaml, decision 2026-12-03): the lines with no schema (comprehensive_personal_liability,
life, other), each its own line, with its own score. Since 2026-12-10 (decision Akshay) commercial_package has a
schema of its own again (the _fallback.json envelope plus the common-model blocks its answer keys fill) and
mobile_homeowners reads homeowners.json while staying a line of its own (common.schemas.SHARED_SCHEMA_LINES)."""

from __future__ import annotations

import json

import pytest

from common.lob import (
    adapter_lines,
    fallback_schema_lines,
    known_lines,
    lob_lines,
    merge_line,
    reads_fallback_schema,
    single_line,
)
from common.schemas import is_common_model, schema_key, schema_version
from serving.release_router import ServedRelease, ServingPlan, UnservedDocType

FALLBACK = {"comprehensive_personal_liability", "life", "other"}


def test_the_shipped_list_names_the_three_lines_and_their_other_spellings():
    assert fallback_schema_lines() == FALLBACK
    assert merge_line("mobile_home") == merge_line("mobile_homeowners") == "mobile_homeowners"
    assert merge_line("CPL") == "comprehensive_personal_liability"
    assert merge_line("comprehensive_personal_Liability") == "comprehensive_personal_liability"
    assert merge_line(["cpl", "comprehensive_personal_liability"]) == ["comprehensive_personal_liability"]
    assert merge_line("gl") == "gl" and merge_line("watercraft") == "ocean_marine"     # the merges that were


@pytest.mark.parametrize("lob", sorted(FALLBACK) + ["cpl"])
def test_each_is_one_line_of_its_own_read_against_the_fallback(lob):
    line = single_line(lob)
    assert line in FALLBACK and lob_lines(lob) == {line}
    assert schema_key("policy", None, lob) == "policy"                  # _fallback.json
    assert is_common_model("policy", None, lob)
    assert schema_version("policy", None, [lob]) == schema_version("policy", None, None)
    assert reads_fallback_schema(lob) and line in adapter_lines()


def test_commercial_package_reads_its_own_schema_and_mobile_homes_the_homeowners_file():
    """2026-12-10 (decision Akshay): the package schema is the _fallback.json envelope plus the
    common-model blocks the cycle-3 package answer keys fill (locations, buildings, rating rows ...)."""
    from common.schemas import load_schema

    assert "commercial_package" in known_lines() and "commercial_package" in adapter_lines()
    assert schema_key("policy", None, "commercial_package") == "policy:commercial_package"
    assert is_common_model("policy", None, "commercial_package") and not reads_fallback_schema("commercial_package")
    package, fallback = load_schema("policy", None, "commercial_package"), load_schema("policy", None, None)
    assert set(fallback["properties"]) < set(package["properties"])
    assert {"locations", "buildings", "rating_exposures"} <= set(package["properties"])
    assert not package.get("fideon:coverage_code_names")                 # a package's codes are several lines'
    # Mobile homes: the homeowners FILE, a line of their own (detected, scored and split apart).
    homeowners, mobile = load_schema("policy", None, "homeowners"), load_schema("policy", None, "mobile_home")
    assert schema_key("policy", None, "mobile_home") == "policy:mobile_homeowners"
    assert single_line("Mobile_Home") == "mobile_homeowners" and "mobile_homeowners" in adapter_lines()
    assert not reads_fallback_schema("mobile_homeowners") and is_common_model("policy", None, "mobile_homeowners")
    assert mobile["fideon:lob"] == "mobile_homeowners" and mobile["fideon:schema_of"] == "homeowners"
    assert mobile["properties"] == homeowners["properties"]
    assert mobile["fideon:coverage_code_names"] == homeowners["fideon:coverage_code_names"]
    from common.model_view import code_meaning
    for code in homeowners["fideon:coverage_code_names"]:
        assert code_meaning(code, "mobile_homeowners") == code_meaning(code, "homeowners")
    assert schema_key("policy", None, "gl") == "policy:gl"               # a line with its own schema is unchanged
    assert not reads_fallback_schema("gl")


def test_a_package_no_line_and_an_unknown_line_read_the_fallback_but_are_no_line_of_the_adapter():
    for lob in (["gl", "auto"], None, "underwater_basket_weaving"):
        assert reads_fallback_schema(lob)
    assert single_line(["gl", "auto"]) is None and single_line(None) is None
    assert "underwater_basket_weaving" not in adapter_lines()


def test_training_keeps_the_fallback_lines_and_leaves_out_packages_and_no_line():
    from training.corpus_view import _filter_rows

    rows = [{"doc_type": "policy", "lob": lob, "source_id": str(i)} for i, lob in enumerate(
        ["gl", "commercial_package", "cpl", "other", ["gl", "auto"], None, "underwater_basket_weaving"])]
    kept, dropped = _filter_rows("\n".join(json.dumps(r) for r in rows))
    assert [row["lob"] for _line, row in kept] == ["gl", "commercial_package", "cpl", "other"]
    assert dropped == 3


def test_one_adapter_trains_the_fallback_lines_beside_the_common_model_lines():
    from common.adapter import AdapterError, assert_one_output_shape

    assert_one_output_shape(["gl", "wc", "commercial_package", "mobile_homeowners", "life"])
    with pytest.raises(AdapterError, match="two output shapes"):
        assert_one_output_shape(["commercial_package", "management_liability"])


def _plan(*lines: str) -> ServingPlan:
    return ServingPlan(release=ServedRelease(release_id="v5", base_model="b", merged_model="m",
                                             doc_types=("policy",), lines=lines, served_as="lora_on_base"))


def test_a_release_that_trained_a_fallback_line_reads_it_and_packages_and_no_line_on_request():
    plan = _plan("gl", "commercial_package", "other")
    assert plan.route("policy", "commercial_package").release is plan.release
    assert plan.route("policy", "other").release is plan.release
    assert plan.route("policy", "gl").release is plan.release
    # A package is read against _fallback.json: the release learned that shape.
    assert plan.route("policy", ["gl", "auto"]).release is plan.release
    # No line: still never routed unasked; asked, the release reads it.
    with pytest.raises(UnservedDocType):
        plan.route("policy", None)
    routed = plan.route("policy", None, allow_fallback=True)
    assert routed.release is plan.release and not routed.lob_fallback_used
    # A fallback line it did not train on goes to the base model, flagged, as any untrained line.
    untrained = plan.route("policy", "cpl")
    assert untrained.release is None and untrained.lob_fallback_used


def test_a_release_that_trained_no_fallback_line_leaves_them_to_the_base_model():
    plan = _plan("gl", "wc")                                             # v4's kind of release
    for lob in ("commercial_package", ["gl", "auto"]):
        routed = plan.route("policy", lob)
        assert routed.release is None and routed.lob_fallback_used
    routed = plan.route("policy", None, allow_fallback=True)
    assert routed.release is None and routed.lob_fallback_used


def test_a_request_may_name_them_and_their_other_spellings():
    from serving.vllm_entrypoint import ServingError, request_lob

    assert request_lob({"lob": "cpl"}) == "comprehensive_personal_liability"
    assert request_lob({"lob": "Mobile_Home"}) == "mobile_homeowners"
    assert request_lob({"lob": "commercial_package"}) == "commercial_package"
    with pytest.raises(ServingError, match="no canonical policy schema"):
        request_lob({"lob": "underwater_basket_weaving"})


def test_each_fallback_line_is_a_gate_of_its_own():
    from evaluation.gating import is_gate

    for line in FALLBACK | {"commercial_package", "mobile_homeowners"}:
        assert is_gate(f"line:{line}")
    assert not is_gate("line:underwater_basket_weaving")


def test_the_label_reader_takes_the_fallback_overlay_for_them():
    from evaluation.metrics.unseen_labels import common_model_aliases

    fallback = common_model_aliases("other")
    for lob in ("cpl", "gl, auto"):
        assert common_model_aliases(lob) == fallback
    assert common_model_aliases("gl") != fallback
    assert common_model_aliases("commercial_package") != fallback        # its own schema since 2026-12-10


def test_the_fallback_does_not_require_an_insurer_and_a_line_schema_still_does():
    """2026-12-10 (decision Akshay): a policy read against _fallback.json may print no insurer anywhere (the
    cycle-3 NYC life policy schedule); every line schema still requires one."""
    from common.schemas import required_fields, validator_for

    assert "carrier" not in required_fields("policy", None, "life")
    assert "carrier" not in required_fields("policy", None, None)
    for line in ("gl", "homeowners", "commercial_package"):
        assert "carrier" in required_fields("policy", None, line)
    no_insurer = {"named_insured": {"primary_name": {"raw": "Odette Mowbray", "parsed": "Odette Mowbray",
                                                     "confidence": {"score": 1.0, "source": "vlm"}, "page_ref": [1]}},
                  "policy": {"policy_number": {"raw": "4240075412", "parsed": "4240075412",
                                               "confidence": {"score": 1.0, "source": "vlm"}, "page_ref": [1]}}}
    assert not [e.message for e in validator_for("policy", lob="life").iter_errors(no_insurer)
                if "carrier" in e.message]
    assert any("carrier" in e.message for e in validator_for("policy", lob="gl").iter_errors(no_insurer))
