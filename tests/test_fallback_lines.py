"""Lines read against _fallback.json and still trained, scored apart and served by the adapter
(configs/shared/fallback_lines.yaml, decision 2026-12-03): commercial_package - whose own file is in the older
self-contained shape - and the lines with no schema (mobile_homeowners, comprehensive_personal_liability, life,
other), each its own line, with its own score."""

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

FALLBACK = {"commercial_package", "mobile_homeowners", "comprehensive_personal_liability", "life", "other"}


def test_the_shipped_list_names_the_five_lines_and_their_other_spellings():
    assert fallback_schema_lines() == FALLBACK
    assert merge_line("mobile_home") == "mobile_homeowners"
    assert merge_line("CPL") == "comprehensive_personal_liability"
    assert merge_line("comprehensive_personal_Liability") == "comprehensive_personal_liability"
    assert merge_line(["cpl", "comprehensive_personal_liability"]) == ["comprehensive_personal_liability"]
    assert merge_line("gl") == "gl" and merge_line("watercraft") == "ocean_marine"     # the merges that were


@pytest.mark.parametrize("lob", sorted(FALLBACK) + ["mobile_home", "cpl"])
def test_each_is_one_line_of_its_own_read_against_the_fallback(lob):
    line = single_line(lob)
    assert line in FALLBACK and lob_lines(lob) == {line}
    assert schema_key("policy", None, lob) == "policy"                  # _fallback.json
    assert is_common_model("policy", None, lob)
    assert schema_version("policy", None, [lob]) == schema_version("policy", None, None)
    assert reads_fallback_schema(lob) and line in adapter_lines()


def test_commercial_package_reads_the_fallback_though_a_file_of_its_own_exists():
    assert "commercial_package" in known_lines()                         # its file is still in the folder
    assert schema_key("policy", None, "commercial_package") == "policy"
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

    for line in FALLBACK:
        assert is_gate(f"line:{line}")
    assert not is_gate("line:underwater_basket_weaving")


def test_the_label_reader_takes_the_fallback_overlay_for_them():
    from evaluation.metrics.unseen_labels import common_model_aliases

    fallback = common_model_aliases("other")
    for lob in ("commercial_package", "cpl", "gl, auto"):
        assert common_model_aliases(lob) == fallback
    assert common_model_aliases("gl") != fallback
