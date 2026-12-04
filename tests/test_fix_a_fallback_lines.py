"""Fix A1 (review 2026-12-04): the lines read against _fallback.json can be trained, scored and served.

_fallback.json's model view held a part's line to the bundle's own name, ``_fallback``, so every gold of
commercial_package, mobile_homeowners, comprehensive_personal_liability, life and other - whose parts name
their real line - was refused at training, and a package's common read could name no part the merge finds.
"""

from __future__ import annotations

import copy
import json

import pytest

import common.model_view as model_view_module
from common.canonical import schema_label
from common.lob import adapter_lines, fallback_schema_lines, lob_lines, merge_line, schema_line
from common.schema_sections import group_names
from common.schemas import _schema_for_key, resolved_schema, schema_key
from data_pipeline.dataset_builder.policy_windows import (
    TargetReport,
    pages_to_read,
    plan_windows,
    window_target,
)

OWN_SCHEMA_LINES = ("auto", "bopgl", "boppr", "dwelling_fire", "gl", "health", "wc")


def _v(raw, page=1, parsed=None):
    return {"raw": raw, "parsed": raw if parsed is None else parsed, "page_ref": [page]}


def _gold(parts):
    """A two-page fallback-schema gold: declarations on page 1, a form on page 2."""
    return {
        "carrier": {"name": _v("ACME INSURANCE CO")},
        "named_insured": {"primary_name": _v("JOE'S DINER LLC")},
        "policy": {"policy_number": _v("PK-100200"), "effective_date": _v("01/01/2026")},
        "lob_parts": [{"part_id": f"part_{i}", "lob": line, "title": _v(title), "premium": _v(premium, 1, amount)}
                      for i, (line, title, premium, amount) in enumerate(parts, start=1)],
        "forms_and_endorsements": [{"form_number": _v("IL 00 17", 2), "title": _v("Common Policy Conditions", 2),
                                    "form_type": "endorsement"}],
    }


def _targets(gold, lob, pages=2):
    every, decl = pages_to_read(None, pages)
    out = []
    for plan in plan_windows(lob, every, decl, None):
        unpaged: list[str] = []
        out.append((plan, window_target(gold, lob, plan, TargetReport(), unpaged=unpaged)))
        assert unpaged == []
    return out


# --------------------------------------------------------------------------
# The model view
# --------------------------------------------------------------------------


def test_the_fallback_view_holds_a_part_to_the_real_line_names():
    lob = resolved_schema("policy", None, None)["$defs"]["LobPart"]["properties"]["lob"]
    assert "const" not in lob
    assert lob["enum"] == sorted(adapter_lines())
    assert "_fallback" not in lob["enum"]
    assert fallback_schema_lines() <= set(lob["enum"])
    assert {"gl", "wc", "auto", "boppr", "bopgl"} <= set(lob["enum"])


@pytest.mark.parametrize("line", OWN_SCHEMA_LINES)
def test_a_line_with_its_own_schema_keeps_its_view_byte_for_byte(line, monkeypatch):
    """Every slice of the seven trained lines' model view is what the old rule (the line's const) made."""
    for group in [None, *group_names(line)]:
        bundle = _schema_for_key(schema_key("policy", None, line, group))
        now = json.dumps(model_view_module.model_view(bundle))
        monkeypatch.setattr(model_view_module, "_part_line",
                            lambda lob: {"const": lob, "description": "Line of business of the part."})
        before = json.dumps(model_view_module.model_view(bundle))
        monkeypatch.undo()
        assert now == before, (line, group)
    assert resolved_schema("policy", None, line)["$defs"]["LobPart"]["properties"]["lob"]["const"] == line


# --------------------------------------------------------------------------
# Training targets
# --------------------------------------------------------------------------


@pytest.mark.parametrize("line", sorted(fallback_schema_lines()))
def test_every_window_of_a_fallback_line_builds(line):
    targets = _targets(_gold([(line, "Coverage Part", "$1,200", 1200)]), line)
    decl = next(t for plan, t in targets if plan.group == "decl")
    assert [part["lob"] for part in decl["lob_parts"]] == [line]
    forms = next(t for plan, t in targets if plan.group == "forms")
    assert forms["forms_and_endorsements"][0]["form_number"]["raw"] == "IL 00 17"


def test_a_package_common_gold_with_two_part_lines_builds():
    gold = _gold([("cgl", "Commercial General Liability Coverage Part", "$1,200", 1200),
                  ("workers_comp", "Workers Compensation", "$3,400", 3400)])
    decl = next(t for plan, t in _targets(gold, "commercial_package") if plan.group == "decl")
    # Each part in the spelling its view holds it to (cgl is gl), as scoring spells it.
    assert [part["lob"] for part in decl["lob_parts"]] == ["gl", "wc"]
    assert [p["lob"] for p in schema_label(gold, "policy", None, "commercial_package")["lob_parts"]] == ["gl", "wc"]


def test_a_part_named_fallback_is_still_refused():
    from common.canonical import CanonicalLabelError

    with pytest.raises(CanonicalLabelError, match="lob_parts"):
        _targets(_gold([("_fallback", "Coverage Part", "$1,200", 1200)]), "mobile_homeowners")


# --------------------------------------------------------------------------
# Serving: a package's common read finds its parts
# --------------------------------------------------------------------------


def test_a_package_merge_finds_the_parts_the_common_read_names():
    from serving.package.package_merge import merge_package
    from serving.package.types import PackageMap, PartResult

    def fv(raw, page, parsed=None):
        return {**_v(raw, page, parsed), "confidence": {"score": 0.9, "source": "vlm"}, "flagged": False}

    common = PartResult(line=None, schema_key="policy", pages=(1,), model="adapter", extraction={
        "carrier": {"name": fv("ACME INS CO", 1)}, "named_insured": {"primary_name": fv("JOE LLC", 1)},
        "policy": {"policy_number": fv("PK-1", 1)},
        "lob_parts": [{"part_id": "part_1", "lob": "gl", "title": fv("Commercial General Liability", 1),
                       "premium": fv("$1,200", 1, 1200)},
                      {"part_id": "part_2", "lob": "wc", "title": fv("Workers Compensation", 1),
                       "premium": fv("$3,400", 1, 3400)}],
        "forms_and_endorsements": [{"form_number": fv("IL 00 17", 1), "part": "part_1"}],
    })
    gl = PartResult(line="gl", schema_key="policy:gl", pages=(1, 2), model="adapter", extraction={
        "carrier": {"name": fv("ACME INS CO", 2)}, "policy": {"policy_number": fv("PK-1", 2)},
        "coverages": [{"coverage_id": "cov_1", "coverage_code": "GL_EACH_OCC", "coverage_name": fv("Each Occ", 2)}]})
    wc = PartResult(line="wc", schema_key="policy:wc", pages=(1, 3), model="adapter", extraction={
        "carrier": {"name": fv("ACME INS CO", 3)}, "policy": {"policy_number": fv("PK-1", 3)},
        "coverages": [{"coverage_id": "cov_1", "coverage_code": "WC_PART_ONE", "coverage_name": fv("Part One", 3)}]})
    pmap = PackageMap(page_count=3, lines=("gl", "wc"), pages_by_line={"gl": (2,), "wc": (3,)},
                      common_pages=(1,), declarations_page=1)
    read = merge_package(common, [gl, wc], pmap)
    parts = {p["lob"]: p for p in read.extraction["lob_parts"]}
    assert parts["gl"]["title"]["raw"] == "Commercial General Liability"
    assert parts["wc"]["premium"]["parsed"] == 3400
    assert read.extraction["forms_and_endorsements"][0]["part"] == parts["gl"]["part_id"]
    assert not [n for n in read.package_map.notes if "does not hold" in n]


# --------------------------------------------------------------------------
# One line, one name
# --------------------------------------------------------------------------


def test_statutory_disability_is_listed_once_as_health():
    from serving.package.package_map import confirm_choices

    assert "statutory_disability" not in adapter_lines()
    assert "statutory_disability" not in confirm_choices() and "health" in confirm_choices()
    assert schema_key("policy", None, "statutory_disability") == "policy:health"


@pytest.mark.parametrize(("spelling", "line"), [
    ("dfire", "dwelling_fire"), ("autob", "auto"), ("mhome", "mobile_homeowners"),
    ("cpkge", "commercial_package"), ("CPKGE", "commercial_package"), ("motorcyle", "motorcycle")])
def test_a_delivery_spelling_is_read_as_its_line(spelling, line):
    assert lob_lines(spelling) == {line}
    assert schema_line(spelling) == line
    assert schema_key("policy", None, spelling) == schema_key("policy", None, line)


def test_bop_is_still_a_business_owners_name_not_boppr():
    """A request naming the whole business-owners policy is told to send boppr or bopgl."""
    assert merge_line("bop") == "bop"


def test_a_requested_delivery_spelling_is_served():
    from serving.vllm_entrypoint import request_lob

    assert request_lob({"lob": "dfire"}) == "dwelling_fire"
    assert request_lob({"lob": "cpkge"}) == "commercial_package"


@pytest.mark.parametrize(("value", "line"), [
    ("cgl", "gl"), ("general_liability", "gl"), ("workers_comp", "wc"), ("classic_auto", "personal_auto"),
    ("statutory_disability", "health"), ("gl", "gl")])
def test_one_spelling_for_training_and_scoring(value, line):
    assert schema_line(value) == line
    assert schema_line([value, line]) == [line]
    gold = {"lob_parts": [{"part_id": "part_1", "lob": value}]}
    assert schema_label(copy.deepcopy(gold), "policy", None, line)["lob_parts"][0]["lob"] == line


def test_the_package_hint_reads_a_line_as_scoring_does():
    from serving.package.package_map import _canonical_hint

    notes: list[str] = []
    assert _canonical_hint(["cgl", "workers_comp"], adapter_lines(), notes) == ["gl", "wc"]
