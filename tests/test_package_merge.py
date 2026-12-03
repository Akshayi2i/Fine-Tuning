"""The package merge (serving.package.package_merge): the common read and the part reads made one canonical
JSON - common fields kept, one lob_parts entry per line, every line item tagged with its part, ids unique.

Canned extractions shaped as serving returns them (enveloped, system fields, every key); no model.
"""

from __future__ import annotations

import copy

import pytest

from serving.package.package_merge import (
    FLAG_PART_NOT_MERGED,
    merge_package,
    package_summary,
    part_tables,
)
from serving.package.types import (
    FLAG_PACKAGE_FALLBACK,
    FLAG_PART_FAILED,
    FLAG_PART_INVALID,
    PackageMap,
    PartResult,
)


def fv(value, page=1):
    return {"raw": str(value), "parsed": value, "confidence": {"score": 0.9, "source": "vlm"},
            "page_ref": [page], "flagged": False}


def served(doc, line, page_count=6):
    """``doc`` as extract serves it: system fields and every key of the line's schema."""
    from common.canonical import with_system_fields
    from serving.pipeline import _every_key

    return _every_key(with_system_fields(copy.deepcopy(doc), page_count=page_count, lob=line,
                                         source_file_name="pkg.pdf"), "policy", None, line)


def header(insured="Main Street Bakery LLC"):
    return {"carrier": {"name": fv("Acme Mutual")}, "named_insured": {"primary_name": fv(insured)},
            "policy": {"policy_number": fv("CPP 100"), "effective_date": fv("01/01/2026"),
                       "expiration_date": fv("01/01/2027")}}


def common_doc():
    return served({
        **header(),
        "premium": {"total": fv(5000)},
        "lob_parts": [{"part_id": "part_1", "lob": "gl", "title": fv("Commercial General Liability Coverage Part")},
                      {"part_id": "part_2", "lob": "property", "premium": fv(3000)}],
        "forms_and_endorsements": [{"form_number": fv("IL 00 17"), "edition_date": fv("11/98")}],
        # The declarations' terrorism line, which the property part reads too.
        "coverages": [{"coverage_id": "cov_1", "coverage_code": "PROP_TERRORISM", "part": "part_2",
                       "limits": []}],
    }, None)


def gl_doc():
    return served({
        **header(),
        "producer": {"agency_name": fv("Smith Agency", 1)},
        "locations": [{"unit_id": "loc_1", "location_number": fv(1, 3)}],
        "coverages": [
            {"coverage_id": "cov_1", "coverage_code": "GL_EACH_OCC", "applies_to": ["loc_1"], "limits": []},
            {"coverage_id": "cov_2", "coverage_code": "GL_GEN_AGG", "limits": []},
        ],
        "rating_exposures": [{"class_code": fv("41677", 4), "location_ref": "loc_1"}],
        "forms_and_endorsements": [{"form_number": fv("IL 00 17"), "edition_date": fv("11/98")},
                                   {"form_number": fv("CG 00 01", 3), "edition_date": fv("04/13", 3)}],
    }, "gl")


def property_doc():
    return served({
        **header(insured="Main St Bakery"),
        "locations": [{"unit_id": "loc_1", "location_number": fv(1, 5)},
                      {"unit_id": "loc_2", "location_number": fv(2, 5)}],
        "buildings": [{"unit_id": "bldg_1", "location_ref": "loc_2", "building_number": fv(1, 5)}],
        "coverages": [{"coverage_id": "cov_1", "coverage_code": "PROP_BLDG", "applies_to": ["bldg_1"], "limits": []},
                      {"coverage_id": "cov_2", "coverage_code": "PROP_TERRORISM", "limits": []}],
        "deductibles": [{"deductible_type": "flat", "amount": fv(1000, 5)}],
    }, "property")


def package_map(lines=("gl", "property")):
    pages = {"gl": (3, 4), "property": (5, 6), "epli": (6,), "life": (5,)}
    return PackageMap(page_count=6, lines=tuple(lines), pages_by_line={ln: pages[ln] for ln in lines},
                      common_pages=(1, 2), declarations_page=1, flags=("package:map_flag",))


def part(line, extraction, pages=None, **kw):
    from common.schemas import schema_key

    return PartResult(line=line, schema_key=schema_key("policy", None, line), pages=pages or (1, 3, 4),
                      extraction=extraction, model="base", **kw)


def merged_default():
    return merge_package(part(None, common_doc(), (1, 2)),
                         [part("gl", gl_doc()), part("property", property_doc(), (1, 5, 6))], package_map())


def test_the_canned_part_answers_are_valid_against_their_schemas():
    """The fixtures are real answers: a flag in the tests below is the merge's finding, not the fixture's."""
    from common.schemas import iter_validation_errors

    assert list(iter_validation_errors(gl_doc(), "policy", None, "gl")) == []
    assert list(iter_validation_errors(property_doc(), "policy", None, "property")) == []
    assert list(iter_validation_errors(common_doc(), "policy", None, None)) == []


def test_lob_parts_one_entry_per_line_with_the_common_reads_details():
    out = merged_default().extraction
    parts = out["lob_parts"]
    assert [(p["part_id"], p["lob"]) for p in parts] == [("part_1", "gl"), ("part_2", "property")]
    assert parts[0]["title"]["raw"] == "Commercial General Liability Coverage Part"
    assert parts[1]["premium"]["parsed"] == 3000
    assert out["policy"]["is_package"] is True


def test_every_line_item_is_tagged_with_its_part_and_ids_are_unique():
    out = merged_default().extraction
    by_code = {c["coverage_code"]: c for c in out["coverages"]}
    assert by_code["GL_EACH_OCC"]["part"] == "part_1"
    assert by_code["GL_GEN_AGG"]["part"] == "part_1"
    assert by_code["PROP_BLDG"]["part"] == "part_2"
    for table in ("coverages", "locations", "buildings", "rating_exposures"):
        assert all(row.get("part") in ("part_1", "part_2") for row in out[table]), table
    ids = [c["coverage_id"] for c in out["coverages"]]
    assert ids == [f"cov_{i}" for i in range(1, len(ids) + 1)]
    units = [r["unit_id"] for t in ("locations", "buildings") for r in out[t]]
    assert len(units) == len(set(units))
    assert [r["unit_id"] for r in out["locations"]] == ["loc_1", "loc_2", "loc_3"]
    assert [r["part"] for r in out["locations"]] == ["part_1", "part_2", "part_2"]


def test_references_stay_within_their_part():
    out = merged_default().extraction
    locs = {r["unit_id"]: r for r in out["locations"]}
    gl_cov = next(c for c in out["coverages"] if c["coverage_code"] == "GL_EACH_OCC")
    assert [locs[i]["part"] for i in gl_cov["applies_to"]] == ["part_1"]
    building = out["buildings"][0]
    # The property part's loc_2 (location 2) is loc_3 in the merged document.
    assert building["location_ref"] == "loc_3" and locs["loc_3"]["location_number"]["parsed"] == 2
    bldg_cov = next(c for c in out["coverages"] if c["coverage_code"] == "PROP_BLDG")
    assert bldg_cov["applies_to"] == [building["unit_id"]]
    assert out["rating_exposures"][0]["location_ref"] == "loc_1"


def test_common_values_are_never_overwritten_and_gaps_are_filled_with_a_note():
    read = merged_default()
    out = read.extraction
    assert out["named_insured"]["primary_name"]["raw"] == "Main Street Bakery LLC"
    assert out["producer"]["agency_name"]["raw"] == "Smith Agency"
    notes = read.package_map.notes
    assert any("producer" in n and "taken from the gl part" in n for n in notes)
    assert any("named_insured.primary_name reads differently in the property part" in n for n in notes)


def test_a_row_the_common_read_and_a_part_both_hold_is_the_parts():
    out = merged_default().extraction
    terror = [c for c in out["coverages"] if c["coverage_code"] == "PROP_TERRORISM"]
    assert len(terror) == 1 and terror[0]["part"] == "part_2"


def test_whole_policy_forms_gain_only_what_the_common_read_lacks():
    out = merged_default().extraction
    forms = {f["form_number"]["raw"]: f for f in out["forms_and_endorsements"]}
    assert set(forms) == {"IL 00 17", "CG 00 01"}
    assert "part" not in forms["IL 00 17"]               # the whole policy's: no part guessed
    assert forms["CG 00 01"]["part"] == "part_1"


def test_rows_with_no_part_in_the_common_model_are_kept_untagged_and_noted():
    read = merged_default()
    deductibles = read.extraction["deductibles"]
    assert len(deductibles) == 1 and "part" not in deductibles[0]
    assert any("property part's deductibles rows carry no part" in n for n in read.package_map.notes)


def test_flags_and_review():
    read = merged_default()
    assert read.needs_review is True
    assert read.flags[0] == FLAG_PACKAGE_FALLBACK
    assert "package:map_flag" in read.flags
    assert FLAG_PART_INVALID not in read.flags and FLAG_PART_FAILED not in read.flags
    assert [p.line for p in read.parts] == [None, "gl", "property"]


def test_the_merged_output_carries_every_key_of_the_fallback_and_each_line():
    from common.schemas import load_schema

    out = merged_default().extraction
    for line in (None, "gl", "property"):
        missing = set(load_schema("policy", None, line)["properties"]) - set(out) - {"fideon:provenance"}
        # text_sections is the full-text tier's, filled after the fields.
        assert missing <= {"text_sections"}, (line, missing)
    assert out["document"]["source_file_name"] == "pkg.pdf"


def test_a_failed_part_is_flagged_and_the_rest_kept():
    failed = PartResult(line="property", schema_key="policy:property", pages=(1, 5, 6), extraction=None,
                        model="base", flags=(FLAG_PART_FAILED,), error="PipelineError: no window read")
    read = merge_package(part(None, common_doc(), (1, 2)), [part("gl", gl_doc()), failed], package_map())
    assert FLAG_PART_FAILED in read.flags
    out = read.extraction
    assert [p["lob"] for p in out["lob_parts"]] == ["gl", "property"]   # the line is still the package's
    assert not any(c["coverage_code"] == "PROP_BLDG" for c in out["coverages"])
    assert not out["buildings"]
    # The common read's terrorism row named the property part: it stays, re-pointed to part_2.
    terror = next(c for c in out["coverages"] if c["coverage_code"] == "PROP_TERRORISM")
    assert terror["part"] == "part_2"
    assert any("property part was not read" in n for n in read.package_map.notes)


def test_an_invalid_part_is_flagged_and_kept():
    bad = property_doc()
    bad["named_insured"]["primary_name"]["confidence"]["source"] = "guess"
    read = merge_package(part(None, common_doc(), (1, 2)), [part("gl", gl_doc()), part("property", bad)],
                         package_map())
    assert FLAG_PART_INVALID in read.flags
    prop = next(p for p in read.parts if p.line == "property")
    assert FLAG_PART_INVALID in prop.flags
    assert any(c["coverage_code"] == "PROP_BLDG" for c in read.extraction["coverages"])
    assert any("property part fails its schema" in n for n in read.package_map.notes)


def test_a_failed_common_read_takes_the_common_sections_from_the_parts():
    common = PartResult(line=None, schema_key="policy", pages=(1, 2), extraction=None, model="base",
                        flags=(FLAG_PART_FAILED,), error="boom")
    read = merge_package(common, [part("gl", gl_doc()), part("property", property_doc())], package_map())
    out = read.extraction
    assert out["named_insured"]["primary_name"]["raw"] == "Main Street Bakery LLC"   # the first part's
    assert out["carrier"]["name"]["raw"] == "Acme Mutual"
    assert FLAG_PART_FAILED in read.flags


def test_parts_mode_merges_with_no_common_read():
    read = merge_package(None, [part("gl", gl_doc()), part("property", property_doc())], package_map())
    assert [p.line for p in read.parts] == ["gl", "property"]
    assert read.extraction["policy"]["policy_number"]["raw"] == "CPP 100"
    assert [p["part_id"] for p in read.extraction["lob_parts"]] == ["part_1", "part_2"]


def test_a_part_of_a_line_off_the_common_model_is_kept_unmerged():
    from common.schemas import is_common_model

    assert not is_common_model("policy", None, "epli")
    epli = PartResult(line="epli", schema_key="policy:epli", pages=(1, 6), extraction={"policy": {}},
                      model="base")
    read = merge_package(part(None, common_doc(), (1, 2)), [part("gl", gl_doc()), epli],
                         package_map(("gl", "epli")))
    assert FLAG_PART_NOT_MERGED in read.flags
    assert next(p for p in read.parts if p.line == "epli").extraction == {"policy": {}}
    assert [p["lob"] for p in read.extraction["lob_parts"]] == ["gl", "epli"]


def test_a_no_schema_line_part_reads_the_fallback_and_merges():
    life = served({**header(), "coverages": [{"coverage_id": "cov_1", "coverage_code": "DEATH_BENEFIT",
                                             "limits": []}]}, "life")
    read = merge_package(part(None, common_doc(), (1, 2)), [part("gl", gl_doc()), part("life", life)],
                         package_map(("gl", "life")))
    assert FLAG_PART_INVALID not in read.flags
    cov = next(c for c in read.extraction["coverages"] if c["coverage_code"] == "DEATH_BENEFIT")
    assert cov["part"] == "part_2"


def test_a_reference_to_no_row_is_dropped_and_noted():
    gl = gl_doc()
    gl["coverages"][1]["applies_to"] = ["loc_9"]
    read = merge_package(part(None, common_doc(), (1, 2)), [part("gl", gl)], package_map(("gl",)))
    agg = next(c for c in read.extraction["coverages"] if c["coverage_code"] == "GL_GEN_AGG")
    assert agg["applies_to"] == []
    assert any("reference(s) naming no row" in n for n in read.package_map.notes)


def test_a_common_part_reference_to_a_line_the_map_lacks_is_dropped():
    common = common_doc()
    common["lob_parts"].append({"part_id": "part_3", "lob": "auto"})
    common["coverages"].append({"coverage_id": "cov_2", "coverage_code": "AUTO_LIAB", "part": "part_3",
                                "limits": []})
    read = merge_package(part(None, common, (1, 2)), [part("gl", gl_doc())], package_map(("gl",)))
    auto = next(c for c in read.extraction["coverages"] if c["coverage_code"] == "AUTO_LIAB")
    assert "part" not in auto
    assert any("'auto' the package map does not hold" in n for n in read.package_map.notes)


def test_the_merge_does_not_change_the_reads():
    gl = gl_doc()
    before = copy.deepcopy(gl)
    merge_package(part(None, common_doc(), (1, 2)), [part("gl", gl)], package_map(("gl",)))
    assert gl == before


def test_part_tables_are_read_from_the_common_model():
    tables = part_tables()
    assert {"coverages", "locations", "buildings", "vehicles", "drivers", "rating_exposures",
            "forms_and_endorsements", "premium.items"} <= tables
    assert not {"deductibles", "interested_parties", "rating_modifiers", "additional_fields"} & tables


def test_package_summary_is_json_safe():
    import json

    summary = package_summary(merged_default())
    json.dumps(summary)
    gl = next(p for p in summary["parts"] if p["line"] == "gl")
    assert gl["part_id"] == "part_1" and gl["rows"]["coverages"] == 2 and gl["compare"] is False
    assert summary["map"]["lines"] == ["gl", "property"]


@pytest.mark.parametrize("line", ["gl", "property"])
def test_each_part_of_the_merged_output_validates_against_its_line(line):
    """The merged document cut back to one part (its rows, the common sections) is valid on that line's
    schema: the merge breaks no row it carries."""
    from common.schemas import iter_validation_errors, load_schema

    out = merged_default().extraction
    pid = {p["lob"]: p["part_id"] for p in out["lob_parts"]}[line]
    allowed = set(load_schema("policy", None, line)["properties"])
    cut = {k: v for k, v in out.items() if k in allowed}
    cut["lob_parts"] = [p for p in out["lob_parts"] if p["part_id"] == pid]
    for table in ("coverages", "locations", "buildings", "rating_exposures"):
        if table in cut:
            cut[table] = [r for r in cut[table] if r.get("part") == pid]
    cut["forms_and_endorsements"] = [f for f in cut["forms_and_endorsements"] if f.get("part") in (None, pid)]
    cut["policy"] = {**cut["policy"], "is_package": False}
    assert list(iter_validation_errors(cut, "policy", None, line)) == []
