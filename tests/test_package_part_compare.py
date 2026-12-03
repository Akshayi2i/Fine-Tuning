"""The package part model comparison (evaluation/package_part_compare.py, scripts/compare_package_part_models.py):
base vs adapter per part, against reviewed golds where they exist, as the quality gate scores a read.

Package results are built by the real merge and served-output code (``merge_package`` + ``package_output``)
from canned answers, so the comparison reads exactly what the worker and the test server save. No model, no
GPU, no real data.
"""

from __future__ import annotations

import copy
import json

import pytest

from evaluation import package_part_compare as ppc
from serving.package.types import PackageMap, PartResult


def fv(value, page=1):
    return {"raw": str(value), "parsed": value, "confidence": {"score": 0.9, "source": "vlm"},
            "page_ref": [page], "flagged": False}


def served(doc, line, name="pkg.pdf"):
    """``doc`` as extract serves it: system fields and every key of the line's schema."""
    from common.canonical import with_system_fields
    from serving.pipeline import _every_key

    return _every_key(with_system_fields(copy.deepcopy(doc), page_count=6, lob=line, source_file_name=name),
                      "policy", None, line)


HEADER = {"carrier": {"name": fv("Acme Mutual")}, "named_insured": {"primary_name": fv("Main Street Bakery LLC")},
          "policy": {"policy_number": fv("CPP 100")}}


def cov(code, limit_type, amount, page=3):
    return {"coverage_code": code, "limits": [{"limit_type": limit_type, "amount": fv(amount, page)}]}


def gl_answer(*coverages):
    rows = [{"coverage_id": f"cov_{i}", **row} for i, row in enumerate(coverages, 1)]
    return served({**HEADER, "locations": [{"unit_id": "loc_1", "location_number": fv(1, 3)}], "coverages": rows},
                  "gl")


def property_answer(amount):
    return served({**HEADER, "locations": [{"unit_id": "loc_1", "location_number": fv(1, 5)}],
                   "coverages": [{"coverage_id": "cov_1", **cov("PROP_BLDG", "per_location", amount, 5)}]},
                  "property")


def common_answer(name="pkg.pdf", lines=("gl", "property")):
    return served({**HEADER, "lob_parts": [{"part_id": f"part_{i}", "lob": ln} for i, ln in enumerate(lines, 1)]},
                  None, name)


#: The reviewed gl part: three coverages.
GL_GOLD = {"locations": [{"location_number": 1}],
           "coverages": [{"coverage_code": "GL_EACH_OCC", "limits": [{"limit_type": "per_occurrence", "amount": 1000000}]},
                         {"coverage_code": "GL_GEN_AGG", "limits": [{"limit_type": "aggregate", "amount": 2000000}]},
                         {"coverage_code": "GL_PERS_ADV", "limits": [{"limit_type": "per_occurrence", "amount": 1000000}]}]}
PROPERTY_GOLD = {"locations": [{"location_number": 1}],
                 "coverages": [{"coverage_code": "PROP_BLDG", "limits": [{"limit_type": "per_location", "amount": 600000}]}]}
COMMON_GOLD = {"carrier": {"name": "Acme Mutual"}, "named_insured": {"primary_name": "Main Street Bakery LLC"},
               "policy": {"policy_number": "CPP 999"}}

# Base: each occurrence right, aggregate wrong, personal & advertising missing, medical expense invented.
GL_BASE = (cov("GL_EACH_OCC", "per_occurrence", 1000000), cov("GL_GEN_AGG", "aggregate", 3000000),
           cov("GL_MED_EXP", "per_person", 5000))
# Adapter: each occurrence wrong, aggregate right, personal & advertising right.
GL_ADAPTER = (cov("GL_EACH_OCC", "per_occurrence", 500000), cov("GL_GEN_AGG", "aggregate", 2000000),
              cov("GL_PERS_ADV", "per_occurrence", 1000000))


def package_result(*, gl_base=GL_BASE, gl_adapter=GL_ADAPTER, property_base=500000, property_adapter=600000,
                   name="pkg.pdf", base_fails=(), adapter_fails=(), layout="server", extra=None):
    """A saved package result under part model ``both``, from the real merge and served output."""
    from common.schemas import schema_key
    from serving.lob_detection.decide import package_output
    from serving.lob_detection.types import LobDecision
    from serving.package.package_merge import merge_package

    lines = ("gl", "property") + ((extra[0],) if extra else ())
    answers = {"gl": (gl_answer(*gl_base), gl_answer(*gl_adapter)),
               "property": (property_answer(property_base), property_answer(property_adapter))}
    if extra:
        answers[extra[0]] = extra[1:]
    pages = {"gl": (1, 3, 4), "property": (1, 5, 6)}

    def part(line):
        base, adapter = answers[line]
        compare = {"model": "adapter", "adapter": "v4", "extraction": None if line in adapter_fails else adapter,
                   "error": "TimeoutError: adapter read" if line in adapter_fails else None, "flags": []}
        failed = line in base_fails
        return PartResult(line=line, schema_key=schema_key("policy", None, line), pages=pages.get(line, (1, 6)),
                          extraction=None if failed else base, model="base", compare=compare,
                          error="RuntimeError: base read" if failed else None,
                          flags=("package:part_failed",) if failed else ())

    package_map = PackageMap(page_count=6, lines=lines, pages_by_line={ln: pages.get(ln, (6,))[1:] for ln in lines},
                             common_pages=(1, 2), declarations_page=1)
    common = PartResult(line=None, schema_key=schema_key("policy", None, None), pages=(1, 2),
                        extraction=common_answer(name, lines), model="base")
    read = merge_package(common, [part(line) for line in lines], package_map)
    output = package_output(read, LobDecision(lob=list(lines), source="text", package=True, package_lines=lines))
    output = json.loads(json.dumps(output, default=str))      # as saved: JSON
    if layout == "worker":
        return {"job_id": "job-123", "status": "done", "final": True, "output": output}
    return {"job": "job-123", "document": name, "package_read": True, **output}


def golds(**over):
    return ppc.PackageGolds(name="pkg", common=over.get("common", COMMON_GOLD),
                            parts=over.get("parts", {"gl": GL_GOLD, "property": PROPERTY_GOLD}), where="golds/pkg")


def field(doc, part_id, needle, scope=None):
    hits = [f for f in doc.fields if f.part_id == part_id and needle in f.field and (scope is None or f.scope == scope)]
    assert len(hits) == 1, [f.field for f in doc.fields if f.part_id == part_id]
    return hits[0]


# --------------------------------------------------------------------------
# Verdicts
# --------------------------------------------------------------------------


def test_the_result_is_read_as_saved_by_both_writers():
    for layout in ("server", "worker"):
        data = package_result(layout=layout)
        assert ppc.package_output(data)["package"]["comparison"]
        assert "pkg" in ppc.result_names(data)
    assert ppc.package_output({"doc_type": "policy", "extraction": {}}) is None


def test_verdicts_right_wrong_missing_invented_for_both_models():
    doc = ppc.compare_package(package_result(), golds(), document="pkg")
    each = field(doc, "part_1", "coverage_code=GL_EACH_OCC].limits[limit_type=per_occurrence].amount")
    assert (each.reviewed, each.base, each.adapter) == (1000000, 1000000, 500000)
    assert (each.base_verdict, each.adapter_verdict, each.agreement) == ("right", "wrong", "differ")
    agg = field(doc, "part_1", "coverage_code=GL_GEN_AGG].limits[limit_type=aggregate].amount")
    assert (agg.base_verdict, agg.adapter_verdict) == ("wrong", "right")
    pers = field(doc, "part_1", "coverage_code=GL_PERS_ADV].coverage_code")
    assert (pers.base, pers.adapter, pers.base_verdict, pers.adapter_verdict) == (
        None, "GL_PERS_ADV", "missing", "right")
    med = field(doc, "part_1", "coverage_code=GL_MED_EXP; not reviewed].coverage_code")
    assert (med.reviewed, med.base, med.base_verdict, med.adapter_verdict) == (None, "GL_MED_EXP", "invented", "")
    location = field(doc, "part_1", "locations[location_number=1].location_number")
    assert (location.base_verdict, location.adapter_verdict, location.agreement) == ("right", "right", "agree")
    assert all(f.scope == ppc.SCOPE_COMPARED for f in doc.fields if f.part_id == "part_1" and "coverages" in f.field)

    gl = next(p for p in doc.parts if p.line == "gl")
    assert gl.status == ppc.SCOPE_COMPARED and gl.reviewed
    assert gl.tally.base["invented"] == 3 and gl.tally.adapter["invented"] == 0
    assert gl.tally.base["missing"] == 3 and gl.tally.adapter["wrong"] == 1
    # Only one model right: the adapter on the aggregate, the three personal & advertising values and the three
    # values the base invented where the adapter (rightly) wrote nothing; the base on each occurrence.
    assert (gl.tally.adapter_only_right, gl.tally.base_only_right) == (7, 1)


def test_the_property_part_and_the_adapter_only_fields():
    doc = ppc.compare_package(package_result(), golds(), document="pkg")
    amount = field(doc, "part_2", "PROP_BLDG].limits[limit_type=per_location].amount")
    assert (amount.base_verdict, amount.adapter_verdict) == ("wrong", "right")
    # The adapter's copy of the common sections is scored against the part gold (which holds none of them):
    # adapter only - the base's part answer there is not saved apart.
    carrier = field(doc, "part_2", "carrier.name", scope=ppc.SCOPE_ADAPTER_ONLY)
    assert (carrier.base, carrier.adapter, carrier.adapter_verdict) == (None, "Acme Mutual", "invented")
    prop = next(p for p in doc.parts if p.line == "property")
    assert sum(prop.tally.adapter_whole.values()) > prop.tally.adapter_scored


def test_the_common_read_is_scored_for_the_base_alone():
    doc = ppc.compare_package(package_result(), golds(), document="pkg")
    common = next(p for p in doc.parts if p.part_id == ppc.COMMON_READ)
    assert common.status == ppc.SCOPE_COMMON and common.base_model == "base"
    number = field(doc, ppc.COMMON_READ, "policy.policy_number")
    assert (number.reviewed, number.base, number.base_verdict, number.adapter) == ("CPP 999", "CPP 100", "wrong", None)
    # Part rows are not the common read's.
    assert not any("coverages" in f.field for f in doc.fields if f.part_id == ppc.COMMON_READ)
    assert any(n.what == "common read from the merged JSON" for n in doc.notes)


def test_agreement_only_without_golds():
    doc = ppc.compare_package(package_result(), None, document="pkg", gold_note="no gold named 'pkg'")
    assert all(not f.base_verdict and not f.adapter_verdict and f.reviewed is None for f in doc.fields)
    each = field(doc, "part_1", "GL_EACH_OCC].limits[limit_type=per_occurrence].amount")
    assert (each.base, each.adapter, each.agreement) == (1000000, 500000, "differ")
    assert field(doc, "part_1", "GL_GEN_AGG].coverage_code").agreement == "agree"
    assert {p.status for p in doc.parts if p.part_id != ppc.COMMON_READ} == {"agreement only"}
    assert any(n.what == "no reviewed gold" and "agreement only" in n.why for n in doc.notes)
    summary = {s.line: s for s in ppc.summarize([doc], minimum=1)}
    assert summary["gl"].recommendation == ppc.REC_THIN
    assert summary["gl"].why == "no reviewed values: agreement only"
    assert summary["gl"].tally.agreement_rate is not None and summary["gl"].tally.agreement_rate < 1


def test_a_part_without_its_gold_is_agreement_only_and_noted():
    doc = ppc.compare_package(package_result(), golds(parts={"gl": GL_GOLD, "auto": {}}), document="pkg")
    prop = next(p for p in doc.parts if p.line == "property")
    assert prop.status == "agreement only" and not prop.reviewed
    whats = {(n.part, n.what) for n in doc.notes}
    assert ("part_2", "no reviewed part gold") in whats
    assert ("auto", "reviewed part not read") in whats


# --------------------------------------------------------------------------
# Failed and unmerged parts
# --------------------------------------------------------------------------


def test_a_failed_base_read_and_a_failed_adapter_read_go_to_the_notes():
    doc = ppc.compare_package(package_result(base_fails=("property",), adapter_fails=("gl",)), golds(),
                              document="pkg")
    statuses = {p.line: p.status for p in doc.parts}
    assert statuses["property"] == "not compared: base read failed"
    assert statuses["gl"] == "not compared: adapter read failed"
    assert not any(f.part_id in ("part_1", "part_2") for f in doc.fields)
    notes = {(n.part, n.what): n.why for n in doc.notes}
    assert "RuntimeError: base read" in notes[("part_2", "base read failed")]
    assert "TimeoutError: adapter read" in notes[("part_1", "adapter read failed")]
    summary = {s.line: s for s in ppc.summarize([doc], minimum=1)}
    assert summary["gl"].parts_not_compared == 1 and summary["property"].parts_not_compared == 1


def test_an_unmerged_part_is_compared_whole_and_noted():
    from common.schemas import is_common_model

    assert not is_common_model("policy", None, "epli")
    base, adapter = {"policy": {"policy_number": "EPL 1"}}, {"policy": {"policy_number": "EPL 2"}}
    data = package_result(extra=("epli", base, adapter))
    assert [u["line"] for u in data["package"]["unmerged_parts"]] == ["epli"]
    doc = ppc.compare_package(data, golds(parts={"gl": GL_GOLD, "property": PROPERTY_GOLD,
                                                 "epli": {"policy": {"policy_number": "EPL 1"}}}), document="pkg")
    epli = next(p for p in doc.parts if p.line == "epli")
    assert epli.status == ppc.SCOPE_WHOLE
    number = field(doc, epli.part_id, "policy.policy_number")
    assert (number.base_verdict, number.adapter_verdict) == ("right", "wrong")
    assert any(n.what == "unmerged part" and n.part == epli.part_id for n in doc.notes)


def test_no_adapter_answers_is_said():
    data = package_result()
    data["package"]["comparison"] = []
    data["review_flags"] = [*data["review_flags"], "package:no_adapter_to_compare"]
    doc = ppc.compare_package(data, golds(), document="pkg")
    assert any(n.what == "no adapter answers" for n in doc.notes)
    assert {p.status for p in doc.parts if p.part_id != ppc.COMMON_READ} == {"not compared: no adapter answer"}


# --------------------------------------------------------------------------
# Lines and the recommendation
# --------------------------------------------------------------------------


def test_the_minimum_is_the_gates_worst_line_floor():
    from evaluation.run_eval import WORST_LINE_MIN_VALUES

    assert ppc.minimum_values() == WORST_LINE_MIN_VALUES == 200


def test_sign_test():
    assert ppc.sign_test(0, 0) == 1.0
    assert ppc.sign_test(5, 5) == 1.0
    assert ppc.sign_test(0, 10) == pytest.approx(2 / 1024)
    assert ppc.sign_test(10, 0) == ppc.sign_test(0, 10)


def tally(base_right, adapter_right, scored, base_only, adapter_only):
    t = ppc.Tally()
    t.base.update(right=base_right, wrong=scored - base_right)
    t.adapter.update(right=adapter_right, wrong=scored - adapter_right)
    t.base_only_right, t.adapter_only_right = base_only, adapter_only
    return t


@pytest.mark.parametrize(("counts", "expected"), [
    ((150, 190, 199, 0, 40), ppc.REC_THIN),            # one value short of the floor
    ((150, 190, 200, 0, 40), ppc.REC_ADAPTER),
    ((190, 150, 200, 40, 0), ppc.REC_BASE),
    ((180, 182, 300, 10, 12), ppc.REC_NONE),
    ((0, 0, 0, 0, 0), ppc.REC_THIN),
])
def test_recommendation_thresholds(counts, expected):
    recommendation, why, p_value = ppc.recommend(tally(*counts), 200)
    assert recommendation == expected
    if expected == ppc.REC_THIN and counts[2]:
        assert "199 value(s) scored per model; 200 needed" in why and p_value is None
    if expected in (ppc.REC_ADAPTER, ppc.REC_BASE):
        assert p_value < ppc.SIGNIFICANCE
    if expected == ppc.REC_NONE:
        assert p_value >= ppc.SIGNIFICANCE and "not a clear difference" in why


def test_lines_aggregate_over_documents():
    first = ppc.compare_package(package_result(), golds(), document="a")
    second = ppc.compare_package(package_result(property_base=600000), golds(), document="b")
    summary = {s.line: s for s in ppc.summarize([first, second], minimum=1)}
    assert list(summary) == ["gl", "property", "ALL PARTS", "common read"]
    prop = summary["property"]
    assert prop.documents == 2 and prop.parts_compared == 2
    parts = [p for d in (first, second) for p in d.parts if p.line == "property"]
    assert prop.tally.base_scored == sum(p.tally.base_scored for p in parts)
    assert prop.tally.base["right"] == sum(p.tally.base["right"] for p in parts)
    every = summary["ALL PARTS"].tally
    assert every.adapter_scored == summary["gl"].tally.adapter_scored + prop.tally.adapter_scored
    assert summary["property"].winner == "adapter"
    assert summary["common read"].recommendation.startswith("n/a")
    assert summary["common read"].tally.adapter_scored == 0


# --------------------------------------------------------------------------
# Golds on disk
# --------------------------------------------------------------------------


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_golds_load_from_bundles_and_the_delivery_layout_and_match_by_name(tmp_path):
    bundle = tmp_path / "golds" / "pkg_a"
    write_json(bundle / "golden.json", COMMON_GOLD)
    write_json(bundle / "golden.part.cgl.json", GL_GOLD)            # cgl is gl
    write_json(bundle / "golden.part.property.json", PROPERTY_GOLD)
    write_json(bundle / "parts.json", {"declarations_page": 1, "common_pages": [1, 2],
                                       "parts": [{"line": "gl", "pages": [3, 4]}, {"line": "property", "pages": [5, 6]}]})
    write_json(bundle / "metadata.json", {"lob": "commercial_package", "source_id": "pol_0001"})
    delivery = tmp_path / "golds" / "delivery"
    write_json(delivery / "Pkg B.gold.json", COMMON_GOLD)
    write_json(delivery / "Pkg B.part.gl.gold.json", GL_GOLD)
    write_json(delivery / "Pkg B.parts.json", {"parts": []})
    loaded = {g.name: g for g in ppc.load_golds(tmp_path / "golds")}
    assert set(loaded) == {"pkg_a", "Pkg B"}
    assert set(loaded["pkg_a"].parts) == {"gl", "property"} and loaded["pkg_a"].parts_map["declarations_page"] == 1
    assert set(loaded["Pkg B"].parts) == {"gl"}
    found, how = ppc.match_golds(["pol_0001"], list(loaded.values()))
    assert found is loaded["pkg_a"] and "pol_0001" in how
    found, _ = ppc.match_golds(["Pkg B.pdf"], list(loaded.values()))
    assert found is loaded["Pkg B"]
    found, how = ppc.match_golds(["nothing"], list(loaded.values()))
    assert found is None and "no gold named 'nothing'" in how
    twin = ppc.PackageGolds(name="x", common={}, where="elsewhere", keys=("pol_0001",))
    found, how = ppc.match_golds(["pol_0001"], [loaded["pkg_a"], twin])
    assert found is None and "names 2 golds" in how


# --------------------------------------------------------------------------
# The script, end to end
# --------------------------------------------------------------------------


def test_the_script_writes_the_workbook_and_the_json(tmp_path, monkeypatch):
    from openpyxl import load_workbook

    from evaluation import run_eval
    from scripts import compare_package_part_models as script

    monkeypatch.setattr(run_eval, "WORST_LINE_MIN_VALUES", 1)
    results = tmp_path / "results"
    write_json(results / "job-a" / "result.json", package_result(name="pkg_a.pdf"))
    write_json(results / "job-b.json", package_result(name="pkg_b.pdf", layout="worker", base_fails=("property",)))
    write_json(results / "job-c" / "status.json", {"status": "done"})            # no package result
    bundle = tmp_path / "golds" / "pkg_a"
    write_json(bundle / "golden.json", COMMON_GOLD)
    write_json(bundle / "golden.part.gl.json", GL_GOLD)
    write_json(bundle / "golden.part.property.json", PROPERTY_GOLD)
    write_json(bundle / "parts.json", {"declarations_page": 1, "common_pages": [1, 2],
                                       "parts": [{"line": "gl", "pages": [3, 4]}, {"line": "property", "pages": [5, 6]}]})
    out = tmp_path / "out" / "comparison.xlsx"

    assert script.main(["--results", str(results), "--golds", str(tmp_path / "golds"), "--out", str(out)]) == 0

    book = load_workbook(out)
    assert book.sheetnames == ["Summary", "Parts", "Fields", "Notes"]
    summary = book["Summary"]
    header = [c.value for c in summary[1]]
    assert header == script.SUMMARY_HEADER
    by_line = {row[0]: dict(zip(header, row, strict=False)) for row in summary.iter_rows(min_row=2, values_only=True)
               if row[0] in ("gl", "property", "ALL PARTS", "common read")}
    assert set(by_line) == {"gl", "property", "ALL PARTS", "common read"}
    assert by_line["property"]["Parts compared"] == 1 and by_line["property"]["Parts not compared"] == 1
    assert by_line["gl"]["Parts compared"] == 1 and by_line["gl"]["Parts agreement only"] == 1
    assert by_line["property"]["Adapter accuracy"] == 1.0 and by_line["property"]["Base accuracy"] < 1.0
    assert by_line["gl"]["Recommendation"] in (ppc.REC_ADAPTER, ppc.REC_BASE, ppc.REC_NONE)

    parts = book["Parts"]
    rows = [dict(zip(script.PARTS_HEADER, r, strict=True)) for r in parts.iter_rows(min_row=2, values_only=True)]
    assert len(rows) == 6                                                     # 2 documents x (common + 2 parts)
    failed = next(r for r in rows if r["Document"] == "pkg_b" and r["Line"] == "property")
    assert failed["Status"] == "not compared: base read failed" and "RuntimeError" in failed["Base error"]

    fields = book["Fields"]
    assert [c.value for c in fields[1]] == script.FIELDS_HEADER
    wrong = next(r for r in fields.iter_rows(min_row=2)
                 if r[0].value == "pkg_a" and "GL_GEN_AGG].limits" in r[4].value and r[4].value.endswith(".amount"))
    assert wrong[7].value == "wrong" and wrong[7].fill.fgColor.rgb.endswith("FFC7CE")
    assert wrong[9].value == "right" and wrong[10].value == "differ"
    assert wrong[10].fill.fgColor.rgb.endswith(script.DIFFER_FILL)

    notes = [tuple(r) for r in book["Notes"].iter_rows(min_row=2, values_only=True)]
    whats = {(r[0], r[2]) for r in notes}
    assert ("pkg_b", "no reviewed gold") in whats
    assert ("pkg_b", "base read failed") in whats
    assert ("(run)", "files skipped") in whats

    report = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert report["minimum_values"] == 1
    assert [s["line"] for s in report["summary"]] == ["gl", "property", "ALL PARTS", "common read"]
    assert {d["document"] for d in report["documents"]} == {"pkg_a", "pkg_b"}
    assert any(f["base_verdict"] == "invented" for d in report["documents"] for f in d["fields"])
    assert report["run_notes"][0]["what"] == "files skipped"


def test_the_script_refuses_a_folder_with_no_package_result(tmp_path):
    from scripts import compare_package_part_models as script

    write_json(tmp_path / "r" / "x.json", {"status": "done"})
    with pytest.raises(SystemExit, match="no package result"):
        script.main(["--results", str(tmp_path / "r"), "--out", str(tmp_path / "o.xlsx")])
    with pytest.raises(SystemExit):
        script.main(["--results", str(tmp_path / "r"), "--out", str(tmp_path / "o.csv")])
