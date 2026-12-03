"""The line-detection measurements (A7; spec Documentation/LOB_DETECTION_AND_PACKAGE_READ.md, D4).

What is proved, with hand-built decisions and synthetic page text - no GPU, no real data:
the scoring maths (wrong rate among sure decisions, coverage, the per-line floor, the confusion matrix,
package precision / recall, the page map against parts.json, lost pages, the slices, synthetic copies
kept out of the bar, PASS / FAIL); the laptop text script end to end on a small bundle folder, writing
no page text; the GPU chain measurement wired through decide_lob with a fake model.
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest

from evaluation.lob_detection_measure import (
    Bar,
    DetectionRecord,
    MeasureError,
    build_report,
    carrier_list,
    markdown_report,
    outcome_of,
    page_map_score,
    wilson_upper,
)
from serving.lob_detection.types import DetectorResult, LineFinding, LobDecision
from serving.package.types import PackageMap

# --------------------------------------------------------------------------
# Hand-built decisions
# --------------------------------------------------------------------------


def _sure(line: str) -> LobDecision:
    return LobDecision(lob=line, source="text", confidence=0.97, flags=("lob:detected_text",), needs_review=False,
                       text=DetectorResult(source="text", pages_read=(1, 2)),
                       model=DetectorResult(source="model", pages_read=(1, 2, 3, 4)))


def _held(line: str, flag: str = "lob:uncertain") -> LobDecision:
    return LobDecision(lob=line, source="text", confidence=0.7, flags=(flag,), needs_review=True,
                       text=DetectorResult(source="text", pages_read=(1, 2, 3)))


def _none() -> LobDecision:
    return LobDecision(lob=None, source="fallback", confidence=0.0, flags=("lob:undetected",), needs_review=True)


def _package(*lines: str) -> LobDecision:
    return LobDecision(lob=list(lines), source="text", package=True, package_lines=lines, flags=("lob:package",),
                       needs_review=True)


def _rec(source_id: str, expected, decision, **kw) -> DetectionRecord:
    return DetectionRecord(source_id=source_id, expected_lob=expected, decision=decision, **kw)


def _mixed():
    return [
        _rec("a", "gl", _sure("gl"), scanned=False),
        _rec("b", "gl", _sure("gl"), scanned=False),
        _rec("c", "gl", _held("gl"), scanned=False),
        _rec("d", "gl", _sure("property"), scanned=False),        # the error nobody reviews
        _rec("e", "property", _none(), scanned=False),
        _rec("f", "property", _sure("property"), scanned=True),
        _rec("g", "wc", _sure("homeowners"), synthetic=True),     # a synthetic copy: never in the bar
    ]


def test_wrong_rate_coverage_accuracy_and_confusion_over_real_documents():
    report = build_report(_mixed(), scope="test", bar=Bar(line_min_docs=3))
    real = report["real"]
    assert real["documents"] == 6
    assert (real["sure"], real["uncertain"], real["undetected"]) == (4, 1, 1)
    assert real["sure_wrong"] == 1 and real["sure_wrong_ids"] == ["d"]
    assert math.isclose(real["wrong_rate"], 0.25)
    assert math.isclose(real["coverage"], round(4 / 6, 4))
    assert math.isclose(real["accuracy"], round(4 / 6, 4))
    assert real["by_line"]["gl"] == {"documents": 4, "accuracy": 0.75, "sure": 3, "coverage": 0.75,
                                     "sure_wrong": 1, "sure_accuracy": round(2 / 3, 4), "uncertain": 1,
                                     "undetected": 0, "package": 0, "error": 0}
    assert real["confusion"] == {"gl": {"gl": 3, "property": 1}, "property": {"(none)": 1, "property": 1}}
    assert real["confusion_sure"] == {"gl": {"gl": 2, "property": 1}, "property": {"property": 1}}
    assert real["pages_read"]["decision"] == {"documents": 5, "median": 4, "max": 4}
    assert real["pages_read"]["text"] == {"documents": 5, "median": 2, "max": 3}
    assert real["flags"] == {"lob:detected_text": 4, "lob:uncertain": 1, "lob:undetected": 1}
    # The synthetic copy is reported, apart.
    assert report["overall"]["documents"] == 7 and report["overall"]["sure_wrong"] == 2
    assert report["synthetic"]["documents"] == 1 and report["synthetic"]["sure_wrong_ids"] == ["g"]
    json.dumps(report)


def test_the_bar_fails_with_every_reason_and_names_lines_under_the_minimum():
    bar = build_report(_mixed(), scope="test", bar=Bar(line_min_docs=3))["bar"]
    assert bar["verdict"] == "FAIL"
    assert any(r.startswith("wrong lines among sure decisions 1/4 = 25.00%") and "d" in r for r in bar["reasons"])
    assert "gl: 1 wrong sure decision(s), more than 0" in bar["reasons"]
    assert any(r.startswith("gl: sure accuracy 66.67%") for r in bar["reasons"])
    assert any(n.startswith("property: 2 real document(s), under 3") for n in bar["notes"])
    assert any("1 synthetic document(s) reported, not counted" in n for n in bar["notes"])


def test_synthetic_mistakes_never_count_toward_the_bar():
    records = [_rec(f"r{i}", "gl", _sure("gl")) for i in range(3)]
    records += [_rec(f"s{i}", "gl", _sure("auto"), synthetic=True) for i in range(5)]
    report = build_report(records, scope="test")
    assert report["bar"]["verdict"] == "PASS", report["bar"]["reasons"]
    assert report["real"]["wrong_rate"] == 0.0 and report["overall"]["sure_wrong"] == 5


def test_a_set_with_no_real_or_no_sure_decision_cannot_pass():
    only_synthetic = build_report([_rec("s", "gl", _sure("gl"), synthetic=True)], scope="t")["bar"]
    assert only_synthetic["verdict"] == "FAIL" and "no real document" in only_synthetic["reasons"][0]
    none_sure = build_report([_rec("r", "gl", _held("gl"))], scope="t")["bar"]
    assert none_sure["verdict"] == "FAIL" and "no real document was decided sure" in none_sure["reasons"][0]


def test_the_per_line_floor_catches_a_line_the_overall_rate_hides():
    records = [_rec(f"gl{i}", "gl", _sure("gl")) for i in range(200)]
    records += [_rec(f"wc{i}", "wc", _sure("wc")) for i in range(9)] + [_rec("wc9", "wc", _sure("gl"))]
    report = build_report(records, scope="t", bar=Bar(line_min_docs=10))
    assert report["real"]["wrong_rate"] < 0.01
    assert report["bar"]["reasons"] == ["wc: 1 wrong sure decision(s), more than 0",
                                        "wc: sure accuracy 90.00%, under the floor 95%"]
    # A looser per-line count leaves the accuracy floor.
    loose = build_report(records, scope="t", bar=Bar(line_min_docs=10, line_max_wrong=1))
    assert loose["bar"]["reasons"] == ["wc: sure accuracy 90.00%, under the floor 95%"]


def test_scans_and_held_out_carriers_are_held_to_the_bar_apart():
    records = [_rec(f"d{i}", "gl", _sure("gl"), scanned=False, carrier="Travelers") for i in range(150)]
    records += [_rec("s1", "gl", _sure("gl"), scanned=True, carrier="Acme Insurance Company"),
                _rec("s2", "gl", _sure("auto"), scanned=True, carrier="Acme Insurance Company")]
    report = build_report(records, scope="t", held_out_carriers=["ACME"])
    assert report["real"]["wrong_rate"] < 0.01
    slices = report["slices"]["real"]
    assert slices["scanned"]["documents"] == 2 and slices["digital"]["documents"] == 150
    assert slices["held_out_carriers"]["documents"] == 2 and slices["seen_carriers"]["documents"] == 150
    assert report["bar"]["verdict"] == "FAIL"
    assert any(r.startswith("scanned: wrong lines among sure decisions 1/2") for r in report["bar"]["reasons"])
    assert any(r.startswith("held_out_carriers: wrong lines") for r in report["bar"]["reasons"])
    # Not held apart (and one wrong allowed per line), the overall rate passes.
    assert build_report(records, scope="t", held_out_carriers=["ACME"],
                        bar=Bar(slices_held_to_bar=False, line_max_wrong=1))["bar"]["verdict"] == "PASS"
    # Without a carrier list, the documents' own flag; neither: unknown.
    flagged = build_report([_rec("x", "gl", _sure("gl"), held_out_carrier=True), _rec("y", "gl", _sure("gl"))],
                           scope="t")
    assert set(flagged["slices"]["real"]) >= {"held_out_carriers", "carrier_unknown"}


def test_packages_precision_recall_page_map_and_lost_pages():
    parts = {"declarations_page": 1, "common_pages": [1, 2],
             "parts": [{"line": "gl", "pages": [3, 4]}, {"line": "property", "pages": [5, 6]}]}
    good_map = PackageMap(page_count=6, lines=("gl", "property"), common_pages=(1, 2),
                          pages_by_line={"gl": (3, 4, 5), "property": (6,)}, declarations_page=1)
    lost_map = PackageMap(page_count=6, lines=("gl", "property"), common_pages=(1,),
                          pages_by_line={"gl": (3, 4), "property": (5, 6)}, declarations_page=1)
    records = [
        _rec("p1", "commercial_package", _package("gl", "property"), parts_expected=parts, package_map=good_map,
             page_count=6),
        _rec("p2", ["gl", "property"], _sure("gl"), parts_expected=parts, page_count=6),   # a package read as gl
        _rec("p3", "commercial_package", _package("property", "gl"), parts_expected=parts, package_map=lost_map,
             page_count=6),
        _rec("s1", "gl", _package("gl", "auto")),                                           # not a package
    ]
    report = build_report(records, scope="t")
    package = report["real"]["packages"]
    assert (package["expected"], package["decided"], package["true_positive"]) == (3, 3, 2)
    assert math.isclose(package["precision"], round(2 / 3, 4)) and math.isclose(package["recall"], round(2 / 3, 4))
    assert package["lines_exact"] == 1.0
    assert package["false_positive_ids"] == ["s1"] and package["false_negative_ids"] == ["p2"]
    page_map = report["real"]["page_map"]
    assert page_map["documents"] == 2 and page_map["pages"] == 12
    assert page_map["pages_right"] == 5 + 5 and page_map["lost_pages"] == 1
    assert page_map["lost_page_ids"] == {"p3": [2]}
    reasons = report["bar"]["reasons"]
    assert any("the package map lost 1 page(s)" in r for r in reasons)
    assert any(r.startswith("wrong lines among sure decisions 1/1") for r in reasons), "a package read as one line"
    assert report["real"]["by_line"]["commercial_package"]["package"] == 2
    assert report["real"]["package"] == 3, "the status count, apart from the package detection numbers"


def test_page_map_score_counts_wrong_lost_and_doubled_pages():
    parts = {"common_pages": [1], "parts": [{"line": "cgl", "pages": [2]}, {"line": "property", "pages": [3]}]}
    doubled = PackageMap(page_count=3, lines=("gl", "property"), common_pages=(1, 2), pages_by_line={"gl": (2,)})
    score = page_map_score(parts, doubled, 3)
    assert score["lost_pages"] == [3] and score["pages_placed_twice"] == [2]
    assert score["pages_right"] == 2 and score["page_accuracy"] == round(2 / 3, 4)


def test_a_detector_result_is_sure_only_at_its_bar_and_confirmed_on_every_page():
    gl = DetectorResult(source="text", findings=(LineFinding("gl", 0.95),), pages_read=(1,), line="gl",
                        confidence=0.95)
    assert outcome_of(_rec("x", "gl", gl, sure_bar=0.9)).status == "sure"
    assert outcome_of(_rec("x", "gl", gl, sure_bar=0.96)).status == "uncertain"
    differs = DetectorResult(source="text", findings=(LineFinding("gl", 0.95), LineFinding("auto", 0.95)),
                             pages_read=(1, 2, 3), confidence=0.95)
    held = outcome_of(_rec("x", "gl", gl, sure_bar=0.9, confirm=differs))
    assert held.status == "uncertain" and held.line == "gl" and held.text_pages_read == 1
    tie = outcome_of(_rec("x", "gl", differs, sure_bar=0.9))
    assert tie.status == "uncertain" and tie.line is None, "a tie is never broken by name"
    assert outcome_of(_rec("x", "gl", DetectorResult(source="text"))).status == "undetected"
    package = DetectorResult(source="text", package=True, findings=(LineFinding("gl", 0.9), LineFinding("auto", 0.9)))
    assert outcome_of(_rec("x", "gl", package)).lines == ("gl", "auto")
    assert outcome_of(_rec("x", "gl", None)).status == "undetected"
    assert outcome_of(_rec("x", "gl", gl, error="RuntimeError")).status == "error"


def test_shadow_and_caller_decisions_are_refused():
    with pytest.raises(MeasureError, match="mode on"):
        outcome_of(_rec("x", "gl", LobDecision(lob="gl", source="text", needs_review=True, shadow=True)))
    with pytest.raises(MeasureError, match="withheld"):
        outcome_of(_rec("x", "gl", LobDecision(lob="gl", source="caller")))


def test_unscored_documents_are_listed_and_merged_lines_compare_as_one():
    report = build_report([_rec("o", "other", _none()), _rec("n", None, _none()),
                           _rec("c", "classic_auto", _sure("personal_auto"))], scope="t")
    assert [u["source_id"] for u in report["unscored"]] == ["o", "n"]
    assert report["real"]["sure_wrong"] == 0 and report["real"]["documents"] == 1


def test_errors_fail_the_bar_and_wilson_bounds_the_rate():
    report = build_report([_rec("ok", "gl", _sure("gl")), _rec("bad", "gl", None, error="RuntimeError")], scope="t")
    assert report["real"]["error_ids"] == ["bad"]
    assert any("could not be measured" in r for r in report["bar"]["reasons"])
    assert wilson_upper(0, 300) == pytest.approx(0.0126, abs=1e-4)
    assert wilson_upper(0, 0) is None and wilson_upper(3, 3) == 1.0


def test_the_markdown_says_pass_or_fail_and_why():
    failing = markdown_report(build_report(_mixed(), scope="hand-built", bar=Bar(line_min_docs=3)))
    assert failing.startswith("# Line-of-business detection: FAIL")
    assert "## Why it fails" in failing and "Measured:** hand-built" in failing and "| real | 6 | 4 |" in failing
    passing = markdown_report(build_report([_rec("a", "gl", _sure("gl"))], scope="t"))
    assert passing.startswith("# Line-of-business detection: PASS") and "Why it fails" not in passing


def test_carrier_list_reads_names_or_a_file(tmp_path):
    assert carrier_list(None) is None
    assert carrier_list("Acme, Travelers ,") == ["Acme", "Travelers"]
    listed = tmp_path / "carriers.txt"
    listed.write_text("Acme\n\nTravelers\n", encoding="utf-8")
    assert carrier_list(f"@{listed}") == ["Acme", "Travelers"]


# --------------------------------------------------------------------------
# The laptop text script, end to end
# --------------------------------------------------------------------------

GL_PAGE = ("# COMMERCIAL GENERAL LIABILITY COVERAGE PART DECLARATIONS\n\nForms: CG 00 01 04 13, CG 21 47 12 07, "
           "IL 00 17 11 98\nEach Occurrence Limit $1,000,000")
WC_PAGE = ("WORKERS' COMPENSATION AND EMPLOYERS' LIABILITY INSURANCE POLICY\nINFORMATION PAGE\nWC 00 00 00 A\n"
           "Item 3.A Workers Compensation Insurance: Part One of the policy applies")
HOME_PAGE = ("HOMEOWNERS POLICY DECLARATIONS\nHO 00 03 05 11\nOwner occupied: Yes\n"
             "SECTION I - PROPERTY COVERAGES\nSECTION II - LIABILITY COVERAGES")
FILLER = "This page continues the policy wording. Conditions apply as stated in the form."
CPP = (
    "# COMMON POLICY DECLARATIONS\nIL DS 00 09 07\nNamed Insured: Acme Widgets LLC\n"
    "<table><tr><td>Coverage Parts</td><td>Premium</td></tr>"
    "<tr><td>Commercial General Liability Coverage Part</td><td>$4,210.00</td></tr>"
    "<tr><td>Commercial Property Coverage Part</td><td>$2,980.00</td></tr>"
    "<tr><td>Commercial Auto Coverage Part</td><td>$6,115.00</td></tr></table>",
    "# COMMERCIAL GENERAL LIABILITY COVERAGE PART DECLARATIONS\nEach Occurrence Limit $1,000,000\n"
    "General Aggregate Limit $2,000,000\nCG 00 01 04 13",
    "# COMMERCIAL PROPERTY COVERAGE PART DECLARATIONS\nBuilding $1,200,000\nCP 00 10 10 12",
    "Premises 1, Building 1: Construction: Joisted masonry. Protection Class 3.",
    "# BUSINESS AUTO DECLARATIONS\nCA 00 01 10 13\nSchedule of Covered Autos",
)
#: Words printed on the pages that must never reach a report.
PRINTED = ("Widgets", "Each Occurrence", "INFORMATION PAGE", "Owner occupied", "Joisted", "CG 00 01",
           "COVERAGE PART DECLARATIONS", "Conditions apply")


def _bundle(root, name, pages, metadata=None, parts=None, page_name="page_{n}.md", images=()):
    folder = root / name
    folder.mkdir(parents=True)
    for n, text in enumerate(pages, start=1):
        if text is not None:
            (folder / page_name.format(n=n)).write_text(text, encoding="utf-8")
    for n in images:
        (folder / f"page_{n}.png").write_bytes(b"\x89PNG")
    if metadata is not None:
        (folder / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    if parts is not None:
        (folder / "parts.json").write_text(json.dumps(parts), encoding="utf-8")
    return folder


def _folder(tmp_path):
    root = tmp_path / "bundles"
    _bundle(root, "gl_one", [GL_PAGE, FILLER], {"lob": "gl", "synthetic": False, "carrier": "Acme",
                                                 "render_mode": "digital"})
    _bundle(root, "wc_one", [WC_PAGE, FILLER, FILLER], {"lob": "wc", "synthetic": False, "carrier": "Travelers"},
            page_name="page_{n:03d}.md")
    _bundle(root, "home_simple", [HOME_PAGE, FILLER], page_name="page_{n:03d}.md")       # labelled by the CSV
    _bundle(root, "pkg_one", list(CPP), {"lob": "commercial_package", "package_lines": ["gl", "property", "auto"],
                                         "synthetic": False},
            parts={"declarations_page": 1, "common_pages": [1],
                   "parts": [{"line": "gl", "pages": [2]}, {"line": "property", "pages": [3, 4]},
                             {"line": "auto", "pages": [5]}]})
    # A scan: page 1 OCR empty, page 2 no markdown at all (only its image).
    _bundle(root, "scan_one", ["   \n", None], {"lob": "gl", "synthetic": False}, images=(1, 2))
    labels = tmp_path / "labels.csv"
    labels.write_text("source_id,lob,package_lines\nhome_simple,homeowners,\n", encoding="utf-8")
    return root, labels


def test_the_text_script_measures_a_bundle_folder_and_writes_no_page_text(tmp_path, capsys):
    from scripts.measure_lob_detection_text import main

    root, labels = _folder(tmp_path)
    out = tmp_path / "reports" / "text.json"
    assert main(["--input", str(root), "--labels", str(labels), "--out", str(out), "--caller-check",
                 "--held-out-carriers", "ACME"]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    markdown = out.with_suffix(".md").read_text(encoding="utf-8")
    rows = {row["source_id"]: row for row in report["documents_detail"]}

    assert set(rows) == {"gl_one", "wc_one", "home_simple", "pkg_one", "scan_one"}
    assert (rows["gl_one"]["status"], rows["gl_one"]["decided"], rows["gl_one"]["correct"]) == ("sure", "gl", True)
    assert rows["gl_one"]["chain"]["needs_review"] is True, "alone, the text is always held (G5)"
    assert rows["wc_one"]["decided"] == "wc" and rows["home_simple"]["decided"] == "homeowners"
    assert rows["home_simple"]["text_findings"][0]["line"] == "homeowners"
    assert rows["pkg_one"]["status"] == "package"
    assert set(rows["pkg_one"]["decided_lines"]) == {"gl", "property", "auto"}
    assert rows["pkg_one"]["package_map"]["score"]["lost_pages"] == []
    scan = rows["scan_one"]
    assert scan["status"] == "undetected" and scan["no_text_pages"] == [1, 2] and scan["scanned"] is True
    assert rows["gl_one"]["held_out_carrier"] is True and rows["wc_one"]["held_out_carrier"] is False
    assert report["real"]["packages"]["true_positive"] == 1 and report["real"]["page_map"]["documents"] == 1
    assert report["no_text_pages"] == 2
    assert report["slices"]["real"]["scanned"]["documents"] == 1
    assert any("do not say whether they are synthetic" in n for n in report["notes"])   # home_simple
    assert any("own line" in line for line in report["sections"]["Caller cross-check (own line sent)"])
    assert report["settings"]["measured_mode"] == "on" and report["settings"]["model_detector"] == "disabled"
    assert report["bar"]["verdict"] in {"PASS", "FAIL"} and markdown.startswith("# Line-of-business detection:")

    written = out.read_text(encoding="utf-8") + markdown
    for printed in PRINTED:
        assert printed not in written, printed
    assert "Widgets" not in capsys.readouterr().out, "quotes reach the console only with --show-quotes"


def test_show_quotes_prints_to_the_console_only(tmp_path, capsys):
    from scripts.measure_lob_detection_text import main

    root, labels = _folder(tmp_path)
    out = tmp_path / "text.json"
    assert main(["--input", str(root), "--labels", str(labels), "--out", str(out), "--show-quotes"]) == 0
    console = capsys.readouterr().out
    assert "gl p1 [title]: COMMERCIAL GENERAL LIABILITY" in console
    written = out.read_text(encoding="utf-8") + out.with_suffix(".md").read_text(encoding="utf-8")
    assert "COMMERCIAL GENERAL LIABILITY" not in written


def test_the_text_script_names_what_it_leaves_out_and_refuses_an_unnamed_page(tmp_path):
    from scripts.measure_lob_detection_text import InputError, read_input, read_labels

    root = tmp_path / "in"
    _bundle(root, "unlabelled", [GL_PAGE])
    _bundle(root, "labelled", [GL_PAGE])
    labels = tmp_path / "labels.csv"
    labels.write_text("source_id,lob\nlabelled,gl\nmissing,wc\n", encoding="utf-8")
    documents, skipped = read_input(root, read_labels(labels))
    assert [d.source_id for d in documents] == ["labelled"]
    assert skipped == ["unlabelled: no metadata.json and no label row", "missing: labelled, but no folder"]
    (root / "labelled" / "notes.md").write_text("x", encoding="utf-8")
    with pytest.raises(InputError, match="does not name its page"):
        read_input(root, read_labels(labels))
    bad = tmp_path / "bad.csv"
    bad.write_text("id,line\n", encoding="utf-8")
    with pytest.raises(InputError, match="source_id,lob"):
        read_labels(bad)


def test_scanned_is_read_from_what_the_metadata_records():
    from scripts.measure_lob_detection_text import scanned_from_metadata

    assert scanned_from_metadata({"is_scanned": True}) is True
    assert scanned_from_metadata({"document_kind": "hybrid"}) is False
    assert scanned_from_metadata({"render_mode": "scanned_from_digital"}) is True
    assert scanned_from_metadata({"render_mode": "digital"}) is False
    assert scanned_from_metadata({}) is None


# --------------------------------------------------------------------------
# The GPU chain measurement, wired with a fake model
# --------------------------------------------------------------------------

GL_TITLE = "COMMERCIAL GENERAL LIABILITY COVERAGE PART DECLARATIONS"


class FakeGenerate:
    """The base model's line answer: gl, quoting what page 1 prints. Records each call's adapter."""

    def __init__(self) -> None:
        self.adapters: list[str] = []

    def __call__(self, model, messages, **kwargs):
        self.adapters.append(kwargs.get("adapter"))
        answer = {"lines": [{"line": "gl", "confidence": 0.97, "evidence": [{"page": 1, "quote": GL_TITLE}]}],
                  "package": False, "reasoning": "The declarations name the coverage part."}
        return SimpleNamespace(text=json.dumps(answer), tokens=None, token_logprobs=None)


def _golden(source_id, lob, pages, **kw):
    from evaluation.golden_eval import GoldenDocument

    return GoldenDocument(source_id, "policy", {}, [f"{source_id}/page_{n}.png" for n in range(1, len(pages) + 1)],
                          page_texts={n: text for n, text in enumerate(pages, start=1)}, lob=lob, **kw)


def _eval_set():
    return [
        _golden("gl_doc", "gl", [GL_PAGE, FILLER], carrier="acme"),
        _golden("scan_doc", "gl", ["", ""], is_scanned=True, held_out_carrier=True),
        _golden("pkg_doc", "commercial_package", list(CPP)),
        _golden("copy_doc", "gl", [GL_PAGE], synthetic=True),
    ]


def test_the_chain_measurement_decides_with_both_detectors_and_scores_the_report():
    from evaluation.lob_detection_eval import chain_cases, measure_detection_chain
    from serving.lob_detection.decide import DetectionSettings

    documents = _eval_set()
    local = {key: f"/cache/{key}" for doc in documents for key in doc.image_keys}
    parts = {"declarations_page": 1, "common_pages": [1],
             "parts": [{"line": "gl", "pages": [2]}, {"line": "property", "pages": [3, 4]},
                       {"line": "auto", "pages": [5]}]}
    cases = chain_cases(documents, local, package_maps={"pkg_doc": parts})
    assert [c.source_id for c in cases] == ["gl_doc", "scan_doc", "pkg_doc", "copy_doc"]
    assert cases[0].image_paths == ["/cache/gl_doc/page_1.png", "/cache/gl_doc/page_2.png"]
    assert cases[2].package_expected and cases[2].parts_expected == parts
    assert chain_cases(documents, local, mode="image_only")[0].page_texts == {}

    generate = FakeGenerate()
    seen = []
    report = measure_detection_chain(cases, model=object(), generate=generate,
                                     settings=DetectionSettings(mode="shadow"),
                                     progress=lambda i, n, source, status: seen.append((i, n, source, status)))
    rows = {row["source_id"]: row for row in report["documents_detail"]}
    # Text sure + model agreeing, every page read: straight through in mode on.
    assert rows["gl_doc"]["status"] == "sure" and rows["gl_doc"]["decided"] == "gl"
    assert rows["gl_doc"]["model_pages_read"] == 2
    # No text: the model alone (its quote cannot be checked on an empty page) is held.
    assert rows["scan_doc"]["status"] != "sure" and rows["scan_doc"]["no_text_pages"] == [1, 2]
    assert rows["pkg_doc"]["status"] == "package" and "package_map" in rows["pkg_doc"]
    assert rows["pkg_doc"]["package_map"]["score"]["lost_pages"] == []
    assert set(generate.adapters) == {""}, "the base model, no adapter"
    assert report["settings"]["configured_mode"] == "shadow" and report["settings"]["measured_mode"] == "on"
    assert report["real"]["documents"] == 3 and report["synthetic"]["documents"] == 1
    assert report["slices"]["real"]["held_out_carriers"]["documents"] == 1
    assert seen[0][:3] == (1, 4, "gl_doc") and len(seen) == 4
    json.dumps(report)


def test_the_chain_measurement_reads_with_the_adapter_given():
    from evaluation.lob_detection_eval import chain_cases, measure_detection_chain
    from serving.lob_detection.decide import DetectionSettings

    documents = _eval_set()[:1]
    cases = chain_cases(documents, {key: key for doc in documents for key in doc.image_keys})
    generate = FakeGenerate()
    report = measure_detection_chain(cases, model=object(), generate=generate, settings=DetectionSettings(),
                                     adapter="/adapters/release")
    assert set(generate.adapters) == {"/adapters/release"}
    assert report["settings"]["model_detector_adapter"] == "/adapters/release"
    with pytest.raises(ValueError, match="base model"):
        measure_detection_chain(cases, model=None, generate=generate)


def test_the_gpu_script_runs_the_chain_on_a_fake_eval_set(tmp_path, monkeypatch):
    import artifact_registry.blob_client as blob_client
    import evaluation.freeze_eval_set as freeze
    import evaluation.golden_eval as golden_eval
    import inference_core.model_runner as runner
    import orchestration.detach as detach
    import training.stage_data as stage_data
    from scripts import measure_lob_detection

    class FakeClient:
        def exists(self, key):
            return "pkg_doc" in key

        def read_json(self, key):
            return {"package": {"declarations_page": 1, "common_pages": [1],
                                "parts": [{"line": "gl", "pages": [2]}, {"line": "property", "pages": [3, 4]},
                                          {"line": "auto", "pages": [5]}]}}

    loaded = []
    generate = FakeGenerate()
    monkeypatch.setattr(detach, "detach_script_if_needed", lambda *a, **k: False)
    monkeypatch.setattr(blob_client, "BlobClient", FakeClient)
    monkeypatch.setattr(freeze, "is_frozen", lambda client, tenant_id=None: True)
    monkeypatch.setattr(golden_eval, "load_golden_set", lambda client, types, tenant_id=None: _eval_set())
    monkeypatch.setattr(stage_data, "localize_keys", lambda client, keys, root: {k: f"/cache/{k}" for k in keys})
    monkeypatch.setattr(runner, "load_model", lambda tag, client, **kw: loaded.append((tag, kw)) or SimpleNamespace(
        tag="base+release", default_adapter="/local/release" if kw.get("adapter") else None))
    monkeypatch.setattr(runner, "generate", generate)
    monkeypatch.setattr(runner, "release_model", lambda model: None)

    out = tmp_path / "lob.json"
    assert measure_lob_detection.main(["--corpus", "c3", "--adapter", "blob/release", "--out", str(out),
                                       "--held-out-carriers", "acme"]) == 0
    assert loaded == [("base", {"quant_format": None, "adapter": "blob/release"})]
    assert set(generate.adapters) == {"/local/release"}
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["model"] == "base+release" and report["modality_mode"] == "ocr_plus_image"
    assert report["real"]["page_map"]["documents"] == 1
    assert report["slices"]["real"]["held_out_carriers"]["documents"] == 2      # acme by name, scan_doc by flag
    assert out.with_suffix(".md").is_file()
    written = out.read_text(encoding="utf-8") + out.with_suffix(".md").read_text(encoding="utf-8")
    for printed in PRINTED:
        assert printed not in written, printed
