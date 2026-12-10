"""Integration of the line detection and the hinted package read (integrator, 2026-12-03): what joins the
workstreams' pieces, tested across them.

* A caller's line with no schema of its own is told its line (the ``line_named`` hint) in every entry
  point, as every training row of such a line is (A6) - not only a detected one.
"""

from __future__ import annotations

import pytest

from common.prompts import render_hint

HINT_HEADER = "# About this document"


def _hints(messages_list):
    """The hint text of each request's user message (None for a request with none)."""
    out = []
    for messages in messages_list:
        texts = [part.get("text", "") for part in messages[1]["content"] if part.get("type") == "text"]
        found = [text for text in texts if HINT_HEADER in text]
        out.append(found[0].split("\n", 3)[3] if found else None)
    return out


# --------------------------------------------------------------------------
# A caller's no-schema line: the line_named hint everywhere
# --------------------------------------------------------------------------


def test_a_callers_no_schema_line_is_read_byte_identical_to_its_training_rows():
    """``serving.pipeline.extract`` adds the hint itself: the request carries none, as a caller's does."""
    from data_pipeline.dataset_builder.build_jsonl import SourceDocument
    from tests.test_package_training_rows import TEXTS, _assert_identical, _rows, _serve, common_gold

    document = SourceDocument(source_id="cpl_1", doc_type="policy", golden_label=common_gold(),
                              ocr_pages=list(TEXTS[:2]),
                              image_paths=[f"processed/default/policy/cpl_1/page_{p}.png" for p in (1, 2)],
                              lob="comprehensive_personal_liability", tenant_id="default")
    rows = _rows(document)
    sent = _serve(rows, document, lob="comprehensive_personal_liability", hint=None, read_pages=None)
    _assert_identical(sent, rows)
    assert set(_hints(sent)) == {render_hint("line_named", line="comprehensive_personal_liability")}


@pytest.mark.parametrize("mode", ["off", "shadow"])
def test_the_extraction_server_tells_a_callers_no_schema_line_its_line(tmp_path, monkeypatch, mode):
    from artifact_registry.blob_client import BlobClient, InMemoryBackend
    from inference_core.model_runner import EchoBackend, load_model
    from serving.lob_detection.decide import DetectionSettings
    from testing.extract_server import ExtractService
    from tests.test_extract_server import ANSWER, PDF, fake_ocr

    settings = DetectionSettings(mode=mode)
    monkeypatch.setattr("serving.lob_detection.decide.detection_settings", lambda config=None: settings)
    backend = EchoBackend(ANSWER)
    model = load_model("base", BlobClient(backend=InMemoryBackend(), container="main", raw_container="raw"),
                       backend_impl=backend)
    service = ExtractService(model, fake_ocr(), tmp_path, start=False)
    job = service.submit(PDF, name="cpl.pdf", lob="comprehensive_personal_liability")
    service.run(job)
    assert job.status == "done", job.error
    assert backend.calls
    assert set(_hints([c["messages"] for c in backend.calls])) == {render_hint("line_named", line="comprehensive_personal_liability")}

    backend.calls.clear()
    job = service.submit(PDF, name="pa.pdf", lob="personal_auto")             # a line with its own schema
    service.run(job)
    assert job.status == "done", job.error
    assert set(_hints([c["messages"] for c in backend.calls])) == {None}


def test_the_azure_worker_tells_a_callers_no_schema_line_its_line(tmp_path):
    from tests.test_azure_service import Service

    service = Service(tmp_path, lines=("comprehensive_personal_liability",))
    job_id = service.submit(lob="comprehensive_personal_liability")["job_id"]
    worker = service.worker()
    assert worker.poll_once()
    assert service.status(job_id)["status"] == "fields_ready"
    assert service.backend.calls
    assert set(_hints([c["messages"] for c in service.backend.calls])) == {
        render_hint("line_named", line="comprehensive_personal_liability")}


# --------------------------------------------------------------------------
# Package flags G15 / G19 (spec section 7)
# --------------------------------------------------------------------------


def _read(fake, pmap, part_model="base"):
    from serving.package.package_reads import PackageSettings, read_package

    return read_package(
        source_id="doc-1", name="pkg.pdf", image_paths=[f"p{i}.png" for i in range(1, 7)],
        page_texts={i: f"page {i}" for i in range(1, 7)}, modality_mode="ocr_plus_image", package_map=pmap,
        model=object(), classifier=object(), calibration={}, adapter="policy-v5",
        settings=PackageSettings(read="hinted", part_model=part_model), extract_fn=fake)


def test_a_line_with_no_pages_of_its_own_is_read_over_the_declarations_page_and_flagged():
    from serving.package.types import FLAG_LINE_WITHOUT_PAGES, PackageMap
    from tests.test_package_reads import FakeExtract

    pmap = PackageMap(page_count=6, lines=("gl", "property"), pages_by_line={"gl": (3, 4, 5, 6)},
                      common_pages=(1, 2), declarations_page=1)
    fake = FakeExtract()
    result = _read(fake, pmap)
    prop = next(r for r in fake.requests if r.known_lob == "property")
    assert prop.read_pages == (1,)                                       # the declarations page alone
    parts = {p.line: p for p in result.parts}
    assert FLAG_LINE_WITHOUT_PAGES in parts["property"].flags and FLAG_LINE_WITHOUT_PAGES not in parts["gl"].flags
    assert FLAG_LINE_WITHOUT_PAGES in result.flags and result.needs_review
    assert any("property line has no page of its own" in n and "declarations page (page 1) only" in n
               for n in result.package_map.notes)


def test_a_line_with_no_pages_and_no_declarations_page_is_a_flagged_failed_part():
    from serving.package.types import FLAG_LINE_WITHOUT_PAGES, FLAG_PART_FAILED, PackageMap
    from tests.test_package_reads import FakeExtract

    pmap = PackageMap(page_count=6, lines=("gl", "property"), pages_by_line={"gl": (3, 4, 5, 6)},
                      common_pages=(1, 2), declarations_page=None)
    result = _read(FakeExtract(), pmap)
    prop = next(p for p in result.parts if p.line == "property")
    assert prop.extraction is None and {FLAG_PART_FAILED, FLAG_LINE_WITHOUT_PAGES} <= set(prop.flags)
    assert FLAG_LINE_WITHOUT_PAGES in result.flags
    assert any("could not be read" in n for n in result.package_map.notes)


def test_a_failed_common_read_is_flagged_and_the_parts_are_kept():
    from serving.package.types import FLAG_COMMON_FAILED
    from tests.test_package_merge import package_map
    from tests.test_package_reads import FakeExtract

    result = _read(FakeExtract(fail=(None,)), package_map())
    common = result.parts[0]
    assert common.line is None and common.extraction is None and FLAG_COMMON_FAILED in common.flags
    assert FLAG_COMMON_FAILED in result.flags and result.needs_review
    assert [p["lob"] for p in result.extraction["lob_parts"]] == ["gl", "property"]
    assert all(p.extraction is not None for p in result.parts[1:])


# --------------------------------------------------------------------------
# The Azure worker's package part model (base / both / adapter)
# --------------------------------------------------------------------------


@pytest.fixture
def package_worker(tmp_path, monkeypatch):
    """The Azure service with a base model, detection on, the detectors finding a gl + property package, and
    a fixed package map; the package read itself (serving.package.package_reads) is the real one."""
    import sys
    from types import ModuleType

    pytest.importorskip("fastapi", reason="the [service] extra is not installed")
    pytest.importorskip("httpx", reason="the [service] extra is not installed")
    from serving.package.types import PackageMap
    from tests import test_azure_service as az
    from tests.test_lob_wiring import Detectors, package, use_settings

    use_settings(monkeypatch, mode="on")
    Detectors(monkeypatch, text_answer=package("text", ["gl", "property"]))
    maps = ModuleType("serving.package.package_map")
    maps.build_package_map = lambda texts, *, page_count, lines_hint=(): PackageMap(
        page_count=page_count, lines=tuple(lines_hint), pages_by_line={"gl": (2,), "property": (3,)},
        common_pages=(1,), declarations_page=1)
    maps.confirm_lines = lambda package_map, **kwargs: package_map
    monkeypatch.setitem(sys.modules, maps.__name__, maps)

    def run(part_model, *, release_served=True):
        monkeypatch.setenv("FIDEON_PACKAGE_PART_MODEL", part_model)
        service = az.Service(tmp_path, base_model=True)
        if not release_served:
            for runtime in service.runtime.tenants.values():
                runtime.release_model = None
        answer = service.client.post("/v1/extractions", content=az.PDF, headers={
            "Authorization": f"Bearer {az.KEY}", "Content-Type": "application/pdf"})
        assert answer.status_code == 202, answer.text
        job_id = answer.json()["job_id"]
        service.worker().poll_once()
        base_calls = service.runtime.tenant("default").base_model.backend.calls
        return service, service.status(job_id), job_id, base_calls

    return run


def test_part_model_both_reads_with_the_base_and_keeps_the_release_adapters_answer(package_worker):
    service, view, job_id, base_calls = package_worker("both")
    assert view["status"] == "done", view["error"]
    assert view["route"] == "package_read" and view["model"] == "base" and view["release"] == "v3"
    assert base_calls and service.backend.calls                     # the base and the release's LoRA both read
    final = service.get(f"/v1/extractions/{job_id}/result").json()
    parts = {p["line"]: p for p in final["output"]["package"]["parts"]}
    assert parts[None]["model"] == "base" and not parts[None]["compare"]          # the common read: base, once
    assert parts["gl"]["model"] == "base" and parts["gl"]["compare"] is True
    assert parts["property"]["compare"] is True
    assert "package:no_adapter_to_compare" not in final["output"]["review_flags"]


def test_part_model_adapter_reads_with_the_release_adapter(package_worker):
    service, view, job_id, base_calls = package_worker("adapter")
    assert view["status"] == "done", view["error"]
    assert view["model"] == "policy-v3" and view["release"] == "v3"
    assert service.backend.calls
    final = service.get(f"/v1/extractions/{job_id}/result").json()
    assert {p["model"] for p in final["output"]["package"]["parts"]} == {"adapter"}


def test_part_model_base_reads_with_the_base_alone(package_worker):
    service, view, _job_id, base_calls = package_worker("base")
    assert view["status"] == "done", view["error"]
    assert view["model"] == "base" and view["release"] is None and base_calls and not service.backend.calls


def test_with_no_release_adapter_both_reads_base_flagged_and_adapter_is_refused(package_worker):
    service, view, job_id, base_calls = package_worker("both", release_served=False)
    assert view["status"] == "done", view["error"] and base_calls and not service.backend.calls
    final = service.get(f"/v1/extractions/{job_id}/result").json()
    assert "package:no_adapter_to_compare" in final["output"]["review_flags"]
    _service, view, _job_id, _calls = package_worker("adapter", release_served=False)
    assert view["status"] == "failed" and "FIDEON_PACKAGE_PART_MODEL=adapter" in view["error"]


# --------------------------------------------------------------------------
# Coordinator findings A-E (the testing agent's scenarios name them too)
# --------------------------------------------------------------------------


def test_a_flag_inside_a_model_note_reaches_the_decision():
    """A (G6): the model detector prefixes each note with its page group; the flag still joins the decision -
    a defined flag only, never a word the model wrote."""
    from serving.lob_detection.decide import DetectionSettings, decide_lob
    from serving.lob_detection.types import FLAG_QUOTE_NOT_FOUND, DetectorResult

    model = DetectorResult(source="model", notes=(
        f"pages 1-4: {FLAG_QUOTE_NOT_FOUND}: cyber quote cited on page 1 is not printed there; dropped",
        "pages 1-4: lob:made_up_by_the_model is not a flag"))
    decision = decide_lob(None, page_texts={1: "x"}, image_paths=["p1.png"], model=object(),
                          generate=lambda *a, **k: None, settings=DetectionSettings(mode="shadow"),
                          text_detect=lambda *a, **k: DetectorResult(source="text"),
                          model_detect=lambda *a, **k: model)
    assert FLAG_QUOTE_NOT_FOUND in decision.flags and "lob:made_up_by_the_model" not in decision.flags


def test_lines_named_in_an_underlying_schedule_are_not_parts():
    """B: a personal umbrella's REQUIRED UNDERLYING INSURANCE lists homeowners and personal auto policies."""
    from serving.lob_detection.text_detector import detect_from_text, page_evidence

    page = ("# PERSONAL UMBRELLA LIABILITY POLICY DECLARATIONS\nRetained Limit $250\n"
            "# SCHEDULE OF UNDERLYING POLICIES\nHomeowners policy HO 3029174 - Personal Liability $300,000\n"
            "Personal auto policy PA 55018822 - Bodily Injury $250,000\n")
    result = detect_from_text({1: page})
    assert result.line == "personal_umbrella" and not result.package
    assert not [e for e in page_evidence(1, page) if e.signal == "title" and e.line != "personal_umbrella"]
    # The next markdown heading ends the schedule: a title after it counts again.
    after = page + "# HOMEOWNERS POLICY DECLARATIONS\n"
    assert [e.quote for e in page_evidence(1, after) if e.line == "homeowners" and e.signal == "title"] == [
        "HOMEOWNERS POLICY DECLARATIONS"]
    # In prose the same words open nothing.
    prose = "The underlying insurance must be maintained.\nHOMEOWNERS POLICY DECLARATIONS"
    assert any(e.line == "homeowners" and e.signal == "title" for e in page_evidence(1, prose))


def test_a_section_heading_for_a_line_nothing_else_names_starts_no_part():
    """B: a homeowners watercraft endorsement's "Section II - Liability" is no businessowners part."""
    from serving.package.package_map import build_package_map

    texts = {1: "# HOMEOWNERS POLICY DECLARATIONS\nPolicy Form: HO 00 03 05 11",
             2: "# WATERCRAFT\nHO 24 75 05 11\nTHIS ENDORSEMENT CHANGES THE POLICY.\nSection II - Liability",
             3: "# SCHEDULED PERSONAL PROPERTY ENDORSEMENT\nHO 04 61 05 11"}
    m = build_package_map(texts, page_count=3)
    assert m.lines == ("homeowners",) and m.pages_by_line["homeowners"] == (1, 2, 3)


def test_an_image_only_package_keeps_its_hinted_lines_and_an_empty_map_is_read_whole():
    """C: no text on any page - the hint is the backup; a map with no line is read whole, flagged."""
    from serving.package.package_map import build_package_map
    from serving.package.types import FLAG_NO_PARTS, PackageMap
    from tests.test_package_reads import FakeExtract

    m = build_package_map(dict.fromkeys(range(1, 5), ""), page_count=4, lines_hint=("gl", "property"))
    assert m.lines == ("gl", "property") and m.common_pages == (1, 2, 3, 4)
    assert m.pages_by_line == {"gl": (), "property": ()} and any("no page has text" in n for n in m.notes)
    empty = PackageMap(page_count=4, lines=(), pages_by_line={}, common_pages=(1, 2, 3, 4), declarations_page=1,
                       page_sources=dict.fromkeys(range(1, 5), "unassigned"))
    fake = FakeExtract()
    result = _read(fake, empty)
    assert FLAG_NO_PARTS in result.flags and result.needs_review
    assert len(fake.requests) == 1 and fake.requests[0].known_lob is None and fake.requests[0].hint is None


@pytest.mark.parametrize("heading, line", [
    ("CYBER LIABILITY INSURANCE POLICY DECLARATIONS", "cyber"),
    ("BUILDERS RISK COVERAGE DECLARATIONS", "builders_risk"),
    ("PHYSICIANS AND SURGEONS PROFESSIONAL LIABILITY POLICY DECLARATIONS", "pl"),
    ("INSURANCE AGENTS AND BROKERS ERRORS AND OMISSIONS LIABILITY POLICY DECLARATIONS", "professional_eo"),
])
def test_a_declarations_heading_naming_the_line_makes_the_text_detector_sure(heading, line):
    """D: headings with the usual filler words are titles; prose and denials are not."""
    from serving.lob_detection.text_detector import detect_from_text

    assert detect_from_text({1: f"Named Insured: A Person\n# {heading}\nLimit $1,000,000"}).line == line
    prose = f"Named Insured: A Person\nThis endorsement refers to the {heading.lower()} issued to you.\n"
    assert detect_from_text({1: prose}).line is None
    denied = f"Named Insured: A Person\n# THIS IS NOT A {heading}\n"
    assert detect_from_text({1: denied}).line is None


def test_a_tie_never_yields_a_line_and_a_business_insured_points_to_the_commercial_line():
    """E: construction and protection class name property, homeowners and dwelling fire alike."""
    from serving.lob_detection.decide import DetectionSettings, decide_lob
    from serving.lob_detection.text_detector import detect_from_text

    body = "# DECLARATIONS\nConstruction: Joisted Masonry   Protection Class: 4\n"
    person = detect_from_text({1: "Named Insured: Laura Chen\n" + body})
    assert person.line is None and any("tie" in n for n in person.notes)
    decision = decide_lob(None, page_texts={1: "x"}, image_paths=[], settings=DetectionSettings(mode="shadow"),
                          text_detect=lambda *a, **k: person)
    assert decision.lob is None and "text_tie" in decision.details          # no line picked by its name
    business = detect_from_text({1: "Named Insured: Riverbend Hardware LLC\n" + body})
    assert business.findings[0].line == "property" and {f.line for f in business.findings} == {"property"}


# --------------------------------------------------------------------------
# Training integration (A6's "needed from others")
# --------------------------------------------------------------------------


def test_a_packages_reads_are_merged_and_scored_each_on_its_own():
    """validation_generation.merged_windows groups by (source_id, mode, read): a package's common read and its
    part reads are never merged into one document; a whole-package score is refused until decided."""
    from evaluation.validation_generation import (
        ValidationGeneration,
        merged_package_documents,
        merged_windows,
    )
    from tests.test_selection_scores_as_served import ANSWER, GOLD, _row

    def window(read, lob):
        row = {**_row("ocr_plus_image"), "read": read, "lob": lob}
        return ValidationGeneration(row=row, golden=GOLD, extraction=ANSWER)

    plain = merged_windows([window(None, "gl")])
    assert len(plain) == 1 and "read" not in plain[0].metadata                 # an ordinary policy, as before
    reads = merged_windows([window("package_common", None), window("package_part:gl", "gl"),
                            window("package_part:property", "property")])
    assert sorted(d.metadata["read"] for d in reads) == ["package_common", "package_part:gl",
                                                          "package_part:property"]
    assert all(len(d.members) == 1 for d in reads)
    # Decided 2026-12-03: the gate scores a package per read; the merged-whole score is a later addition.
    with pytest.raises(NotImplementedError, match="scores a package per read"):
        merged_package_documents(reads)


def test_the_corpus_loader_reads_a_packages_part_golds():
    """orchestration.pipeline_dag.load_labeled_documents passes package_rows.load_package into SourceDocument."""
    from types import SimpleNamespace

    from artifact_registry import paths
    from artifact_registry.blob_client import BlobClient, InMemoryBackend
    from data_pipeline.dataset_builder.package_rows import part_gold_key
    from orchestration.pipeline_dag import load_labeled_documents

    client = BlobClient(backend=InMemoryBackend(), container="main")
    parts = {"declarations_page": 1, "common_pages": [1], "parts": [{"line": "gl", "pages": [2]},
                                                                     {"line": "property", "pages": [3]}]}
    for source_id, extra in (("pkg_0001", {"lob": "commercial_package", "package": parts}), ("gl_0001", {"lob": "gl"})):
        client.write_json(paths.golden_label("policy", source_id), {})
        client.write_json(paths.label_metadata("policy", source_id),
                          {"reviewer_id": "a.reviewer", "review_date": "2026-12-03", **extra})
        client.write_json(paths.ocr_meta("policy", source_id), {"page_count": 3, "mineru_version": "3.4.5",
                                                              "read_every_page_by_ocr": True})
        for page in (1, 2, 3):
            client.write_text(paths.processed_page("policy", source_id, page, "md"), f"page {page}")
            client.write_bytes(paths.processed_page("policy", source_id, page, "png"), b"PNG")
    for line in ("gl", "property"):
        client.write_json(part_gold_key("policy", "pkg_0001", line), {})
    documents = {d.source_id: d for d in load_labeled_documents(
        SimpleNamespace(client=client, doc_types=["policy"], tenant_id=None))}
    package = documents["pkg_0001"].package
    assert package is not None and package.lines == ("gl", "property") and set(package.part_golds) == {"gl", "property"}
    assert documents["gl_0001"].package is None


# --------------------------------------------------------------------------
# The package map on the text detector's REAL evidence (signal names aligned)
# --------------------------------------------------------------------------

PACKAGE_PAGES = {
    1: "Named Insured: Riverbend Hardware LLC\n# COMMON POLICY DECLARATIONS\nIL DS 00 09 08\n"
       "THIS POLICY CONSISTS OF THE FOLLOWING COVERAGE PARTS FOR WHICH A PREMIUM IS INDICATED.\n"
       "<table><tr><td>Commercial General Liability Coverage Part</td><td>$4,108</td></tr>"
       "<tr><td>Commercial Property Coverage Part</td><td>$6,412</td></tr>"
       "<tr><td>Business Auto Coverage Part</td><td>$3,020</td></tr></table>",
    2: "# COMMON POLICY CONDITIONS\nIL 00 17 11 98\nAll Coverage Parts included in this policy are subject to "
       "the following conditions.",
    3: "# COMMERCIAL GENERAL LIABILITY COVERAGE PART DECLARATIONS\nEach Occurrence Limit $1,000,000\n"
       "General Aggregate Limit $2,000,000\nCG DS 01 10 01",
    4: "# COMMERCIAL GENERAL LIABILITY COVERAGE FORM\nCG 00 01 04 13\nSECTION I - COVERAGES",
    5: "Classification: Hardware Stores  Code 52134  Gross Sales $3,400,000",
    6: "# SCHEDULE OF FORMS AND ENDORSEMENTS\nThe forms below apply to this coverage part.\n"
       "IL DS 00 09 08 Common Policy Declarations\nCP 00 10 10 12 Building and Personal Property Coverage Form",
    7: "# COMMERCIAL PROPERTY COVERAGE PART DECLARATIONS\nBuilding $1,450,000\nCP DS 00 10 00",
    8: "# BUILDING AND PERSONAL PROPERTY COVERAGE FORM\nCP 00 10 10 12\nA. Coverage",
    9: "# BUSINESS AUTO COVERAGE PART DECLARATIONS\nCovered Autos Liability Symbol 1 $1,000,000\nCA DS 03 10 13",
    10: "Veh 1  2021 Chevrolet Silverado  VIN 1GC4YNEY5MF123456\nGaraging address: 400 Main Street",
}


def test_the_package_map_reads_the_text_detectors_real_signals():
    """build_package_map with the text detector's own page_evidence (no fake evidence): the master page found
    from its head, the common conditions common, each part from its declarations to the next, a page with
    no banner continuing its part - and a forms schedule naming "IL DS 00 ... Common Policy Declarations" in
    its body is not taken for the master page."""
    from serving.lob_detection.text_detector import page_evidence
    from serving.package.package_map import build_package_map

    signals = {e.signal for page, text in PACKAGE_PAGES.items() for e in page_evidence(page, text)}
    # The names the package map reads (package_map's constants say why): every package clue is package:<id>.
    assert {"package:common_policy_declarations", "package:il_ds_00", "package:parts_listing"} <= signals
    assert not any(s.startswith(("common", "form_prefix:IL")) or "master" in s for s in signals)
    m = build_package_map(PACKAGE_PAGES, page_count=10, lines_hint=("gl", "property", "auto"))
    # Page 6, a forms schedule printing common forms, is common - but not the master page (page 1 is).
    assert m.declarations_page == 1 and m.common_pages == (1, 2, 6)
    assert m.lines == ("gl", "property", "auto")
    assert m.pages_by_line == {"gl": (3, 4, 5), "property": (7, 8), "auto": (9, 10)}
    assert m.all_pages() == tuple(range(1, 11))


# --------------------------------------------------------------------------
# Review R1 (decision chain) and R2 (package read, training)
# --------------------------------------------------------------------------

GL_THEN_PROPERTY = {1: "# COMMERCIAL GENERAL LIABILITY DECLARATIONS\nNamed Insured: Acme LLC\nEach Occurrence $1,000,000",
                    2: "CG 00 01 04 13", 3: "terms", 4: "terms",
                    5: "# COMMERCIAL PROPERTY DECLARATIONS\nBuilding limit $2,000,000", 6: "CP 00 10 10 12"}


def _sure(source, line, pages=(1,)):
    from serving.lob_detection.types import DetectorResult, Evidence, LineFinding

    return DetectorResult(source=source, findings=(LineFinding(line, 0.95, (Evidence(line, 1, line, source),)),),
                          line=line, confidence=0.95, pages_read=tuple(pages))


def test_r1_h1_mode_on_reads_every_page_before_anything_goes_straight_through():
    """Text and model agree on gl after page 1; the text detector, reading on, finds property on page 5."""
    from serving.lob_detection.decide import DetectionSettings, decide_lob

    decision = decide_lob(None, page_texts=GL_THEN_PROPERTY, image_paths=[f"p{i}.png" for i in range(6)],
                          model=object(), generate=lambda *a, **k: None, settings=DetectionSettings(mode="on"),
                          model_detect=lambda *a, **k: _sure("model", "gl"))
    assert decision.needs_review is True
    assert {"lob:full_read_differs", "lob:package"} <= set(decision.flags)
    one_line = {1: GL_THEN_PROPERTY[1], 2: GL_THEN_PROPERTY[2], 3: "terms"}
    clean = decide_lob(None, page_texts=one_line, image_paths=["a", "b", "c"], model=object(),
                       generate=lambda *a, **k: None, settings=DetectionSettings(mode="on"),
                       model_detect=lambda *a, **k: _sure("model", "gl"))
    assert clean.lob == "gl" and clean.needs_review is False and set(clean.text.pages_read) == {1, 2, 3}


def test_r1_h1_a_detected_line_is_checked_again_on_the_full_text_in_phase_2():
    from types import SimpleNamespace

    from serving.lob_detection.decide import DetectionSettings, check_on_full_text

    result = SimpleNamespace(review_flags=[], route_info={})
    detected = {"lob": "gl", "source": "text", "package": False, "flags": ["lob:detected_text"], "details": {}}
    found = check_on_full_text(None, detected, result, GL_THEN_PROPERTY, DetectionSettings(mode="on"))
    assert found is not None and found["needs_review"] is True
    assert {"lob:full_read_differs", "lob:package"} <= set(result.review_flags)


def test_r1_h2_any_doubt_flag_holds_even_when_both_detectors_agree():
    from serving.lob_detection.decide import DetectionSettings, decide_lob, record_decision
    from serving.lob_detection.types import DetectorResult, LineFinding

    model = DetectorResult(source="model", findings=(LineFinding("gl", 0.95),), line="gl", confidence=0.95,
                           notes=("lob:model_package_unsupported: the model called it a package",))
    texts = {1: GL_THEN_PROPERTY[1]}
    decision = decide_lob(None, page_texts=texts, image_paths=["a"], model=object(), generate=lambda *a, **k: None,
                          settings=DetectionSettings(mode="on"), model_detect=lambda *a, **k: model)
    assert "lob:model_package_unsupported" in decision.flags and decision.needs_review is True

    class Result:
        review_flags: list = []
        route_info: dict = {}
        line_of_business = None

    assert "lob:model_package_unsupported" in record_decision(Result(), decision).review_flags


def test_r1_m1_a_generic_or_wrong_line_quote_never_makes_the_model_sure():
    from serving.lob_detection import model_detector as md

    page = {1: "COMMERCIAL GENERAL LIABILITY POLICY\nLimit 100 each"}
    for line, quote in (("cyber", "Policy"), ("wc", "100"), ("cyber", "COMMERCIAL GENERAL LIABILITY")):
        answer, _notes = md.verify_quotes({"lines": [{"line": line, "confidence": 0.97,
                                                      "evidence": [{"page": 1, "quote": quote}]}]}, page)
        assert not any(ev["strong"] for ev in answer["lines"][0]["evidence"]), quote
    answer, _notes = md.verify_quotes({"lines": [{"line": "gl", "confidence": 0.97, "evidence": [
        {"page": 1, "quote": "COMMERCIAL GENERAL LIABILITY POLICY"}]}]}, page)
    assert answer["lines"][0]["evidence"][0]["strong"] is True


def test_r1_m2_quotes_read_only_the_cited_pages_and_their_neighbours():
    from serving.lob_detection import model_detector as md
    from serving.lob_detection.decide import ProgressivePages

    asked = []

    def reader(pages):
        asked.append(list(pages))
        return {p: "COMMERCIAL GENERAL LIABILITY DECLARATIONS" for p in pages}

    pages = ProgressivePages(reader, 40, run_pages=1)
    md.verify_quotes({"lines": [{"line": "gl", "confidence": 0.95, "evidence": [
        {"page": 1, "quote": "COMMERCIAL GENERAL LIABILITY"}]}]}, pages)
    # Page 1 and its neighbour (ProgressivePages reads in runs: at most one page beyond) - never all 40.
    assert max(p for run in asked for p in run) <= 3


def test_r1_m3_a_callers_part_of_a_package_is_flagged_and_held():
    from serving.lob_detection.decide import DetectionSettings, decide_lob

    for caller in ("gl", "property"):
        decision = decide_lob(caller, page_texts=GL_THEN_PROPERTY, image_paths=[], settings=DetectionSettings(mode="on"))
        assert decision.lob == caller and "lob:package" in decision.flags and decision.needs_review


def test_r1_m4_a_callers_package_with_no_parts_but_a_sure_line_is_doubted():
    from serving.lob_detection.decide import DetectionSettings, decide_lob, unavailable_package

    texts = {1: GL_THEN_PROPERTY[1], 2: GL_THEN_PROPERTY[2]}
    decision = decide_lob("commercial_package", page_texts=texts, image_paths=[], settings=DetectionSettings(mode="on"))
    assert decision.lob == "commercial_package" and decision.flags == ("lob:caller_disagrees",) and decision.needs_review
    package = decide_lob("commercial_package", page_texts=GL_THEN_PROPERTY, image_paths=[],
                         settings=DetectionSettings(mode="shadow"))
    assert package.package
    single = unavailable_package(package, "no base model")
    assert single.lob == "commercial_package" and not single.package and single.needs_review
    assert "lob:package_read_unavailable" in single.flags


def test_r1_m5_the_model_is_never_offered_the_package_or_the_catch_all():
    from serving.lob_detection.decide import DetectionSettings, decide_lob
    from serving.lob_detection.types import DetectorResult

    asked = {}

    def model_detect(*args, lines, **kwargs):
        asked["lines"] = lines
        return DetectorResult(source="model")

    decide_lob(None, page_texts={1: "x"}, image_paths=["a"], model=object(), generate=lambda *a, **k: None,
               settings=DetectionSettings(mode="shadow"), text_detect=lambda *a, **k: DetectorResult(source="text"),
               model_detect=model_detect)
    assert not {"commercial_package", "business_owners", "other"} & set(asked["lines"]) and "gl" in asked["lines"]


def test_r1_l4_two_sure_lines_of_one_confusable_group_are_not_a_package():
    from tests.test_lob_model_detector import FakeGenerate, _answer, _detect, _pages

    texts = _pages(2, p1="# HOMEOWNERS POLICY DECLARATIONS", p2="# DWELLING FIRE POLICY")
    generate = FakeGenerate({1: _answer(("homeowners", 0.95, [(1, "HOMEOWNERS POLICY DECLARATIONS")]),
                                        ("dwelling_fire", 0.95, [(2, "DWELLING FIRE POLICY")]))})
    result = _detect(generate, 2, texts)
    assert result.package is False and result.line is None
    assert any("confusable" in note for note in result.notes)


def test_r1_l5_the_bars_are_checked_against_the_detectors_own():
    from common.config import ConfigError
    from serving.lob_detection.decide import detection_settings

    with pytest.raises(ConfigError, match="model_sure"):
        detection_settings({"routing": {"lob_detection": {"model_sure": 0.6, "model_uncertain": 0.5}}})
    with pytest.raises(ConfigError, match="text_sure"):
        detection_settings({"routing": {"lob_detection": {"text_sure": 0.5}}})


def test_r1_l1_the_record_keeps_a_short_why():
    from serving.lob_detection.decide import DetectionSettings, decide_lob, decision_record

    decision = decide_lob(None, page_texts={1: "nothing"}, image_paths=[], settings=DetectionSettings(mode="shadow"))
    why = decision_record(decision)["why"]
    assert set(why) == {"text_notes", "model_notes", "model_reasoning"} and why["text_notes"]


def _plan_read(part_model, lines=("gl",)):
    """read_package through the real serving.pipeline.extract with a serving plan whose release covers only
    ``lines`` - as the RunPod handler reads - and the worker's image-only request with page text."""
    from artifact_registry.blob_client import BlobClient, InMemoryBackend
    from inference_core.model_runner import EchoBackend, load_model
    from serving.doc_type_classifier import StaticClassifier
    from serving.package.package_reads import PackageSettings, read_package
    from serving.package.types import PackageMap
    from serving.read_settings import ReadSettings
    from serving.release_router import ServingPlan
    from tests.test_azure_service import ANSWER, release
    from tests.test_serving_pipeline import CALIBRATION

    backend = EchoBackend(ANSWER)
    model = load_model("base", BlobClient(backend=InMemoryBackend(), container="main", raw_container="raw"),
                       backend_impl=backend)
    texts = {1: "Policy Number PA-1\nCOMMON POLICY DECLARATIONS", 2: "COMMERCIAL GENERAL LIABILITY", 3: "PROPERTY"}
    pmap = PackageMap(page_count=3, lines=("gl", "property"), pages_by_line={"gl": (2,), "property": (3,)},
                      common_pages=(1,), declarations_page=1, page_sources=dict.fromkeys((1, 2, 3), "markdown"))
    settings = ReadSettings.endpoint(adapter_map=None, plan=ServingPlan(release=release(lines)), release_runtimes={},
                                     base_model_loaded=True)
    read = read_package(source_id="d1", name="p.pdf", image_paths=["a.png", "b.png", "c.png"], page_texts=texts,
                        modality_mode="image_only", package_map=pmap, model=model, classifier=StaticClassifier("policy"),
                        calibration=CALIBRATION, adapter="policy-v3",
                        settings=PackageSettings(read="hinted", part_model=part_model), read_settings=settings)
    return read, backend


def test_r2_h3_a_part_the_release_does_not_cover_is_read_against_its_own_schema_not_the_fallback():
    read, backend = _plan_read("both")
    parts = {p.line: p for p in read.parts}
    assert "route:lob_fallback_used" not in parts["property"].flags and "route:lob_fallback_used" not in parts["gl"].flags
    assert parts["property"].schema_key == "policy:property"
    # The base reads with no adapter, the comparison with the release's: the model that read is the one named.
    assert {c["adapter"] for c in backend.calls} == {None, "policy-v3"}


def test_r1_m6_r2_h4_image_only_part_reads_are_held_to_the_printed_text():
    read, _backend = _plan_read("base")
    assert all(p.printed_checked for p in read.parts if p.extraction is not None)


def test_r2_h1_h2_the_adapters_answers_and_unmerged_parts_are_delivered():
    from serving.lob_detection.decide import package_output
    from serving.lob_detection.types import LobDecision
    from serving.package.package_reads import PackageSettings, read_package
    from serving.package.types import FLAG_MANY_PARTS, PackageMap
    from tests.test_package_reads import FakeExtract

    decision = LobDecision(lob=["gl", "property"], source="caller", package=True, package_lines=("gl", "property"),
                           flags=("lob:package",), needs_review=True)
    pmap = PackageMap(page_count=6, lines=("gl", "property"), pages_by_line={"gl": (3, 4), "property": (5, 6)},
                      common_pages=(1, 2), declarations_page=1)
    read = read_package(source_id="d", name="p.pdf", image_paths=[f"p{i}" for i in range(6)],
                        page_texts={i: f"page {i}" for i in range(1, 7)}, modality_mode="ocr_plus_image",
                        package_map=pmap, model=object(), classifier=object(), calibration={}, adapter="policy-v5",
                        settings=PackageSettings(read="hinted", part_model="both", max_parts=1),
                        extract_fn=FakeExtract())
    out = package_output(read, decision)
    comparison = {c["line"]: c for c in out["package"]["comparison"]}
    assert set(comparison) == {"gl", "property"} and comparison["gl"]["extraction"]["carrier"]["name"]["raw"] == \
        "read by the adapter"
    assert FLAG_MANY_PARTS in read.flags                                      # every part read, flagged
    assert out["package"]["unmerged_parts"] == []


def test_r2_h5_a_packages_reads_pair_apart_in_the_repeat_pass_and_reading_key():
    from evaluation.validation_generation import _with_document_repeat, _with_repeat, reading_key

    def meta(read):
        return {"source_id": "cp_1", "modality_mode": "ocr_plus_image", "sections": None, "read": read}

    first = [({}, {"a": 1}, meta("package_common")), ({}, {"a": 2}, meta("package_part:gl"))]
    second = [({}, {"a": 10}, meta("package_common")), ({}, {"a": 20}, meta("package_part:gl"))]
    from evaluation.run_eval import REPEAT_ANSWER

    paired = _with_document_repeat(first, second)
    assert [m[REPEAT_ANSWER]["a"] for _g, _a, m in paired] == [10, 20]       # each read its own, no collision
    with pytest.raises(ValueError, match="out of step"):
        _with_repeat(first, list(reversed(second)))
    row = {"source_id": "cp_1", "sections": "declarations", "window_index": 0, "window_pages": [1]}
    assert reading_key(row) != reading_key({**row, "read": "package_part:gl"})
    assert reading_key(row) == reading_key({**row, "read": None})              # any other row keeps its key


def test_r2_m1_a_package_read_is_scored_as_its_line_and_the_document_as_a_package():
    from evaluation.validation_generation import ValidationGeneration
    from tests.test_selection_scores_as_served import ANSWER, GOLD, _row

    row = {**_row("ocr_plus_image"), "read": "package_common", "line": "commercial_package", "lob": None}
    metadata = ValidationGeneration(row=row, golden=GOLD, extraction=ANSWER).metadata
    assert metadata["read"] == "package_common" and metadata["line"] == "commercial_package"
    from evaluation.run_eval import build_report

    gold = {"policy": {"policy_number": {"raw": "P-1", "parsed": "P-1", "page_ref": [1]}}}

    def triple(read, line, lob):
        return (gold, gold, {"source_id": "cp_1", "doc_type": "policy", "modality_mode": "ocr_plus_image",
                             "is_scanned": False, "page_count": 1, "lob": lob, "read": read, "line": line})

    report = build_report("v", [triple("package_common", "commercial_package", None),
                                triple("package_part:gl", "gl", "gl")])
    assert report.per_document_lines() == {"cp_1": "commercial_package"}


def test_r2_m2_part_field_flags_name_their_read():
    from serving.lob_detection.decide import _read_flag

    assert _read_flag("coverages[0].premium:low_confidence", "part_2") == "part_2/coverages[0].premium:low_confidence"
    assert _read_flag("route:package_fallback", "part_2") == "route:package_fallback"
    assert _read_flag("window_failed:decl:p2", "part_1") == "window_failed:decl:p2"


def test_r2_m3_a_part_read_is_held_to_its_own_pages_only():
    from types import SimpleNamespace

    from serving.stages.printed import _read_pages_only

    texts = {1: "a", 2: "b", 3: "c"}
    assert _read_pages_only(SimpleNamespace(read_pages=(1, 3)), texts) == {1: "a", 3: "c"}
    assert _read_pages_only(SimpleNamespace(read_pages=None), texts) == texts


def test_r2_m4_two_parts_reading_one_section_differently_are_flagged_and_both_kept():
    from serving.package.package_merge import FLAG_PART_VALUE_CONFLICT, merge_package
    from serving.package.types import PackageMap
    from tests.test_package_merge import common_doc, gl_doc, part, property_doc

    def env(value):
        return {"raw": value, "parsed": value, "page_ref": [3], "confidence": {"score": 1.0, "source": "model"},
                "flagged": False}

    gl, prop = gl_doc(), property_doc()
    gl["claims_made_terms"] = {"retroactive_date": env("01/01/2010")}
    prop["claims_made_terms"] = {"retroactive_date": env("01/01/2015")}
    pmap = PackageMap(page_count=6, lines=("gl", "property"), pages_by_line={"gl": (3, 4), "property": (5, 6)},
                      common_pages=(1, 2), declarations_page=1)
    read = merge_package(part(None, common_doc(), pages=(1, 2)), [part("gl", gl), part("property", prop, (1, 5, 6))],
                         pmap)
    assert FLAG_PART_VALUE_CONFLICT in read.flags
    assert read.conflicts and read.conflicts[0]["path"].startswith("claims_made_terms")
    assert read.conflicts[0]["part_id"] == "part_2" and read.conflicts[0]["kept_from"] == "part_1"


def test_r2_m5_a_declarations_row_read_by_two_parts_is_kept_once_and_look_alikes_are_flagged():
    from serving.package.package_merge import FLAG_POSSIBLE_DUPLICATES, _dedupe_rows

    def env(value, page):
        return {"raw": value, "parsed": value, "page_ref": [page]}

    def coverage(part_id, page):
        return {"coverage_id": f"cov_{part_id}", "part": part_id, "coverage_code": "X", "coverage_name": env("Y", page)}

    merged = {"coverages": [coverage("part_1", 1), coverage("part_2", 1)]}
    notes: list[str] = []
    assert _dedupe_rows(merged, 1, notes) is False and len(merged["coverages"]) == 1 and "one kept" in notes[0]
    merged = {"coverages": [coverage("part_1", 3), coverage("part_2", 5)]}
    assert _dedupe_rows(merged, 1, notes) is True and len(merged["coverages"]) == 2
    assert FLAG_POSSIBLE_DUPLICATES == "package:possible_duplicate_rows"


def test_r2_m7_a_page_left_common_inside_a_part_is_shared_with_that_part():
    from serving.package.package_map import build_package_map

    texts = {1: "# COMMON POLICY DECLARATIONS\nIL DS 00 09 08",
             2: "# COMMERCIAL GENERAL LIABILITY COVERAGE PART DECLARATIONS\nCG DS 01",
             3: "IMPORTANT NOTICE\nIL 09 85 01 08 Disclosure",
             4: "Classification Hardware Stores Code 52134 Gross Sales $3,400,000"}
    m = build_package_map(texts, page_count=4)
    assert 4 in m.common_pages and m.shared_pages == {"gl": (4,)}
    assert 4 in m.part_pages("gl") and "package:page_shared" in m.flags
    assert m.all_pages() == (1, 2, 3, 4)


def test_r2_m8_package_golds_that_disagree_with_the_map_are_refused(tmp_path):
    import copy

    from artifact_registry.blob_client import BlobClient, InMemoryBackend
    from data_pipeline.ingestion.import_prepared import ImportError_, import_document, read_prepared
    from tests.test_package_training_rows import PART_GOLDS, prepared

    client = BlobClient(backend=InMemoryBackend(), container="main", raw_container="raw")
    wrong_line = copy.deepcopy(PART_GOLDS)
    wrong_line["gl"]["lob_parts"] = [{"part_id": "part_1", "lob": "property"}]
    with pytest.raises(ImportError_, match="not its own line"):
        import_document(read_prepared(prepared(tmp_path / "a", part_golds=wrong_line)), "policy", client,
                        mineru_version="4.0.12")
    wrong_page = copy.deepcopy(PART_GOLDS)
    wrong_page["gl"]["coverages"][0]["coverage_name"]["page_ref"] = [5]          # a property page
    with pytest.raises(ImportError_, match="outside the gl part"):
        import_document(read_prepared(prepared(tmp_path / "b", part_golds=wrong_page)), "policy", client,
                        mineru_version="4.0.12")


def test_r2_m8_a_parts_unprinted_values_stay_with_the_part():
    from data_pipeline.ingestion.prepare_bundles import _common_notes

    notes = [("printed nowhere", "policy.policy_number"), ("printed nowhere", "gl part: coverages[0].premium")]
    assert _common_notes(notes, {"golds": {"gl": {}}}) == [notes[0]]
    assert _common_notes(notes, None) == notes


def test_r2_l2_the_line_question_is_its_own_full_resolution_task_and_the_classifier_is_unchanged():
    from common.adapter import ADAPTER
    from common.config import pixel_budget, sequence_for_task, vision_for_task
    from common.tasks import FULL_RESOLUTION_TASKS, Task

    classify = sequence_for_task("classify")
    assert (classify["max_seq_len"], classify["max_output_tokens"]) == (4096, 128)
    assert sequence_for_task("lob_detection")["max_output_tokens"] == 1024
    # The serving engine resizes every page to pixel_budget() (extract's): training sees the same pixels.
    assert vision_for_task("lob_detection")["max_pixels"] == vision_for_task("extract")["max_pixels"]
    assert Task.LOB_DETECTION in FULL_RESOLUTION_TASKS and Task.LOB_DETECTION in ADAPTER.tasks
    assert pixel_budget(ADAPTER.tasks) == pixel_budget()


def test_r2_l3_a_packages_rows_are_one_commercial_package_document_for_rotation_and_rehearsal():
    from training.corpus_view import _document_line

    assert _document_line({"read": "package_part:gl", "line": "gl", "lob": "gl"}) == "commercial_package"
    assert _document_line({"read": "package_common", "line": "commercial_package"}) == "commercial_package"
    assert _document_line({"lob": "gl"}) == "gl"


def test_r2_l5_the_confirm_call_cannot_add_the_businessowners_policy_or_a_container():
    from serving.package.package_map import confirm_choices

    assert not {"business_owners", "commercial_package", "other"} & set(confirm_choices())
    assert {"boppr", "bopgl", "gl"} <= set(confirm_choices())


def test_r2_m6_a_parts_own_declarations_page_is_not_the_common_one():
    from serving.package.package_map import build_package_map

    texts = {1: "# COMMERCIAL GENERAL LIABILITY COVERAGE PART DECLARATIONS\nCG DS 01",
             2: "# COMMERCIAL PROPERTY COVERAGE PART DECLARATIONS\nCP DS 00"}
    m = build_package_map(texts, page_count=2)
    assert m.declarations_page is None and m.part_pages("gl") == (1,) and m.part_pages("property") == (2,)


def test_r1_m4b_a_package_with_no_base_model_is_read_once_against_the_fallback_flagged_not_refused(tmp_path,
                                                                                               monkeypatch):
    pytest.importorskip("fastapi", reason="the [service] extra is not installed")
    from tests import test_azure_service as az
    from tests.test_lob_wiring import Detectors, package, use_settings

    use_settings(monkeypatch, mode="shadow")
    Detectors(monkeypatch, text_answer=package("text", ["gl", "property"]))
    service = az.Service(tmp_path, lines=("commercial_package",))                # no base model
    job_id = service.submit(lob="commercial_package")["job_id"]
    service.worker().poll_once()
    view = service.status(job_id)
    assert view["status"] == "fields_ready", view["error"]
    fields = service.get(f"/v1/extractions/{job_id}/result").json()
    assert "lob:package_read_unavailable" in fields["output"]["review_flags"]
    assert fields["needs_review"] is True and fields["lob_detection"]["package"] is False


def test_r1_l2_a_callers_list_in_fields_first_is_read_part_by_part(tmp_path, monkeypatch):
    from artifact_registry.blob_client import BlobClient, InMemoryBackend
    from inference_core.model_runner import EchoBackend, load_model
    from testing.extract_server import ExtractService
    from tests.test_extract_server import ANSWER, PDF, _FieldsFirstReader, detection_mode
    from tests.test_lob_wiring import PackageHooks

    detection_mode(monkeypatch, "shadow")
    hooks = PackageHooks(monkeypatch)

    engine = load_model("base", BlobClient(backend=InMemoryBackend(), container="main", raw_container="raw"),
                        backend_impl=EchoBackend(ANSWER))
    service = ExtractService(engine, _FieldsFirstReader(), tmp_path, start=False, default_mode="fields_first")
    job = service.submit(PDF, name="pkg.pdf", lob="gl,property")
    service.run(job)
    assert job.status == "done", job.error
    assert job.summary.get("package_read") is True and "read" in hooks.calls
