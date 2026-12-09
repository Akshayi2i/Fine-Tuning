"""The post-OCR value check, and the smoke run's selection and commands."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from artifact_registry import paths
from artifact_registry.blob_client import BlobClient, InMemoryBackend
from data_pipeline.ocr_check import (
    OcrCheckReport,
    check_document,
    document_facts,
    document_problems,
    run_check,
    verdict,
    write_report,
)


def env(raw, page=1):
    return {"raw": raw, "parsed": raw, "confidence": {"score": 1.0}, "page_ref": [page], "flagged": False}


LABEL = {
    "named_insured": {"primary_name": env("Jane Fake")},
    "policy": {"policy_number": env("HO-999", page=2)},
    "homeowners": {"coverage_a": env("$300,000"), "coverage_b": env("$30,000")},
    "premium": {"total": env("$1,234.00", page=2)},
    "forms": [{"form_number": env("HO 00 03")}],
    "fideon:filled": {"paths": ["homeowners.coverage_b", "premium.total", "forms[0].form_number"]},
}
PAGES = ["DECLARATIONS\nNamed insured: JANE FAKE\nCoverage A $300,000\nPolicy HO-999",
         "Premium total $1,234.00\n| HO 00 03 | Homeowners 3 |"]


# --------------------------------------------------------------------------
# One document
# --------------------------------------------------------------------------


def test_each_value_is_judged_against_the_ocr_text_of_its_page():
    rows = {r.path: r for r in check_document("d1", LABEL, PAGES, kind="synthetic", line="homeowners")}
    assert rows["named_insured.primary_name"].result == "ok"
    assert rows["policy.policy_number"].result == "wrong_page"          # printed on page 1, cites page 2
    assert rows["homeowners.coverage_b"].result == "not_found"          # the fill-in added a value not there
    assert rows["premium.total"].result == "ok"
    assert rows["forms[0].form_number"].result == "wrong_page"          # cites page 1, printed on page 2


def test_a_code_is_found_whole_not_by_its_scattered_pieces():
    """A code-like value is matched as printed, not piece by piece: 'PAP-2025-0042'
    is not 'found' on a page that prints 'PAP-2099-0042' beside a stray 2025 and
    0042. check_document passes the raw value to the grounding check, not a
    normalised copy whose pieces become separate words (regression: that copy
    turned every such mis-paged code into a false 'ok' on scans)."""
    label = {"policy": {"policy_number": env("PAP-2025-0042", page=1)}}
    pages = ["Policy PAP-2099-0042 effective 2025 agency code 0042 here"]
    rows = {r.path: r for r in check_document("d1", label, pages, kind="real", line="personal_auto")}
    assert rows["policy.policy_number"].result == "not_found"


def test_added_fields_are_kept_apart_from_the_generators_own():
    rows = check_document("d1", LABEL, PAGES, kind="synthetic", line="homeowners")
    origin = {r.path: r.origin for r in rows}
    assert origin["homeowners.coverage_b"] == "added" and origin["named_insured.primary_name"] == "original"


# --------------------------------------------------------------------------
# The verdict
# --------------------------------------------------------------------------


def _report(original_ok, original_n, added_ok, added_n):
    from data_pipeline.ocr_check import Row

    rows = [Row("d", f"o{i}", "x", "1", "ok" if i < original_ok else "not_found", "", "original", "synthetic", "h")
            for i in range(original_n)]
    rows += [Row("d", f"a{i}", "x", "1", "ok" if i < added_ok else "not_found", "", "added", "synthetic", "h")
             for i in range(added_n)]
    return OcrCheckReport(rows=rows, documents=1)


def test_the_gate_passes_when_added_fields_hold_up_like_the_original_ones():
    passed, reason = verdict(_report(90, 100, 88, 100))
    assert passed and "gap 2.0%" in reason


def test_the_gate_fails_when_added_fields_are_not_on_the_page():
    passed, reason = verdict(_report(90, 100, 60, 100))
    assert not passed and "Fix the labels before training" in reason


# --------------------------------------------------------------------------
# From Blob, end to end
# --------------------------------------------------------------------------


def test_the_check_reads_labels_and_ocr_from_blob_and_writes_its_report(tmp_path):
    client = BlobClient(backend=InMemoryBackend(), container="main", raw_container="main")
    for sid, synthetic in (("s1", True), ("r1", False)):
        client.write_json(paths.golden_label("policy", sid, "smoke"), LABEL)
        client.write_json(paths.label_metadata("policy", sid, "smoke"), {"lob": "homeowners", "synthetic": synthetic})
        client.write_json(paths.ocr_meta("policy", sid, "smoke"), {"page_count": 2})
        for page, text in enumerate(PAGES, 1):
            client.write_text(paths.processed_page("policy", sid, page, "md", "smoke"), text)
    client.write_json(paths.golden_label("policy", "pending", "smoke"), LABEL)   # not OCR'd yet
    client.write_json(paths.label_metadata("policy", "pending", "smoke"), {"lob": "homeowners"})
    report = run_check(client, "policy", tenant_id="smoke")
    assert report.documents == 2 and report.skipped == {"not OCR'd yet": 1}
    summary = write_report(report, tmp_path)
    assert set(summary["by_kind"]) == {"real", "synthetic"}
    assert {"added", "original", "real documents"} == set(summary["by_origin_synthetic"])
    for name in ("summary.json", "value_checks.csv", "report.md"):
        assert (tmp_path / name).is_file()


# --------------------------------------------------------------------------
# Every document holds a floor of its own
# --------------------------------------------------------------------------


def _facts(sid, texts, found_of, *, document_kind="scanned", checkable=10):
    """A document of ``texts`` pages with ``found_of`` of ``checkable`` values found."""
    from data_pipeline.ocr_check import Row

    rows = [Row(sid, f"v{i}", "x", "1", "ok" if i < found_of else "not_found", "", "original", "real", "gl")
            for i in range(checkable)]
    return rows, document_facts(sid, rows, texts, kind="real", line="gl", document_kind=document_kind)


def _batch(*documents):
    rows, details = [], []
    for sid, texts, found, kind in documents:
        r, d = _facts(sid, texts, found, document_kind=kind)
        rows += r
        details.append(d)
    return OcrCheckReport(rows=rows, documents=len(details), details=details)


def test_a_blank_scan_in_a_healthy_batch_fails_the_batch():
    """The hole this closes: 3 good documents and one MinerU returned blank. The
    batch's found rate (27 of 40) passed it; the document's own floor does not."""
    good = ("page text " * 20,) * 2
    report = _batch(("a", good, 9, "hybrid"), ("b", good, 9, "hybrid"), ("c", good, 9, "scanned"),
                     ("blank_scan", ("", "   "), 0, "scanned"))
    assert report.rate(report.rows) >= 0.50                       # the batch alone would pass
    passed, reason = verdict(report)
    assert passed is False
    assert "blank_scan: none of its 2 page(s) has any OCR text" in reason and "a:" not in reason


def test_a_document_of_mostly_blank_pages_fails():
    mostly_blank = ("text",) * 2 + ("",) * 6
    problems = document_problems(_batch(("m", mostly_blank, 9, "scanned")).details)
    assert [sid for sid, _ in problems] == ["m"] and "6 of its 8 pages have no OCR text" in problems[0][1]
    # A scan's one blank back page is not a problem.
    assert document_problems(_batch(("ok", ("text",) * 9 + ("",), 9, "scanned")).details) == []


def test_the_floor_is_by_the_kind_of_document():
    """A hybrid's labels were audited against its text layer, so it must be found more often than a scan."""
    pages = ("page text " * 20,) * 2
    report = _batch(("hybrid_doc", pages, 5, "hybrid"), ("scan_doc", pages, 5, "scanned"))
    problems = dict(document_problems(report.details))
    assert "hybrid_doc" in problems and "scan_doc" not in problems       # 50%: under 60%, over 40%
    assert "a hybrid needs 60%" in problems["hybrid_doc"]
    # The floor is an option.
    assert document_problems(report.details, {"hybrid": 0.40}) == []
    assert {sid for sid, _ in document_problems(report.details, {"scanned": 0.9, "hybrid": 0.9})} == {
        "hybrid_doc", "scan_doc"}


def test_a_document_with_no_recorded_kind_is_held_to_the_default_floor():
    pages = ("page text " * 20,) * 2
    assert document_problems(_batch(("u", pages, 3, None)).details) != []          # 30% < 40%
    assert document_problems(_batch(("u", pages, 5, None)).details) == []


def test_the_report_names_the_documents_and_lists_the_values_for_review(tmp_path):
    pages = ("page text " * 20,) * 2
    report = _batch(("good", pages, 10, "hybrid"), ("weak", pages, 2, "scanned"))
    summary = write_report(report, tmp_path)
    assert summary["passed"] is False
    assert [d["source_id"] for d in summary["failing_documents"]] == ["weak"]
    review = (tmp_path / "needs_review.csv").read_text(encoding="utf-8").splitlines()
    assert review[0].startswith("source_id,line,path,raw") and len(review) == 1 + 8          # the 8 values not found
    assert all(line.startswith("weak,") for line in review[1:])
    assert "fail their own floor" in (tmp_path / "report.md").read_text(encoding="utf-8")


def test_blob_to_report_records_each_documents_kind_and_blank_pages(tmp_path):
    client = BlobClient(backend=InMemoryBackend(), container="main", raw_container="main")
    for sid, texts, kind in (("r1", PAGES, "hybrid"), ("blank", ["", ""], "scanned")):
        client.write_json(paths.golden_label("policy", sid, "smoke"), LABEL)
        client.write_json(paths.label_metadata("policy", sid, "smoke"),
                          {"lob": "homeowners", "synthetic": False, "document_kind": kind})
        client.write_json(paths.ocr_meta("policy", sid, "smoke"), {"page_count": 2})
        for page, text in enumerate(texts, 1):
            client.write_text(paths.processed_page("policy", sid, page, "md", "smoke"), text)
    report = run_check(client, "policy", tenant_id="smoke")
    by_id = {d.source_id: d for d in report.details}
    assert (by_id["r1"].document_kind, by_id["r1"].blank_pages) == ("hybrid", 0)
    assert (by_id["blank"].document_kind, by_id["blank"].blank_pages) == ("scanned", 2)
    assert verdict(report)[0] is False


# --------------------------------------------------------------------------
# The smoke run
# --------------------------------------------------------------------------


def _bundles(root: Path):
    specs = [("train", "homeowners", "A/homeowners/h1"), ("train", "homeowners", "A/homeowners/h2"),
             ("train", "personal_auto", "B/personal_auto/p1"), ("train", "motorcycle", "C/motorcycle/m1"),
             ("train", "dwelling_fire", "D/dwelling_fire/d1"), ("val", "homeowners", "A/homeowners/h3"),
             ("test", "personal_auto", "B/personal_auto/p2")]
    for split, lob, template in specs:
        for k in range(3):
            folder = root / f"{lob}__{template.rsplit('/', 1)[-1]}__synth_{k:03d}"
            folder.mkdir(parents=True)
            (folder / "metadata.json").write_text(json.dumps(
                {"split": split, "lob": lob, "template_id": template, "synthetic": k > 0}), encoding="utf-8")
            (folder / "document.pdf").write_bytes(b"%PDF")


def test_the_smoke_subset_takes_whole_families_across_lines(tmp_path):
    from orchestration.smoke_run import select_sources

    _bundles(tmp_path)
    chosen = select_sources(tmp_path, train_sources=4)
    metas = [json.loads((f / "metadata.json").read_text("utf-8")) for f in chosen]
    by_split = {s: {m["template_id"] for m in metas if m["split"] == s} for s in ("train", "val", "test")}
    assert len(by_split["train"]) == 4 and len(by_split["val"]) == 1 and len(by_split["test"]) == 1
    assert len({m["lob"] for m in metas if m["split"] == "train"}) == 4        # four different lines
    assert len(chosen) == 6 * 3                                                 # every twin of each source


def test_the_smoke_subset_needs_every_split(tmp_path):
    from orchestration.smoke_run import SmokeError, select_sources

    _bundles(tmp_path)
    with pytest.raises(SmokeError, match="val source"):
        select_sources(tmp_path, val_sources=2)


def test_the_smoke_subset_can_take_a_validation_and_a_test_source_of_every_line(tmp_path):
    from orchestration.smoke_run import parse_args, select_sources

    _bundles(tmp_path)
    for split, lob, template in [("val", "homeowners", "A/homeowners/h4"), ("val", "motorcycle", "C/motorcycle/m2"),
                                 ("test", "homeowners", "A/homeowners/h5"), ("test", "motorcycle", "C/motorcycle/m3")]:
        folder = tmp_path / f"{lob}__{template.rsplit('/', 1)[-1]}__synth_000"
        folder.mkdir()
        (folder / "metadata.json").write_text(json.dumps(
            {"split": split, "lob": lob, "template_id": template, "synthetic": False}), encoding="utf-8")
    args, _steps = parse_args(["--batch", "b", "--tenant", "smoke9", "--val-sources", "2", "--test-sources", "2"])
    chosen = select_sources(tmp_path, train_sources=args.train_sources, val_sources=args.val_sources,
                            test_sources=args.test_sources)
    metas = [json.loads((f / "metadata.json").read_text("utf-8")) for f in chosen]
    for split in ("val", "test"):
        assert len({m["lob"] for m in metas if m["split"] == split}) == 2        # one per line first
    assert parse_args(["--batch", "b", "--tenant", "smoke9"])[0].val_sources == 1  # as before by default


def test_the_smoke_subset_takes_families_of_few_pages_only(tmp_path):
    """Training time follows pages: the first commercial set's alphabetical pick
    held two 186-page policies, some 5 hours of training."""
    import pymupdf

    from orchestration.smoke_run import SmokeError, select_sources

    _bundles(tmp_path)
    for folder in tmp_path.iterdir():
        doc = pymupdf.open()
        for _ in range(30 if "h1" in folder.name else 2):
            doc.new_page()
        doc.save(folder / "document.pdf")
    chosen = select_sources(tmp_path, train_sources=4, max_pages=40)
    templates = {json.loads((f / "metadata.json").read_text("utf-8"))["template_id"] for f in chosen}
    assert "A/homeowners/h1" not in templates                # 3 x 30 pages: over the limit
    assert "A/homeowners/h2" in templates                    # the line's other family stands in
    with pytest.raises(SmokeError, match="of at most 5 pages.*raise --max-pages"):
        select_sources(tmp_path, max_pages=5)


def test_the_smoke_run_needs_its_batch_named_and_a_served_mineru():
    from orchestration.smoke_run import SmokeError, assert_served_ocr, parse_args

    with pytest.raises(SystemExit):
        parse_args(["--tenant", "smoke9"])                   # the old default batch was other data
    assert parse_args(["--batch", "c1"])[0].max_pages == 40
    with pytest.raises(SmokeError, match="MINERU_URL is not set"):
        assert_served_ocr(["select", "import", "ocr"], {})
    assert_served_ocr(["select", "import", "ocr"], {"MINERU_URL": "https://mineru.example.test"})
    assert_served_ocr(["check", "finetune"], {})             # no OCR step: nothing to read


def test_the_smoke_subset_is_linked_not_moved(tmp_path):
    from orchestration.smoke_run import select_sources, stage_subset

    _bundles(tmp_path / "batch")
    chosen = select_sources(tmp_path / "batch")
    assert stage_subset(chosen, tmp_path / "subset") == len(chosen)
    assert all((tmp_path / "subset" / f.name / "document.pdf").is_file() for f in chosen)
    assert all((f / "document.pdf").is_file() for f in chosen)


def test_each_smoke_step_runs_in_its_own_environment_under_the_smoke_tenant(tmp_path, monkeypatch):
    from orchestration.smoke_run import OCR_PYTHON, commands

    # No served MinerU named (the pod's .env names one, which the OCR step would read through instead).
    monkeypatch.delenv("MINERU_URL", raising=False)

    cmds = commands(batch_dir=tmp_path, subset_dir=tmp_path / "s", tenant="smoke", version="v0",
                    check_out=tmp_path / "c")
    assert cmds["ocr"][0] == str(OCR_PYTHON)
    assert all(c[c.index("--tenant") + 1] == "smoke" for c in cmds.values())
    finetune = cmds["finetune"]
    assert finetune[finetune.index("--version") + 1] == "v0"
    assert "--out-version" not in finetune and "--scope" not in finetune
    assert "freeze-eval-set" not in " ".join(sum(cmds.values(), []))


def test_an_empty_workspace_setting_means_the_default(monkeypatch):
    """.env carries `FIDEON_WORKSPACE=` (empty): the OCR interpreter must still be
    /workspace/venv-ocr/bin/python, not a path relative to wherever the run started."""
    import importlib

    import orchestration.preflight as preflight
    import orchestration.smoke_run as smoke

    monkeypatch.setenv("FIDEON_WORKSPACE", "")
    try:
        assert str(importlib.reload(smoke).OCR_PYTHON).replace("\\", "/") == "/workspace/venv-ocr/bin/python"
        assert str(importlib.reload(preflight).WORKSPACE).replace("\\", "/") == "/workspace"
    finally:
        monkeypatch.delenv("FIDEON_WORKSPACE")
        importlib.reload(smoke)
        importlib.reload(preflight)



def test_the_smoke_preflight_skips_the_corpus_build_only_when_finetune_builds_it():
    from pathlib import Path

    from orchestration.smoke_run import commands

    tmp = Path("/tmp")
    chained = commands(batch_dir=tmp, subset_dir=tmp, tenant="smoke", version="v0", check_out=tmp)
    assert "--skip-corpus" in chained["preflight"]
    alone = commands(batch_dir=tmp, subset_dir=tmp, tenant="smoke", version="v0", check_out=tmp,
                     steps=["preflight"])
    assert "--skip-corpus" not in alone["preflight"]


def test_the_check_after_ocr_reports_rows_read_from_an_application_on_a_scan_and_still_passes_it(tmp_path):
    client = BlobClient(backend=InMemoryBackend(), container="main", raw_container="raw")
    label = {"forms_and_endorsements": [{"form_number": env("CG 00 01 form", page=2)}],
             "policy": {"policy_number": env("POL-12345")}}
    client.write_json(paths.golden_label("policy", "policy_0001"), label)
    client.write_json(paths.label_metadata("policy", "policy_0001"), {"lob": "gl"})
    client.write_json(paths.ocr_meta("policy", "policy_0001"), {"page_count": 2})
    client.write_text(paths.processed_page("policy", "policy_0001", 1, "md"), "POL-12345")
    client.write_text(paths.processed_page("policy", "policy_0001", 2, "md"), "# APPLICANT INFORMATION\nCG 00 01 form")

    report = run_check(client, "policy")
    assert report.documents_with_application_pages == 1
    assert [row["source_id"] for row in report.application_rows] == ["policy_0001"]
    assert "(page 2)" in report.application_rows[0]["problem"]

    written = write_report(report, tmp_path)
    assert written["application_rows"] == report.application_rows and written["failing_documents"] == []
    assert "Application pages: 1 document(s)" in (tmp_path / "report.md").read_text(encoding="utf-8")
