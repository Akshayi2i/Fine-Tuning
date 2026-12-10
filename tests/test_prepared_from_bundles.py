"""Bundles joined with the OCR delivered with the data, and the importer's check-only mode (cycle 3 preparation).

The OCR comes with the data from cycle 3: a folder per PDF with ``IMG/page_001.png`` and ``MD/page_001.md``.
``prepare_bundles`` writes the corrected gold and metadata; ``import_prepared`` reads ``page_N.png``,
``page_N.md``, ``golden.json`` and ``metadata.json`` in one folder. A page image paired with another page's text
teaches the model to read one page while looking at another, so a bundle whose pages do not count alike is
left out, never joined.
"""

from __future__ import annotations

import json

from data_pipeline.ingestion.import_prepared import ImportError_, check_batch
from scripts.prepared_from_bundles import join, source_name
from tests.test_import_prepared import GOLDEN, LINE, REVIEWED


def _bundle(root, name, metadata=None):
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "golden.json").write_text(json.dumps(GOLDEN), encoding="utf-8")
    (folder / "metadata.json").write_text(json.dumps(metadata or {"lob": [LINE], **REVIEWED}), encoding="utf-8")
    return folder


def _ocr(root, name, pages=2, texts=None):
    folder = root / "Commercial Lines" / "boppr" / "Some Carrier" / name
    (folder / "IMG").mkdir(parents=True)
    (folder / "MD").mkdir(parents=True)
    for page in range(1, pages + 1):
        (folder / "IMG" / f"page_{page:03d}.png").write_bytes(b"\x89PNG" + bytes([page]))
    for page in range(1, (pages if texts is None else texts) + 1):
        (folder / "MD" / f"page_{page:03d}.md").write_text(f"# page {page}", encoding="utf-8")
    return folder


def test_a_bundle_names_its_source_pdf():
    assert source_name("boppr__hybrid__nycm_insurance_boppr_dec") == "nycm_insurance_boppr_dec"
    assert source_name("gl__Hiscox__hiscox_cgl_dec__original") == "hiscox_cgl_dec"
    assert source_name("hiscox_cgl_dec_twin_003") == "hiscox_cgl_dec_twin_003"


def test_a_bundle_and_its_ocr_become_one_folder_the_importer_accepts(tmp_path):
    _bundle(tmp_path / "bundles", "boppr__hybrid__acme_dec")
    _ocr(tmp_path / "ocr", "acme_dec", pages=3)
    report = join(tmp_path / "bundles", tmp_path / "ocr", tmp_path / "import")

    assert report.written == ["boppr__hybrid__acme_dec"] and not report.left_out
    folder = tmp_path / "import" / "boppr__hybrid__acme_dec"
    assert sorted(p.name for p in folder.iterdir()) == [
        "golden.json", "metadata.json", "page_1.md", "page_1.png", "page_2.md", "page_2.png", "page_3.md",
        "page_3.png"]
    assert (folder / "page_2.png").read_bytes() == b"\x89PNG\x02"           # page 2's image, not another's
    checked = check_batch(tmp_path / "import", "policy")
    assert checked.imported == ["boppr__hybrid__acme_dec"] and not checked.skipped


def test_a_name_the_bundle_wrote_shorter_still_finds_its_ocr(tmp_path):
    """prepare_bundles writes "company_of__flood_doc_1" as "company_of_flood_doc_1" in a bundle's name."""
    _bundle(tmp_path / "bundles", "flood__scanned__occidental_company_of_flood_doc_1")
    _ocr(tmp_path / "ocr", "occidental_company_of__flood_doc_1")
    report = join(tmp_path / "bundles", tmp_path / "ocr", tmp_path / "import", dry_run=True)
    assert report.written == ["flood__scanned__occidental_company_of_flood_doc_1"] and not report.left_out


def test_pages_that_do_not_count_alike_are_left_out(tmp_path):
    _bundle(tmp_path / "bundles", "cpkge__hybrid__usli_endo")
    _ocr(tmp_path / "ocr", "usli_endo", pages=145, texts=2)                 # the USLI delivery: 2 texts of 145
    report = join(tmp_path / "bundles", tmp_path / "ocr", tmp_path / "import")
    assert report.left_out == [("cpkge__hybrid__usli_endo", "145 page images and 2 page texts")]
    assert not (tmp_path / "import").exists()


def test_a_missing_or_doubled_ocr_folder_is_left_out(tmp_path):
    _bundle(tmp_path / "bundles", "gl__hybrid__none_here")
    _bundle(tmp_path / "bundles", "gl__hybrid__twice")
    _ocr(tmp_path / "ocr", "twice")
    _ocr(tmp_path / "ocr" / "other", "twice")
    report = join(tmp_path / "bundles", tmp_path / "ocr", tmp_path / "import", dry_run=True)
    assert [name for name, _ in report.left_out] == ["gl__hybrid__none_here", "gl__hybrid__twice"]


def test_the_check_only_mode_refuses_what_the_import_refuses_and_writes_nothing(tmp_path):
    _bundle(tmp_path / "bundles", "gl__hybrid__unsigned", metadata={"lob": [LINE], "reviewer_id": "pending",
                                                                    "review_date": "2026-12-01"})
    _ocr(tmp_path / "ocr", "unsigned")
    join(tmp_path / "bundles", tmp_path / "ocr", tmp_path / "import")
    report = check_batch(tmp_path / "import", "policy")
    assert report.imported == []
    assert report.skipped[0][0] == "gl__hybrid__unsigned" and "no review record" in report.skipped[0][1]


def test_the_check_only_mode_names_an_unknown_document_type(tmp_path):
    try:
        check_batch(tmp_path, "invoice")
    except ImportError_ as exc:
        assert "unknown doc_type" in str(exc)
    else:
        raise AssertionError("an unknown document type was checked")
