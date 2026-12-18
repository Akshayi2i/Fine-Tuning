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


def test_a_copy_read_again_is_found_by_its_whole_bundle_name(tmp_path):
    """The December 2026 re-read names each practice copy's folder after its whole bundle name
    (``<line>__twin__<name>``), not after the copy's own name: it is found, and its pages land in order."""
    name = "auto__twin__auto_guard_autob_policy_twin_001"
    _bundle(tmp_path / "bundles", name)
    _ocr(tmp_path / "ocr", name, pages=3)

    report = join(tmp_path / "bundles", tmp_path / "ocr", tmp_path / "import")

    assert report.written == [name] and not report.left_out
    assert (tmp_path / "import" / name / "page_2.png").read_bytes() == b"\x89PNG\x02"
    assert (tmp_path / "import" / name / "page_3.md").read_text(encoding="utf-8") == "# page 3"


def test_a_copy_found_under_both_its_names_in_two_folders_is_left_out(tmp_path):
    """Two readings of one copy: which is its own is not known, so it is left out, never guessed."""
    name = "auto__twin__auto_guard_autob_policy_twin_001"
    _bundle(tmp_path / "bundles", name)
    _ocr(tmp_path / "ocr", name)
    _ocr(tmp_path / "ocr", "auto_guard_autob_policy_twin_001")

    report = join(tmp_path / "bundles", tmp_path / "ocr", tmp_path / "import")

    assert report.written == [] and [n for n, _ in report.left_out] == [name]
    assert report.left_out[0][1].startswith("2 OCR folders named 'auto_guard_autob_policy_twin_001' or ")
    assert not (tmp_path / "import").exists()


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


def test_a_stopped_join_resumes_keeping_placed_pages_and_dropping_leftovers(tmp_path):
    """A run stopped part way (a USB read error) is run again: pages already placed at their size are kept, a page
    cut short is placed again, a file no page names is removed, and the bundle's own files are placed afresh."""
    _bundle(tmp_path / "bundles", "boppr__hybrid__acme_dec")
    _ocr(tmp_path / "ocr", "acme_dec", pages=2)
    join(tmp_path / "bundles", tmp_path / "ocr", tmp_path / "import")
    folder = tmp_path / "import" / "boppr__hybrid__acme_dec"
    (folder / "page_2.png").unlink()
    (folder / "page_2.png").write_bytes(b"\x89")                       # cut short
    (folder / "page_9.png").write_bytes(b"leftover")
    kept = (folder / "page_1.png").stat().st_mtime_ns
    (tmp_path / "bundles" / "boppr__hybrid__acme_dec" / "metadata.json").write_text(
        json.dumps({"lob": [LINE], **REVIEWED, "split": "val"}), encoding="utf-8")

    join(tmp_path / "bundles", tmp_path / "ocr", tmp_path / "import")

    assert (folder / "page_1.png").stat().st_mtime_ns == kept
    assert (folder / "page_2.png").read_bytes() == b"\x89PNG\x02"
    assert not (folder / "page_9.png").exists()
    assert json.loads((folder / "metadata.json").read_text(encoding="utf-8"))["split"] == "val"


def test_a_failed_read_is_tried_again(tmp_path, monkeypatch):
    import shutil as real_shutil

    from scripts import prepared_from_bundles as pfb

    _bundle(tmp_path / "bundles", "boppr__hybrid__acme_dec")
    _ocr(tmp_path / "ocr", "acme_dec", pages=1)
    failures = {"left": 1}
    real_copy = real_shutil.copy2

    def flaky_copy(source, target):
        if str(source).endswith(".png") and failures["left"]:
            failures["left"] -= 1
            raise OSError(22, "Invalid argument")
        return real_copy(source, target)

    monkeypatch.setattr(pfb.os, "link", lambda *_: (_ for _ in ()).throw(OSError("another drive")))
    monkeypatch.setattr(pfb.shutil, "copy2", flaky_copy)
    monkeypatch.setattr(pfb.time, "sleep", lambda _: None)

    report = join(tmp_path / "bundles", tmp_path / "ocr", tmp_path / "import")

    assert report.written == ["boppr__hybrid__acme_dec"]
    assert (tmp_path / "import" / "boppr__hybrid__acme_dec" / "page_1.png").read_bytes() == b"\x89PNG\x01"


def test_a_carriers_shared_ocr_folders_are_found_by_the_documents_name(tmp_path):
    """The cycle 3 twins of package and RV policies: <carrier>/IMG/<name>/ and <carrier>/MD/<name>/."""
    carrier = tmp_path / "ocr" / "CGL_PROP" / "arch"
    for name, pages in (("cpkge__arch_dec_01__twin_001", 2), ("cpkge__arch_dec_01__twin_002", 3)):
        (carrier / "IMG" / name).mkdir(parents=True)
        (carrier / "MD" / name).mkdir(parents=True)
        for page in range(1, pages + 1):
            (carrier / "IMG" / name / f"page_{page:03d}.png").write_bytes(b"\x89PNG" + bytes([page]))
            (carrier / "MD" / name / f"page_{page:03d}.md").write_text(f"# {name} page {page}", encoding="utf-8")
    _bundle(tmp_path / "bundles", "commercial_package__twin__cpkge_arch_dec_01_twin_002")

    report = join(tmp_path / "bundles", tmp_path / "ocr", tmp_path / "import")

    assert report.written == ["commercial_package__twin__cpkge_arch_dec_01_twin_002"] and not report.left_out
    folder = tmp_path / "import" / "commercial_package__twin__cpkge_arch_dec_01_twin_002"
    assert (folder / "page_3.md").read_text(encoding="utf-8") == "# cpkge__arch_dec_01__twin_002 page 3"
    assert not (folder / "page_4.png").exists()
