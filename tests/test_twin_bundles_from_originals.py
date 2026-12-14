import csv
import hashlib
import json

import pytest

from scripts import twin_bundles


def _original(bundles, name, pdf_bytes, **meta):
    folder = bundles / name
    folder.mkdir(parents=True)
    (folder / "document.pdf").write_bytes(pdf_bytes)
    (folder / "golden.json").write_text("{}", encoding="utf-8")
    metadata = {"lob": "personal_auto", "synthetic": False, "template_id": "personal_auto/abc", "split": "test",
                "held_out_carrier": True, "reviewer_id": "Akshay", "review_date": "2026-12-10",
                "draft_backend": None, **meta}
    (folder / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")


def _twin(twins, line, carrier, stem, pdf_bytes=b"%PDF twin", seed_sha=None, gold=None):
    pdf_dir, gold_dir = twins / "PDF" / line / carrier, twins / "GOLD_JSON" / line / carrier
    pdf_dir.mkdir(parents=True, exist_ok=True)
    gold_dir.mkdir(parents=True, exist_ok=True)
    (pdf_dir / f"{stem}.pdf").write_bytes(pdf_bytes)
    (gold_dir / f"{stem}.json").write_text(json.dumps(gold or {"document": {}}), encoding="utf-8")
    if seed_sha:
        (gold_dir / f"{stem}.provenance.json").write_text(json.dumps({"seed_pdf_sha256": seed_sha}),
                                                         encoding="utf-8")


@pytest.fixture
def no_corrections(monkeypatch):
    monkeypatch.setattr(twin_bundles, "own_line_gold", lambda gold, lob: (gold, []))
    monkeypatch.setattr(twin_bundles, "corrected_gold", lambda gold, lob, **_: (gold, [], None))
    monkeypatch.setattr(twin_bundles, "read_recodes", lambda: {})


def _meta(out, name):
    return json.loads((out / name / "metadata.json").read_text(encoding="utf-8"))


def test_twin_takes_its_originals_family_split_and_review(tmp_path, no_corrections):
    bundles, twins, out = tmp_path / "bundles", tmp_path / "twins", tmp_path / "out"
    seed_pdf = b"%PDF seed"
    _original(bundles, "personal_auto__hybrid__progressive_autop_renewal_1", seed_pdf)
    _twin(twins, "AUTOP", "progressive", "personal_auto__progressive_autop_renewal_1__twin_003",
          seed_sha=hashlib.sha256(seed_pdf).hexdigest())

    result = twin_bundles.bundle_twins(twins, bundles, out)

    name = "personal_auto__twin__personal_auto_progressive_autop_renewal_1_twin_003"
    meta = _meta(out, name)
    assert meta["synthetic"] is True
    assert (meta["lob"], meta["template_id"], meta["split"], meta["sample"]) == (
        "personal_auto", "personal_auto/abc", "test", 3)
    assert meta["held_out_carrier"] is True
    assert (meta["reviewer_id"], meta["review_inherited_from"]) == ("Akshay", "personal_auto/abc")
    assert result.matched_by == {"fingerprint": 1}
    assert (out / name / "document.pdf").read_bytes() == b"%PDF twin"


def test_twin_without_provenance_is_matched_by_its_originals_name(tmp_path, no_corrections):
    bundles, twins, out = tmp_path / "bundles", tmp_path / "twins", tmp_path / "out"
    _original(bundles, "gl__scanned__arch_insurance_company_gl_policy_1", b"%PDF seed", lob="gl", split="val")
    _twin(twins, "GL", "arch", "gl__arch_insurance_company_gl_policy_1__twin_001")

    result = twin_bundles.bundle_twins(twins, bundles, out)

    assert result.matched_by == {"name": 1}
    assert _meta(out, "gl__twin__gl_arch_insurance_company_gl_policy_1_twin_001")["split"] == "val"


def test_fingerprint_and_name_naming_two_originals_leaves_the_twin_out(tmp_path, no_corrections):
    bundles, twins, out = tmp_path / "bundles", tmp_path / "twins", tmp_path / "out"
    _original(bundles, "gl__hybrid__policy_a", b"%PDF a", lob="gl")
    _original(bundles, "gl__hybrid__policy_b", b"%PDF b", lob="gl")
    _twin(twins, "GL", "x", "gl__policy_a__twin_001", seed_sha=hashlib.sha256(b"%PDF b").hexdigest())

    result = twin_bundles.bundle_twins(twins, bundles, out)

    assert result.report.documents == 0
    assert result.left_out[0][1].startswith("original disagrees")


def test_unmatched_twin_and_missing_gold_are_left_out_with_reasons(tmp_path, no_corrections):
    bundles, twins, out = tmp_path / "bundles", tmp_path / "twins", tmp_path / "out"
    _original(bundles, "gl__hybrid__policy_a", b"%PDF a", lob="gl")
    _twin(twins, "GL", "x", "gl__policy_unknown__twin_001")
    (twins / "PDF" / "GL" / "x" / "gl__policy_a__twin_002.pdf").write_bytes(b"%PDF")

    result = twin_bundles.bundle_twins(twins, bundles, out)

    reasons = dict(result.left_out)
    assert reasons["gl__policy_unknown__twin_001"].startswith("original not found")
    assert reasons["gl__policy_a__twin_002"] == "a PDF without its gold"
    with (out / "left_out.csv").open(encoding="utf-8") as fh:
        assert len(list(csv.DictReader(fh))) == 2


def test_twin_filed_under_two_line_folders_is_bundled_once_when_identical(tmp_path, no_corrections):
    bundles, twins, out = tmp_path / "bundles", tmp_path / "twins", tmp_path / "out"
    _original(bundles, "bopgl__hybrid__policy_a", b"%PDF a", lob="bopgl")
    _twin(twins, "BOPGL", "x", "bopgl__policy_a__twin_001")
    (twins / "PDF" / "BOP Liability" / "x").mkdir(parents=True)
    (twins / "PDF" / "BOP Liability" / "x" / "bopgl__policy_a__twin_001.pdf").write_bytes(b"%PDF twin")
    _twin(twins, "GL", "y", "bopgl__policy_a__twin_002")
    (twins / "PDF" / "BOP Liability" / "x" / "bopgl__policy_a__twin_002.pdf").write_bytes(b"%PDF other")

    result = twin_bundles.bundle_twins(twins, bundles, out)

    assert result.report.documents == 1
    assert dict(result.left_out)["bopgl__policy_a__twin_002"] == "filed twice with different contents"


def test_dry_run_writes_nothing_and_a_rerun_removes_twins_no_longer_bundled(tmp_path, no_corrections):
    bundles, twins, out = tmp_path / "bundles", tmp_path / "twins", tmp_path / "out"
    _original(bundles, "gl__hybrid__policy_a", b"%PDF a", lob="gl")
    _twin(twins, "GL", "x", "gl__policy_a__twin_001")

    twin_bundles.bundle_twins(twins, bundles, out, dry_run=True)
    assert not out.exists()

    twin_bundles.bundle_twins(twins, bundles, out)
    (twins / "GOLD_JSON" / "GL" / "x" / "gl__policy_a__twin_001.json").unlink()
    result = twin_bundles.bundle_twins(twins, bundles, out)

    assert result.report.removed == 1
    assert not any(p.is_dir() for p in out.iterdir())


def test_bundle_name_gives_back_the_twins_ocr_folder_name():
    from scripts.prepared_from_bundles import source_name

    stem = "cpkge__arch_insurance_company_cpkge_gold_cgl_prop_dec_01__twin_001"
    name = f"commercial_package{twin_bundles.MARK}{twin_bundles._slug(stem)}"
    assert source_name(name) == twin_bundles._slug(stem)


def test_a_year_written_as_digits_in_text_becomes_a_number():
    gold = {"vehicles": [{"year": {"raw": "2017", "parsed": "2017"}},
                         {"year": {"raw": "17", "parsed": "seventeen"}},
                         {"year": {"raw": "1850", "parsed": "1850"}},
                         {"year": {"raw": "2019", "parsed": 2019}}]}

    notes = twin_bundles.numeric_years(gold)

    assert [v["year"]["parsed"] for v in gold["vehicles"]] == [2017, "seventeen", "1850", 2019]
    assert notes == [("year as number", "vehicles[0].year.parsed '2017' -> 2017")]


def test_a_gold_named_dot_gold_json_is_paired_with_its_pdf(tmp_path, no_corrections):
    bundles, twins, out = tmp_path / "bundles", tmp_path / "twins", tmp_path / "out"
    _original(bundles, "umbrella__hybrid__ohio_security_cumbr_dec_2", b"%PDF seed", lob="umbrella")
    stem = "umbrella__ohio_security_cumbr_dec_2__twin_001"
    _twin(twins, "CUMBR", "ohio_security", stem)
    gold_dir = twins / "GOLD_JSON" / "CUMBR" / "ohio_security"
    (gold_dir / f"{stem}.json").rename(gold_dir / f"{stem}.gold.json")

    result = twin_bundles.bundle_twins(twins, bundles, out)

    assert result.left_out == []
    assert (out / "umbrella__twin__umbrella_ohio_security_cumbr_dec_2_twin_001" / "golden.json").is_file()


def test_a_missing_carrier_takes_the_originals_only_where_the_twin_prints_it():
    original = {"carrier": {"group_name": {"raw": "MERCHANTS INSURANCE GROUP", "parsed": "MERCHANTS INSURANCE GROUP",
                                           "page_ref": [1, 3, 4]},
                            "name": {"raw": "Merchants Mutual", "parsed": "Merchants Mutual", "page_ref": [1]}}}
    gold = {"document": {}}

    notes = twin_bundles.carrier_from_original(
        gold, original, {1: "Policy\nMERCHANTS  INSURANCE\nGROUP", 2: "nothing", 4: "merchants insurance group"})

    assert gold["carrier"] == {"group_name": {"raw": "MERCHANTS INSURANCE GROUP",
                                              "parsed": "MERCHANTS INSURANCE GROUP", "page_ref": [1, 4]}}
    assert notes and notes[0][0] == "carrier from original"
    unprinted = {"document": {}}
    assert twin_bundles.carrier_from_original(unprinted, original, {1: "another insurer"}) == []
    assert "carrier" not in unprinted


def test_a_twins_page_texts_fall_back_to_its_delivered_ocr_in_either_layout(tmp_path):
    twins = tmp_path / "twins"
    flat = twins / "OCR" / "AUTO" / "merchants" / "auto__a__twin_001" / "MD"
    nested = twins / "OCR" / "CPKGE" / "usli" / "MD" / "cpkge__b__twin_002"
    for folder in (flat, nested):
        folder.mkdir(parents=True)
        (folder / "page_001.md").write_text(f"text of {folder.parent.name if folder is flat else folder.name}",
                                            encoding="utf-8")

    missing_pdf = tmp_path / "none.pdf"
    assert twin_bundles._twin_page_texts(twins, "auto__a__twin_001", missing_pdf) == {1: "text of auto__a__twin_001"}
    assert twin_bundles._twin_page_texts(twins, "cpkge__b__twin_002", missing_pdf) == {1: "text of cpkge__b__twin_002"}


def test_only_bundles_the_named_twins_and_removes_no_other_folder(tmp_path, no_corrections):
    bundles, twins, out = tmp_path / "bundles", tmp_path / "twins", tmp_path / "out"
    _original(bundles, "gl__hybrid__policy_a", b"%PDF a", lob="gl")
    _twin(twins, "GL", "x", "gl__policy_a__twin_001")
    _twin(twins, "GL", "x", "gl__policy_a__twin_002")
    (out / "gl__twin__earlier").mkdir(parents=True)

    result = twin_bundles.bundle_twins(twins, bundles, out, only={"gl__policy_a__twin_002"})

    assert [row[1] for row in result.rows] == ["gl__policy_a__twin_002"]
    assert (out / "gl__twin__earlier").is_dir()
    assert not (out / "gl__twin__gl_policy_a_twin_001").exists()


def test_a_carrier_shown_only_as_a_logo_is_kept_where_the_twin_has_the_same_picture_on_every_cited_page():
    original = {"carrier": {"group_name": {"raw": "MERCHANTS INSURANCE GROUP", "page_ref": [1, 3]}}}
    gold = {"document": {}}

    notes = twin_bundles.carrier_from_original(gold, original, {1: "no name in text"}, same_pictures={1, 3, 4})

    assert gold["carrier"]["group_name"]["page_ref"] == [1, 3]
    assert notes[0][0] == "carrier from original"
    one_page_missing = {"document": {}}
    assert twin_bundles.carrier_from_original(one_page_missing, original, {}, same_pictures={1}) == []
    assert "carrier" not in one_page_missing


def _pdf_with_pictures(path, pictures):
    import pymupdf

    doc = pymupdf.open()
    for colour in pictures:
        page = doc.new_page()
        if colour is not None:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 4, 4), False)
            pix.set_rect(pix.irect, colour)
            page.insert_image(pymupdf.Rect(10, 10, 50, 50), stream=pix.tobytes("png"))
    doc.save(path)


def test_same_picture_pages_are_the_pages_whose_pictures_match_byte_for_byte(tmp_path):
    original, twin = tmp_path / "original.pdf", tmp_path / "twin.pdf"
    _pdf_with_pictures(original, [(200, 0, 0), None, (200, 0, 0)])
    _pdf_with_pictures(twin, [(200, 0, 0), None, (0, 0, 200)])

    assert twin_bundles.same_picture_pages(original, twin) == {1}


def test_provenance_keys_the_schema_does_not_allow_are_dropped():
    gold = {"fideon:provenance": {"generator": "scan_twin", "twin_index": 1, "created": "2026-12-09", "varied": []}}

    notes = twin_bundles.provenance_keys(gold, "umbrella")

    assert gold["fideon:provenance"] == {"generator": "scan_twin", "twin_index": 1}
    assert notes == [("provenance key dropped", "fideon:provenance.created"),
                     ("provenance key dropped", "fideon:provenance.varied")]


def test_an_empty_block_is_removed():
    gold = {"countersignature": {}, "policy": {"x": 1}, "fideon:provenance": {}}

    assert twin_bundles.empty_blocks(gold) == [("empty block removed", "countersignature")]
    assert gold == {"policy": {"x": 1}, "fideon:provenance": {}}


def test_a_twin_filed_twice_takes_the_copy_in_the_preferred_folder(tmp_path, no_corrections):
    bundles, twins, out = tmp_path / "bundles", tmp_path / "twins", tmp_path / "out"
    _original(bundles, "bopgl__hybrid__usli_bop_quote", b"%PDF seed", lob="bopgl")
    stem = "bopgl__usli_bop_quote__twin_001"
    _twin(twins, "BOP Liability", "usli", stem, pdf_bytes=b"%PDF right")
    _twin(twins, "BOPGL", "usli", stem, pdf_bytes=b"%PDF old")
    (twins / "GOLD_JSON" / "BOP Liability" / "usli" / f"{stem}.json").unlink()

    left = twin_bundles.bundle_twins(twins, bundles, tmp_path / "out_plain")
    assert left.left_out == [(stem, "filed twice with different contents")]

    result = twin_bundles.bundle_twins(twins, bundles, out, prefer_folder="BOP Liability")
    assert result.left_out == []
    assert (out / "bopgl__twin__bopgl_usli_bop_quote_twin_001" / "document.pdf").read_bytes() == b"%PDF right"
