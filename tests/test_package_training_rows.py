"""Training parity for the package read and the no-schema lines (workstream A6;
Documentation/LOB_DETECTION_AND_PACKAGE_READ.md sections 2, 4/A6 and 5).

A package policy is imported with its gold per part, and trained as serving reads
it: one common read over the common pages (``_fallback.json``, hint
``package_common``) and one read per line part over its pages and the
declarations page (the line's schema, hint ``package_part``). A policy of one
line with no schema is told its line (hint ``line_named``). The rows' prompts are
checked byte for byte against the requests ``serving.pipeline.extract`` sends.
"""

from __future__ import annotations

import copy
import json
import re
from collections import Counter

import pytest

from artifact_registry import paths
from artifact_registry.blob_client import BlobClient, InMemoryBackend
from common.prompts import render_hint
from common.schemas import load_schema
from data_pipeline.dataset_builder import package_rows as R
from data_pipeline.dataset_builder.build_jsonl import (
    SourceDocument,
    build_corpus,
    expand_document,
    train_rows_by_epoch,
    write_jsonl,
)
from data_pipeline.dataset_builder.split_groups import GroupSplitAssignment
from data_pipeline.ingestion.import_prepared import ImportError_, import_document, read_prepared

REVIEWED = {"reviewer_id": "a.reviewer", "review_date": "2026-10-20"}
PAGES = 6
MAP = {"declarations_page": 1, "common_pages": [1, 2],
       "parts": [{"line": "gl", "pages": [3, 4]}, {"line": "property", "pages": [5, 6]}]}
TEXTS = [
    "COMMON POLICY DECLARATIONS Granite Mutual Insurance Company Named Insured ACME HOLDINGS LLC "
    "Policy Number CPP-0042",
    "Forms applicable to all coverage parts",
    "COMMERCIAL GENERAL LIABILITY COVERAGE PART gl coverage $1,000,000",
    "gl schedule continued",
    "COMMERCIAL PROPERTY COVERAGE PART property coverage $1,000,000",
    "property schedule continued",
]


def _v(raw, pages, parsed=None):
    return {"raw": raw, "parsed": raw if parsed is None else parsed, "page_ref": pages,
            "confidence": {"score": 1.0, "source": "deterministic"}, "flagged": False}


def _blocks():
    return {"carrier": {"name": _v("Granite Mutual Insurance Company", [1])},
            "named_insured": {"primary_name": _v("ACME HOLDINGS LLC", [1])},
            "policy": {"policy_number": _v("CPP-0042", [1])}}


def common_gold():
    return {**_blocks(), "lob_parts": [{"part_id": "part_1", "lob": "gl"}, {"part_id": "part_2", "lob": "property"}]}


def part_gold(line, page):
    code = load_schema("policy", None, line)["fideon:coverage_codes"][0]
    return {"document": {"doc_type": "policy_check"}, **_blocks(),
            "lob_parts": [{"part_id": "part_1", "lob": line}],
            "coverages": [{"coverage_id": "cov_1", "coverage_code": code,
                           "coverage_name": _v(f"{line} coverage", [page]),
                           "limits": [{"limit_type": "per_occurrence", "amount": _v("$1,000,000", [page], 1000000)}]}]}


PART_GOLDS = {"gl": part_gold("gl", 3), "property": part_gold("property", 5)}


@pytest.fixture
def client() -> BlobClient:
    return BlobClient(backend=InMemoryBackend(), container="main", raw_container="raw")


def prepared(tmp_path, *, parts_map=MAP, part_golds=PART_GOLDS, lob="commercial_package", pages=PAGES):
    directory = tmp_path / "cp_bundle"
    directory.mkdir(parents=True)
    for page in range(1, pages + 1):
        (directory / f"page_{page}.png").write_bytes(b"\x89PNG" + str(page).encode())
        (directory / f"page_{page}.md").write_text(TEXTS[(page - 1) % len(TEXTS)], encoding="utf-8")
    (directory / "golden.json").write_text(json.dumps(common_gold()), encoding="utf-8")
    for line, gold in part_golds.items():
        (directory / f"golden.part.{line}.json").write_text(json.dumps(gold), encoding="utf-8")
    if parts_map is not None:
        (directory / "parts.json").write_text(json.dumps(parts_map), encoding="utf-8")
    (directory / "metadata.json").write_text(json.dumps({"lob": lob, **REVIEWED}), encoding="utf-8")
    return directory


def package_document(source_id="cp_1", lob="commercial_package"):
    package = R.with_golds(R.parse_package_map(MAP, PAGES), copy.deepcopy(PART_GOLDS))
    return SourceDocument(source_id=source_id, doc_type="policy", golden_label=common_gold(), ocr_pages=list(TEXTS),
                          image_paths=[f"processed/default/policy/{source_id}/page_{p}.png" for p in range(1, 7)],
                          lob=lob, tenant_id="default", package=package)


# --------------------------------------------------------------------------
# Import
# --------------------------------------------------------------------------


def test_a_package_is_imported_validated_and_stored_per_part(tmp_path, client):
    source_id = import_document(read_prepared(prepared(tmp_path)), "policy", client, mineru_version="4.0.12")

    assert client.read_json(paths.golden_label("policy", source_id)) == common_gold()
    for line, gold in PART_GOLDS.items():
        assert client.read_json(R.part_gold_key("policy", source_id, line)) == gold
    metadata = client.read_json(paths.label_metadata("policy", source_id))
    assert metadata["lob"] == "commercial_package"
    assert metadata["package_lines"] == ["gl", "property"]
    assert metadata["package"] == MAP
    # The corpus loader reads it back whole.
    loaded = R.load_package(client, "policy", source_id, None, metadata, PAGES)
    assert loaded.lines == ("gl", "property") and loaded.part_golds == PART_GOLDS
    assert loaded.package_map().part_pages("gl") == (1, 3, 4)
    # A part gold is not a labelled document of its own.
    from data_pipeline.labeling.export_golden_labels import list_labeled_source_ids

    assert list_labeled_source_ids(client, "policy") == [source_id]


def test_a_package_filed_under_its_parts_lines_is_stored_as_commercial_package(tmp_path, client):
    source_id = import_document(read_prepared(prepared(tmp_path, lob=["gl", "property"])), "policy", client,
                                mineru_version="4.0.12")
    assert client.read_json(paths.label_metadata("policy", source_id))["lob"] == "commercial_package"


@pytest.mark.parametrize("parts_map, words", [
    ({**MAP, "common_pages": [1, 2, 3]}, r"placed twice \[3\]"),
    ({**MAP, "common_pages": [1]}, r"placed nowhere \[2\]"),
    ({**MAP, "parts": [MAP["parts"][0], {"line": "property", "pages": [5, 6, 7]}]}, r"not a page of the document \[7\]"),
    ({**MAP, "declarations_page": 9}, "declarations_page 9"),
    ({**MAP, "common_pages": []}, "common_pages is empty"),
    ({**MAP, "parts": [MAP["parts"][0]]}, "at least two line parts"),
    ({**MAP, "parts": [MAP["parts"][0], {"line": "basket_weaving", "pages": [5, 6]}]}, "no line the adapter"),
])
def test_a_bad_page_map_is_refused(tmp_path, client, parts_map, words):
    with pytest.raises(ImportError_, match=words):
        import_document(read_prepared(prepared(tmp_path, parts_map=parts_map)), "policy", client,
                        mineru_version="4.0.12")
    assert not list(client.list("golden-labels/"))


def test_an_invalid_part_gold_is_refused(tmp_path, client):
    broken = copy.deepcopy(PART_GOLDS)
    del broken["gl"]["coverages"]
    with pytest.raises(ImportError_, match="golden.part.gl.json does not satisfy the gl schema"):
        import_document(read_prepared(prepared(tmp_path, part_golds=broken)), "policy", client,
                        mineru_version="4.0.12")
    assert not list(client.list("golden-labels/"))


def test_a_part_gold_missing_or_extra_and_part_golds_without_a_map_are_refused(tmp_path, client):
    with pytest.raises(ImportError_, match="one gold per part"):
        import_document(read_prepared(prepared(tmp_path, part_golds={"gl": PART_GOLDS["gl"]})), "policy", client,
                        mineru_version="4.0.12")
    with pytest.raises(ImportError_, match="no parts.json"):
        read_prepared(prepared(tmp_path / "b", parts_map=None))
    with pytest.raises(ImportError_, match="filed as commercial_package or as its parts"):
        import_document(read_prepared(prepared(tmp_path / "c", lob="wc")), "policy", client, mineru_version="4.0.12")


def test_a_delivered_no_schema_or_package_folder_reads_as_its_line():
    from data_pipeline.ingestion.prepare_bundles import delivery_line

    assert delivery_line("cpkge") == delivery_line("policy_pdfs_cpkge") == "commercial_package"
    assert delivery_line("mhome") == "mobile_homeowners"
    assert delivery_line("CPL") == "comprehensive_personal_liability"
    assert delivery_line("life") == "life" and delivery_line("other") == "other"
    assert delivery_line("cgl") == "gl" and delivery_line("motorcyle") == "motorcycle"
    assert delivery_line("D-FIRE") == delivery_line("dfire") == "dwelling_fire"   # the cycle-3 spec files


def test_bundling_finds_a_packages_part_golds_and_map(tmp_path):
    from data_pipeline.ingestion.prepare_bundles import BundleError, package_files

    gold = tmp_path / "pkg.gold.json"
    gold.write_text("{}", encoding="utf-8")
    assert package_files(gold) is None
    (tmp_path / "pkg.part.cgl.gold.json").write_text("{}", encoding="utf-8")
    with pytest.raises(BundleError, match="no pkg.parts.json"):
        package_files(gold)
    (tmp_path / "pkg.parts.json").write_text(json.dumps(MAP), encoding="utf-8")
    parts_path, part_paths = package_files(gold)
    assert parts_path.name == "pkg.parts.json" and list(part_paths) == ["cgl"]


# --------------------------------------------------------------------------
# Rows
# --------------------------------------------------------------------------


def _rows(document=None, modes=("ocr_plus_image",)):
    rows, _details = expand_document(document or package_document(), "train", modes=modes)
    return rows


def _hint_of(row):
    texts = [part.get("text", "") for part in row["messages"][1]["content"] if part.get("type") == "text"]
    found = [text for text in texts if text.startswith("\n\n# About this document\n")]
    return found[0].split("\n", 3)[3] if found else None


def test_a_package_is_trained_as_its_common_read_and_one_read_per_part():
    rows = _rows()
    by_read = Counter(row["read"] for row in rows)
    assert set(by_read) == {"package_common", "package_part:gl", "package_part:property"}
    for row in rows:
        if row["read"] == "package_common":
            assert row["line"] == "commercial_package" and row["lob"] == []          # _fallback.json
            assert set(row["window_pages"]) <= {1, 2}
            assert _hint_of(row) == render_hint("package_common", lines=["gl", "property"],
                                                pages_by_line={"gl": [3, 4], "property": [5, 6]})
        else:
            line = row["read"].split(":", 1)[1]
            assert row["line"] == line and row["lob"] == [line]
            assert set(row["window_pages"]) <= set(R.parse_package_map(MAP, PAGES).package_map().part_pages(line))
            assert _hint_of(row) == render_hint("package_part", line=line, declarations_page=1)
            assert row["declarations_page"] == 1
    # Every page of every read is read by some window of its group.
    for read, pages in (("package_common", {1, 2}), ("package_part:gl", {1, 3, 4}),
                        ("package_part:property", {1, 5, 6})):
        for group in {row["sections"] for row in rows if row["read"] == read}:
            seen = {p for row in rows if row["read"] == read and row["sections"] == group for p in row["window_pages"]}
            assert seen == pages, (read, group)


def test_each_part_read_is_taught_its_own_gold_and_the_common_read_the_common_gold():
    rows = _rows()

    def answers(read):
        return " ".join(row["messages"][-1]["content"] for row in rows if row["read"] == read)

    assert "gl coverage" in answers("package_part:gl") and "property coverage" not in answers("package_part:gl")
    assert "property coverage" in answers("package_part:property") and "gl coverage" not in answers("package_part:property")
    common = answers("package_common")
    assert "CPP-0042" in common and "coverage" not in common
    decl = next(row for row in rows if row["read"] == "package_part:gl" and row["sections"] == "decl")
    assert "Granite Mutual" in decl["messages"][-1]["content"]          # the declarations page, read with the part


def test_a_package_in_the_corpus_keeps_one_row_per_read_and_epoch_and_sorts_stably():
    document = package_document()
    result = build_corpus([document], GroupSplitAssignment(assignment={document.family: "train"}))
    rows = result.rows_by_split["train"]
    assert {row["read"] for row in rows} == {"package_common", "package_part:gl", "package_part:property"}
    assert result.target_counts["package.documents"] == 1
    by_epoch = train_rows_by_epoch(result)                # refuses a row twice in an epoch
    assert all(by_epoch.values())
    for epoch_rows in by_epoch.values():     # one order whatever the build's (an epoch file is one write)
        assert write_jsonl(epoch_rows) == write_jsonl(list(reversed(epoch_rows)))


def test_a_no_schema_line_is_told_its_line_and_a_line_with_a_schema_is_not():
    document = SourceDocument(source_id="cpl_1", doc_type="policy", golden_label=common_gold(),
                              ocr_pages=list(TEXTS[:2]),
                              image_paths=[f"processed/default/policy/cpl_1/page_{p}.png" for p in (1, 2)],
                              lob="cpl", tenant_id="default")
    rows = _rows(document)
    assert rows and all(row["read"] == "line_named" for row in rows)
    assert {_hint_of(row) for row in rows} == {render_hint("line_named", line="comprehensive_personal_liability")}
    assert R.line_named_hint("commercial_package") is None and R.line_named_hint("gl") is None
    assert R.line_named_hint("mobile_homeowners") is None     # the homeowners file, a line of its own (2026-12-10)
    assert R.line_named_hint(["life", "gl"]) is None and R.line_named_hint(None) is None
    for line in ("comprehensive_personal_liability", "life", "other"):
        assert R.line_named_hint(line) == render_hint("line_named", line=line)
    gl = SourceDocument(source_id="gl_1", doc_type="policy", golden_label=PART_GOLDS["gl"],
                        ocr_pages=list(TEXTS[2:4]),
                        image_paths=[f"processed/default/policy/gl_1/page_{p}.png" for p in (1, 2)],
                        lob="gl", tenant_id="default")
    assert all("read" not in row and _hint_of(row) is None for row in _rows(gl))


def test_the_line_named_rule_is_serving_s_where_serving_has_built_it():
    reads = pytest.importorskip("serving.package.package_reads")
    from common.lob import adapter_lines

    for line in sorted(adapter_lines()) + [None, ["gl", "property"]]:
        assert reads.line_named_hint(line) == R.line_named_hint(line), line


def test_a_hint_free_row_is_build_training_row_s_own():
    row = {"messages": [1]}
    assert R.with_hint(row, None, lob=None, page_numbers=[1], total_pages=1, image_paths=["p"], ocr_pages=None) is row


def test_an_empty_part_gold_is_refused_before_it_teaches_empty_sections():
    from common.canonical import CanonicalLabelError

    document = package_document()
    empty = copy.deepcopy(PART_GOLDS["gl"])
    empty["coverages"] = []
    for block in ("carrier", "named_insured", "policy"):
        empty[block] = {}
    document.package.part_golds["gl"] = empty
    with pytest.raises(CanonicalLabelError, match="the gl part's gold states no value"):
        _rows(document)


# --------------------------------------------------------------------------
# Byte-identical prompts: training rows against serving's requests
# --------------------------------------------------------------------------


class _Capture:
    """Answers each window serving sends with the target training built for the
    same window, and keeps every request's messages."""

    def __init__(self, answers):
        self.answers = answers
        self.sent: list[list[dict]] = []

    def supports_logprobs(self) -> bool:
        return True

    def generate(self, messages, config, adapter=None):
        from inference_core.model_runner import Generation

        self.sent.append(messages)
        text = self.answers.get(_key(messages), "{}")
        tokens = [text[i:i + 4] for i in range(0, len(text), 4)]
        return Generation(text=text, tokens=tokens, token_logprobs=[-0.01] * len(tokens))


def _key(messages):
    return json.dumps(messages[:2], sort_keys=True)


def _serve(rows, document, *, lob, hint, read_pages, allow_lob_fallback=False, mode="ocr_plus_image"):
    """Every request ``serving.pipeline.extract`` sends for one read of ``document``."""
    from unittest import mock

    import serving.printed_values as printed_values
    from inference_core.model_runner import ModelBackend, load_model
    from serving.doc_type_classifier import StaticClassifier
    from serving.pipeline import ExtractionRequest, extract
    from tests.test_serving_pipeline import CALIBRATION

    backend = type("CaptureBackend", (_Capture, ModelBackend), {})(
        {_key(row["messages"]): row["messages"][-1]["content"] for row in rows})
    client = BlobClient(backend=InMemoryBackend(), container="main", raw_container="raw")
    request = ExtractionRequest(
        source_id=document.source_id, image_paths=list(document.image_paths),
        page_texts={} if mode == "image_only" else dict(enumerate(document.ocr_pages, start=1)),
        modality_mode=mode, known_doc_type="policy", known_lob=lob,
        source_file_name="package.pdf", ocr_meta={"modality": "native_pdf"}, hint=hint, read_pages=read_pages,
        allow_lob_fallback=allow_lob_fallback,
    )
    with mock.patch.object(printed_values, "configured_mode", return_value=printed_values.FLAG):
        extract(request, load_model("base", client, backend_impl=backend), StaticClassifier("policy"), CALIBRATION,
                strict_schema=False)
    return backend.sent


def _assert_identical(sent, rows):
    trained = {_key(row["messages"]): row for row in rows}
    assert sent, "serving sent nothing"
    for messages in sent:
        pages = tuple(int(n) for n in re.findall(r"<page (\d+) of", json.dumps(messages[1]["content"])))
        assert _key(messages) in trained, f"serving sent a window no training row holds: pages {pages}"
    # Byte for byte, and every trained window was asked for.
    assert {_key(m) for m in sent} == set(trained)
    for messages in sent:
        assert json.dumps(messages, sort_keys=True) == json.dumps(trained[_key(messages)]["messages"][:-1],
                                                                  sort_keys=True)


def test_a_part_read_s_prompts_are_byte_identical_to_serving_s():
    document = package_document()
    rows = [row for row in _rows(document) if row["read"] == "package_part:gl"]
    package_map = document.package.package_map()
    sent = _serve(rows, document, lob="gl", hint=render_hint("package_part", line="gl", declarations_page=1),
                  read_pages=package_map.part_pages("gl"))
    _assert_identical(sent, rows)


def test_a_common_read_s_prompts_are_byte_identical_to_serving_s():
    document = package_document()
    rows = [row for row in _rows(document) if row["read"] == "package_common"]
    package_map = document.package.package_map()
    hint = render_hint("package_common", lines=package_map.lines, pages_by_line=package_map.pages_by_line)
    sent = _serve(rows, document, lob=None, hint=hint, read_pages=package_map.common_pages,
                  allow_lob_fallback=True)
    _assert_identical(sent, rows)


def test_a_line_named_read_s_prompts_are_byte_identical_to_serving_s():
    document = SourceDocument(source_id="cpl_1", doc_type="policy", golden_label=common_gold(),
                              ocr_pages=list(TEXTS[:2]),
                              image_paths=[f"processed/default/policy/cpl_1/page_{p}.png" for p in (1, 2)],
                              lob="comprehensive_personal_liability", tenant_id="default")
    rows = _rows(document)
    sent = _serve(rows, document, lob="comprehensive_personal_liability", hint=render_hint("line_named", line="comprehensive_personal_liability"),
                  read_pages=None)
    _assert_identical(sent, rows)


def test_image_only_part_rows_match_serving_too():
    document = package_document()
    rows = [row for row in _rows(document, modes=("image_only",)) if row["read"] == "package_part:property"]
    sent = _serve(rows, document, lob="property", hint=render_hint("package_part", line="property", declarations_page=1),
                  read_pages=document.package.package_map().part_pages("property"), mode="image_only")
    _assert_identical(sent, rows)


# --------------------------------------------------------------------------
# The adapter's view
# --------------------------------------------------------------------------


def test_the_adapter_view_trains_package_and_no_schema_rows_under_their_lines():
    from training.corpus_view import _filter_rows, _line_of, examples_by_line

    mobile = SourceDocument(source_id="cpl_1", doc_type="policy", golden_label=common_gold(), ocr_pages=list(TEXTS[:2]),
                            image_paths=[f"processed/default/policy/cpl_1/page_{p}.png" for p in (1, 2)],
                            lob="comprehensive_personal_liability", tenant_id="default")
    rows = _rows() + _rows(mobile)
    text = "\n".join(json.dumps(row) for row in rows)
    kept, dropped = _filter_rows(text)
    assert dropped == 0 and len(kept) == len(rows)
    lines = {row["read"]: _line_of(row) for _, row in kept}
    assert lines == {"package_common": "commercial_package", "package_part:gl": "gl",
                     "package_part:property": "property", "line_named": "comprehensive_personal_liability"}
    counts = examples_by_line([row for _, row in kept])
    assert set(counts) == {"commercial_package", "gl", "property", "comprehensive_personal_liability"}
    assert counts["gl"]["documents"] == counts["commercial_package"]["documents"] == 1
    # A package row that names no line of its own still drops, as before.
    assert _filter_rows(json.dumps({"doc_type": "policy", "lob": ["gl", "property"]}))[1] == 1
