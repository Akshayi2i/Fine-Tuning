"""Labelled documents read in one run: stage 1 imports each PDF with its label, stage 2 reads its pages, and the
labeling stage holds every labelled value against that reading before a corpus is built (2026-12-13: cycle 3's
pages are read by our own MinerU, headers and footers kept, inside the pipeline)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from artifact_registry import paths
from artifact_registry.blob_client import BlobClient, InMemoryBackend
from orchestration.pipeline_dag import (
    PipelineError,
    StageContext,
    labelled_bundles,
    post_ocr_check,
    stage_ingestion,
)
from orchestration.runpod_controller import LocalBackend, RunPodController

GOLDEN = json.loads((Path(__file__).resolve().parent / "fixtures/golden/policy_0001.golden.json")
                    .read_text(encoding="utf-8"))
#: A line whose schema is still self-contained, the shape GOLDEN is written in (test_import_labeled_pdfs.LINE).
LINE = "equipment_breakdown"
REVIEWED = {"reviewer_id": "a.reviewer", "review_date": "2026-10-20"}


@pytest.fixture(autouse=True)
def _stub_pdf_inspection(monkeypatch):
    from data_pipeline.ingestion import pull_raw_pdfs

    monkeypatch.setattr(pull_raw_pdfs, "inspect_pdf",
                        lambda path: {"page_count": 1, "is_scanned": False, "text_chars_per_sampled_page": 900.0})


@pytest.fixture
def client() -> BlobClient:
    return BlobClient(backend=InMemoryBackend(), container="main", raw_container="raw")


def context(client: BlobClient, input_dir: Path, **over) -> StageContext:
    raw = BlobClient(backend=client._backend, container="main", raw_container="raw", context="ingestion")
    return StageContext(client=client, raw_client=raw, out_version="v1", input_dir=input_dir,
                        controller=RunPodController(backend=LocalBackend(), volume_id="vol", git_commit="abc1234"),
                        **over)


def bundle(root: Path, name: str, *, golden=None, metadata=None, pdf: bytes | None = None) -> Path:
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "document.pdf").write_bytes(pdf or f"%PDF-1.7 {name}".encode())
    (folder / "golden.json").write_text(json.dumps(GOLDEN if golden is None else golden), encoding="utf-8")
    (folder / "metadata.json").write_text(json.dumps(
        {"lob": [LINE], **REVIEWED} if metadata is None else metadata), encoding="utf-8")
    return folder


# --------------------------------------------------------------------------
# Stage 1: a folder of labelled documents
# --------------------------------------------------------------------------


def test_only_folders_holding_a_label_are_labelled_documents(tmp_path):
    bundle(tmp_path, "b")
    bundle(tmp_path, "a")
    (tmp_path / "loose").mkdir()
    assert [p.name for p in labelled_bundles(tmp_path)] == ["a", "b"]
    assert labelled_bundles(tmp_path / "missing") == []


def test_labelled_documents_are_imported_with_their_labels_not_as_bare_pdfs(tmp_path, client):
    """Read as PDFs (its rglob), each was stored with no label and its split and twin marks lost."""
    bundle(tmp_path, "original", metadata={"lob": [LINE], **REVIEWED, "split": "test"})
    bundle(tmp_path, "twin", metadata={"lob": [LINE], **REVIEWED, "synthetic": True, "sample": 3,
                                       "split": "train", "review_inherited_from": f"{LINE}/seed_1"})
    result = stage_ingestion(context(client, tmp_path))

    assert result.data["ingested"] == 2 and result.data["failed"] == []
    ids = [p.split("/")[-2] for p in client.list("golden-labels/") if p.endswith("golden.json")]
    assert len(ids) == 2
    metas = {m["imported_from"]: m for m in
             (client.read_json(paths.label_metadata("policy", sid)) for sid in ids)}
    assert metas["original"]["split"] == "test" and metas["original"]["synthetic"] is False
    assert metas["twin"]["synthetic"] is True and metas["twin"]["twin_index"] == 3
    assert all(m["awaiting_ocr"] for m in metas.values())       # stage 2 reads the pages


def test_one_failing_labelled_document_stops_the_stage_with_nothing_imported(tmp_path, client):
    bundle(tmp_path, "good")
    bundle(tmp_path, "unreviewed", metadata={"lob": [LINE]})     # no review record: refused
    with pytest.raises(PipelineError, match="1 of 2 labelled policy folder.*nothing was imported"):
        stage_ingestion(context(client, tmp_path))
    assert not client.list("golden-labels/")


def test_a_loose_pdf_beside_labelled_documents_is_refused(tmp_path, client):
    bundle(tmp_path, "good")
    (tmp_path / "stray.pdf").write_bytes(b"%PDF-1.7 stray")
    with pytest.raises(PipelineError, match="1 PDF.*outside them.*stray.pdf"):
        stage_ingestion(context(client, tmp_path))
    assert not client.list("golden-labels/")


def test_a_second_run_refreshes_the_labels_rather_than_storing_the_pdfs_again(tmp_path, client):
    bundle(tmp_path, "a")
    first = stage_ingestion(context(client, tmp_path))
    again = stage_ingestion(context(client, tmp_path))
    assert first.data["ingested"] == 1 and first.data["duplicates"] == 0
    assert again.data["ingested"] == 0 and again.data["duplicates"] == 1


def test_a_folder_of_plain_pdfs_is_ingested_as_before(tmp_path, client):
    (tmp_path / "one.pdf").write_bytes(b"%PDF-1.7 plain")
    result = stage_ingestion(context(client, tmp_path))
    assert result.data["ingested"] == 1
    assert not client.list("golden-labels/")


# --------------------------------------------------------------------------
# The post-OCR check inside the run
# --------------------------------------------------------------------------


def env(raw, page=1):
    return {"raw": raw, "parsed": raw, "confidence": {"score": 1.0}, "page_ref": [page], "flagged": False}


def seed_read(client: BlobClient, source_id: str, label: dict, pages: list[str]) -> None:
    client.write_json(paths.golden_label("policy", source_id), label)
    client.write_json(paths.label_metadata("policy", source_id), {"lob": "gl", "document_kind": "hybrid"})
    client.write_json(paths.ocr_meta("policy", source_id), {"source_id": source_id, "page_count": len(pages)})
    for number, text in enumerate(pages, 1):
        client.write_text(paths.processed_page("policy", source_id, number, "md"), text)


LABEL = {"named_insured": {"primary_name": env("Jane Fake Holdings")},
         "policy": {"policy_number": env("GL-1234567")},
         "forms_and_endorsements": [{"form_number": env("CG 00 01", page=2)}]}


def test_the_check_passes_and_counts_form_numbers_apart(tmp_path, client, monkeypatch):
    monkeypatch.setenv("FIDEON_WORKSPACE", str(tmp_path))
    seed_read(client, "policy_0001", LABEL,
              ["Named insured JANE FAKE HOLDINGS policy GL-1234567", "COMMERCIAL GENERAL LIABILITY\nCG 00 01 04 13"])
    out = post_ocr_check(context(client, tmp_path))
    assert out["policy"]["found_rate"] == 1.0
    assert out["policy"]["form_number_found_rate"] == 1.0
    assert Path(out["policy"]["report"]).is_file()
    assert Path(out["policy"]["report"]).parent == tmp_path / "ocr_check_default_v1" / "policy"


def test_a_reading_that_lost_what_the_labels_cite_stops_the_run(tmp_path, client, monkeypatch):
    """A footer dropped: the form number its page prints is in no page's text."""
    monkeypatch.setenv("FIDEON_WORKSPACE", str(tmp_path))
    seed_read(client, "policy_0001", LABEL, ["nothing the label holds", ""])
    with pytest.raises(PipelineError, match="post-OCR check failed for policy.*Nothing was built or trained"):
        post_ocr_check(context(client, tmp_path))


def test_the_labeling_stage_runs_the_check_only_when_asked(tmp_path, client, monkeypatch):
    from orchestration.pipeline_dag import stage_labeling

    monkeypatch.setenv("FIDEON_WORKSPACE", str(tmp_path))
    seed_read(client, "policy_0001", LABEL, ["nothing the label holds", ""])
    ctx = context(client, tmp_path, min_labels_per_type=1, dry_run=False)
    assert stage_labeling(ctx).data["post_ocr_check"] == {}           # off: code that builds a context
    ctx.check_ocr = True
    with pytest.raises(PipelineError, match="post-OCR check failed"):
        stage_labeling(ctx)


def test_the_command_line_turns_the_check_on_unless_told_not_to(client):
    from orchestration.run import build_context, build_parser

    controller = RunPodController(backend=LocalBackend(), volume_id="vol", git_commit="abc1234")
    on = build_parser().parse_args(["finetune", "--dry-run"])
    off = build_parser().parse_args(["finetune", "--dry-run", "--skip-ocr-check"])
    assert build_context(on, client=client, controller=controller).check_ocr is True
    assert build_context(off, client=client, controller=controller).check_ocr is False
