"""The leave-out list (configs/corpus_leave_out.yaml, decision 2026-12-21): documents a corpus build keeps out, after
the split and the twin caps, so every other document trains as it would without the list."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from artifact_registry.blob_client import BlobClient, InMemoryBackend
from orchestration import pipeline_dag
from orchestration.pipeline_dag import PipelineError, apply_leave_out, leave_out_list, plan_corpus
from orchestration.runpod_controller import LocalBackend, RunPodController
from tests.test_data_health import _four_policies
from tests.test_orchestration import make_context


@pytest.fixture
def client() -> BlobClient:
    return BlobClient(backend=InMemoryBackend(), container="main", raw_container="raw")


@pytest.fixture
def controller() -> RunPodController:
    return RunPodController(backend=LocalBackend(), volume_id="vol-test", git_commit="abc1234")


def _listing(tmp_path, monkeypatch, text: str) -> None:
    import common.config

    (tmp_path / "corpus_leave_out.yaml").write_text(text, encoding="utf-8")
    monkeypatch.setattr(common.config, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(pipeline_dag, "LEAVE_OUT_CONFIG", "corpus_leave_out.yaml")


# -- the list -----------------------------------------------------------------


def test_no_file_or_an_empty_list_leaves_nothing_out(tmp_path, monkeypatch):
    import common.config

    monkeypatch.setattr(common.config, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(pipeline_dag, "LEAVE_OUT_CONFIG", "corpus_leave_out.yaml")
    assert leave_out_list() == {}
    _listing(tmp_path, monkeypatch, "documents: {}\n")
    assert leave_out_list() == {}


def test_the_list_maps_each_id_to_why(tmp_path, monkeypatch):
    _listing(tmp_path, monkeypatch, 'documents:\n  policy_0003: "copy of policy_0001: key has fewer rows"\n')
    assert leave_out_list() == {"policy_0003": "copy of policy_0001: key has fewer rows"}


@pytest.mark.parametrize("body", ["documents:\n  - policy_0003\n", 'documents:\n  policy_0003: ""\n',
                                  "documents:\n  policy_0003: 4\n"])
def test_an_entry_without_an_id_and_a_reason_is_refused(tmp_path, monkeypatch, body):
    _listing(tmp_path, monkeypatch, body)
    with pytest.raises(PipelineError, match="maps each source id to why"):
        leave_out_list()


@pytest.mark.shipped_leave_out
def test_the_shipped_list_reads_and_names_only_policies():
    listed = leave_out_list()
    assert listed and all(key.startswith("policy_") and why.startswith("copy of policy_")
                          for key, why in listed.items())


# -- applying it --------------------------------------------------------------


def _docs():
    assignment = SimpleNamespace(assignment={"f-train": "train", "f-val": "val"})
    documents = [SimpleNamespace(source_id=s, family=f) for s, f in
                 (("policy_0001", "f-train"), ("policy_0002", "f-train"), ("policy_0003", "f-val"))]
    return documents, assignment


def test_a_listed_training_document_is_left_out_and_recorded():
    documents, assignment = _docs()
    kept, left = apply_leave_out(documents, assignment, {"policy_0002": "why", "policy_0050": "capped"},
                                 out_already={"policy_0050"})
    assert [d.source_id for d in kept] == ["policy_0001", "policy_0003"]
    assert left == {"policy_0002": "why"}                    # one out already (the twin cap) is no error


def test_a_validation_or_test_document_is_refused():
    documents, assignment = _docs()
    with pytest.raises(PipelineError, match="validation or test"):
        apply_leave_out(documents, assignment, {"policy_0003": "why"})


def test_an_id_the_build_does_not_hold_is_refused():
    documents, assignment = _docs()
    with pytest.raises(PipelineError, match="does not hold"):
        apply_leave_out(documents, assignment, {"policy_9999": "why"})


# -- in the corpus plan -------------------------------------------------------


def test_the_plan_leaves_the_listed_copy_out_and_every_other_row_as_it_was(client, controller, monkeypatch):
    _four_policies(client)
    ctx = make_context(client, controller)
    before = plan_corpus(ctx)
    train = sorted({row["source_id"] for row in before.built.rows_by_split["train"]})
    assert train, "the fixtures put a document in train"
    target = train[0]

    monkeypatch.setattr(pipeline_dag, "leave_out_list", lambda: {target: "copy of x: key has fewer rows"})
    after = plan_corpus(make_context(client, controller))

    assert after.left_out == {target: "copy of x: key has fewer rows"}
    assert target not in {d.source_id for d in after.documents}
    assert target not in {row["source_id"] for row in after.built.all_rows}
    assert after.assignment.assignment == before.assignment.assignment        # the split did not move

    def rows(plan):
        return sorted((r["source_id"], r.get("modality_mode"), str(r.get("window_pages")), str(r.get("target")))
                      for r in plan.built.all_rows if r["source_id"] != target)

    assert rows(after) == rows(before)                                          # every other row as it was
    assert {k: v for k, v in after.modes.draws.items() if k[0] != target} == {
        k: v for k, v in before.modes.draws.items() if k[0] != target}                # the same modes drawn


def test_the_data_health_report_counts_it_apart():
    from data_pipeline.data_health import assess

    built = SimpleNamespace(all_rows=[{"source_id": "policy_0001"}], skipped=[], cap_report={}, window_notes=None)
    health = assess([SimpleNamespace(source_id="policy_0001", ocr_pages=["x"])], built,
                    left_out_by_list=["policy_0002"])
    assert health.documents_loaded == 2 and health.missing == []
    assert "the leave-out list (configs/corpus_leave_out.yaml): 1" in health.render()
