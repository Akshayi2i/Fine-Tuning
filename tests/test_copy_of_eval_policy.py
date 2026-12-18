"""Copies of validation and test policies trained on purpose (the owner's decision, 18 Dec 2026).

A copy shares its source's family, so the corpus build and the audit refuse it in train while its source is in val or
test. Marked ``copy_of_eval_policy`` in its metadata, a synthetic copy delivered as train is its own family (one per
source's copies) and trains; the split record names each such source, so every report can say the test reads policies
whose copies trained. The mark never applies to a real document or to a copy left in val/test.
"""

from __future__ import annotations

import pytest

from tests.test_delivered_split import _loaded


def _copies(pairs, marked):
    docs = _loaded(pairs)
    for doc, mark in zip(docs, marked, strict=True):
        doc.synthetic = mark is not None
        doc.copy_of_eval_policy = bool(mark)
    return docs


def test_a_marked_copy_trains_beside_its_test_source():
    from orchestration.pipeline_dag import delivered_split_of, use_delivered_families

    # a real test policy, its marked copy in train, and an ordinary training copy of a training policy
    docs = _copies([("test", "s1"), ("train", "s1"), ("train", "s2"), ("train", "s2"), ("val", "s3")],
                   [None, True, None, False, None])
    assert use_delivered_families(docs)
    assert docs[1].family == "delivered-copy:s1"
    assert delivered_split_of(docs) == {"delivered:s1": "test", "delivered-copy:s1": "train",
                                        "delivered:s2": "train", "delivered:s3": "val"}


def test_an_unmarked_copy_of_a_test_source_is_still_refused():
    from orchestration.pipeline_dag import PipelineError, delivered_split_of, use_delivered_families

    docs = _copies([("test", "s1"), ("train", "s1")], [None, False])
    use_delivered_families(docs)
    with pytest.raises(PipelineError, match="both test and train"):
        delivered_split_of(docs)


@pytest.mark.parametrize("split,mark,what", [
    ("train", None, "a real document"),          # a real document can never carry the mark
    ("test", True, "synthetic"),                 # nor a copy left in test
])
def test_the_mark_is_only_for_a_synthetic_copy_delivered_as_train(split, mark, what):
    from orchestration.pipeline_dag import PipelineError, use_delivered_families

    docs = _copies([("val", "s0"), (split, "s1")], [None, mark])
    docs[1].copy_of_eval_policy = True
    with pytest.raises(PipelineError, match=f"carries copy_of_eval_policy but is {what}"):
        use_delivered_families(docs)


def test_the_audit_lets_a_marked_copy_train_and_blocks_a_wrong_mark():
    from data_pipeline.audit import DocumentAudit, delivered_split_findings

    ok = [DocumentAudit(folder="real", split="test", template_id="s1"),
          DocumentAudit(folder="copy", split="train", template_id="s1", synthetic=True, copy_of_eval_policy=True),
          DocumentAudit(folder="other", split="val", template_id="s2")]
    assert delivered_split_findings(ok) == []
    unmarked = [ok[0], DocumentAudit(folder="copy", split="train", template_id="s1", synthetic=True), ok[2]]
    assert [f.folder for f in delivered_split_findings(unmarked)] == ["real", "copy"]
    wrong = ok + [DocumentAudit(folder="real2", split="train", template_id="s3", copy_of_eval_policy=True)]
    assert [(f.folder, "only for a synthetic copy" in f.detail) for f in delivered_split_findings(wrong)] \
        == [("real2", True)]


def test_the_split_record_names_the_sources_whose_copies_trained():
    from data_pipeline.dataset_builder.split_groups import GroupSplitAssignment
    from orchestration.pipeline_dag import split_policy

    assignment = GroupSplitAssignment(delivered=True)
    assert assignment.as_dict()["eval_policy_copies_trained"] == {}
    assignment.eval_policy_copies_trained = {"s1": 3, "s4": 2}
    record = assignment.as_dict()
    assert record["eval_policy_copies_trained"] == {"s1": 3, "s4": 2}
    assert split_policy(record)["eval_policy_copies_trained"] == {"sources": 2, "copies": 5}
    assert split_policy({})["eval_policy_copies_trained"] == {"sources": 0, "copies": 0}
