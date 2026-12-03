"""The line question trained on the model detector's own messages (workstream A6;
Documentation/LOB_DETECTION_AND_PACKAGE_READ.md section 4/A6).

``package_rows.lob_question_rows`` asks A2's ``detection_messages`` over a gold
document's page groups and answers A2's ``detection_answer`` with the gold's
lines and the evidence A1's ``page_evidence`` finds on those pages - only quotes
the page prints. A1 and A2 are built in parallel, so they are faked here at
their spec interfaces.
"""

from __future__ import annotations

import json
import sys
import types
from collections import Counter

import pytest

from common.lob import adapter_lines
from data_pipeline.dataset_builder import package_rows as R
from data_pipeline.dataset_builder.build_jsonl import (
    CorpusBuildError,
    SourceDocument,
    build_corpus,
    lob_question_rows_enabled,
)
from data_pipeline.dataset_builder.split_groups import GroupSplitAssignment
from serving.lob_detection.types import Evidence
from tests.test_package_training_rows import PART_GOLDS, TEXTS, package_document

#: What the fake text detector recognises: a phrase, the line it points to, its weight.
SIGNALS = (("COMMERCIAL GENERAL LIABILITY", "gl", 1.0), ("COMMERCIAL PROPERTY", "property", 1.0),
           ("$1,000,000", "gl", 0.3))


def _page_evidence(page, text, signals=None):
    found = [Evidence(line=line, page=page, quote=phrase, signal="title", weight=weight)
             for phrase, line, weight in SIGNALS if phrase in text]
    if page == 4:
        # A quote the page does not print: never taught.
        found.append(Evidence(line="gl", page=page, quote="LIABILITY NOT ON THIS PAGE", signal="model"))
    return found


def _detection_messages(image_paths, page_texts, pages, total_pages, lines):
    content = []
    for index, image in enumerate(image_paths):
        content.append({"type": "image", "image": image})
        if page_texts is not None:
            content.append({"type": "text", "text": f"<page {pages[index]} of {total_pages}>\n{page_texts[index]}"})
    return [{"role": "system", "content": "Which lines? " + ", ".join(lines)}, {"role": "user", "content": content}]


def _detection_answer(lines_found, package, reasoning):
    return json.dumps({"lines": list(lines_found), "package": package, "reasoning": reasoning})


@pytest.fixture
def detectors(monkeypatch):
    """A1, A2 and the decision chain's settings at their spec interfaces (2 pages per call)."""
    text = types.ModuleType("serving.lob_detection.text_detector")
    text.page_evidence = _page_evidence
    model = types.ModuleType("serving.lob_detection.model_detector")
    model.detection_messages = _detection_messages
    model.detection_answer = _detection_answer
    decide = types.ModuleType("serving.lob_detection.decide")
    decide.detection_settings = lambda: types.SimpleNamespace(batch_pages=2)
    for module in (text, model, decide):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return model


def _single(lob="gl", texts=TEXTS, doc_type="policy"):
    return SourceDocument(source_id="gl_1", doc_type=doc_type, golden_label=PART_GOLDS["gl"], ocr_pages=list(texts),
                          image_paths=[f"processed/default/policy/gl_1/page_{p}.png" for p in range(1, len(texts) + 1)],
                          lob=lob, tenant_id="default")


def test_a_single_line_asks_serving_s_question_over_the_first_group_that_prints_its_evidence(detectors):
    counts = Counter()
    rows = R.lob_question_rows(_single(), "train", ("ocr_plus_image", "image_only"), counts=counts)
    # Pages 1-2 print no gl evidence: no row (its answer would name a line on no evidence).
    # Pages 3-4 do; reading stops there, as serving's detector stops when sure.
    assert [(row["window_pages"], row["modality_mode"]) for row in rows] == [
        ([3, 4], "ocr_plus_image"), ([3, 4], "image_only")]
    clean, image_only = rows
    assert clean["messages"][:2] == _detection_messages(
        ["processed/default/policy/gl_1/page_3.png", "processed/default/policy/gl_1/page_4.png"],
        [TEXTS[2], TEXTS[3]], [3, 4], 6, sorted(adapter_lines()))
    assert image_only["messages"][:2] == _detection_messages(
        ["processed/default/policy/gl_1/page_3.png", "processed/default/policy/gl_1/page_4.png"],
        None, [3, 4], 6, sorted(adapter_lines()))
    answer = R.answer_json(clean)
    assert answer["package"] is False
    assert answer["lines"] == [{"line": "gl", "confidence": 1.0, "evidence": [
        {"page": 3, "quote": "COMMERCIAL GENERAL LIABILITY"}, {"page": 3, "quote": "$1,000,000"}]}]
    assert "LIABILITY NOT ON THIS PAGE" not in clean["messages"][-1]["content"]      # only what the page prints
    assert answer == R.answer_json(image_only)                                       # one answer per group
    assert {row["read"] for row in rows} == {"lob_question"} and {row["task"] for row in rows} == {"lob_detection"}
    assert clean["line"] == "gl" and clean["lob"] == ["gl"] and clean["mode_index"] == 0
    assert counts["lob_question.rows"] == 2 and counts["lob_question.groups_without_evidence"] == 1


def test_a_package_lists_every_part_line_with_package_true(detectors):
    rows = R.lob_question_rows(package_document(), "train", ("ocr_plus_image",))
    answers = [R.answer_json(row) for row in rows]
    assert [row["window_pages"] for row in rows] == [[3, 4], [5, 6]]
    assert all(answer["package"] is True for answer in answers)
    # Each group lists the part lines it prints evidence for (pages 5-6 print a gl limit too); over the
    # groups read, every part line.
    assert [[line["line"] for line in answer["lines"]] for answer in answers] == [["gl"], ["gl", "property"]]
    assert {row["line"] for row in rows} == {"commercial_package"}
    assert all(row["lob"] == ["gl", "property"] for row in rows)


def test_a_noisy_row_reads_its_own_corrupted_text_the_same_on_every_build(detectors):
    clean, noisy = R.lob_question_rows(_single(), "train", ("ocr_plus_image", "noisy_ocr_image"))
    assert noisy["messages"][1] != clean["messages"][1]
    assert noisy["messages"][-1] == clean["messages"][-1]                 # evidence from the page as printed
    again = R.lob_question_rows(_single(), "train", ("noisy_ocr_image",))
    assert again[0]["messages"] == noisy["messages"]


def test_no_row_for_what_has_no_known_line(detectors):
    assert R.lob_question_rows(_single(doc_type="lossrun"), "train", ("ocr_plus_image",)) == []
    assert R.lob_question_rows(_single(lob="pet_insurance"), "train", ("ocr_plus_image",)) == []
    # A package delivered without its parts: its part lines are unknown.
    assert R.lob_question_rows(_single(lob="commercial_package"), "train", ("ocr_plus_image",)) == []
    counts = Counter()
    assert R.lob_question_rows(_single(texts=["nothing", "here"]), "train", ("ocr_plus_image",), counts=counts) == []
    assert counts["lob_question.lines_without_evidence"] == 1


def test_the_corpus_builds_them_on_request_and_leaves_an_over_budget_one_out_alone(detectors, monkeypatch):
    from data_pipeline.dataset_builder import cap_check

    # A tight budget for the over-budget check below (configs/shared/sequence.yaml ``lob_detection``, its own task
    # since 2026-12-03 - the test pins its own numbers so the check does not move with the config).
    real = cap_check.sequence_for_task
    monkeypatch.setattr(cap_check, "sequence_for_task", lambda task, doc_type=None: (
        {"max_seq_len": 16384, "max_output_tokens": 1024} if task == "lob_detection" else real(task, doc_type)))
    document = package_document()
    assignment = GroupSplitAssignment(assignment={document.family: "train"})
    assert not lob_question_rows_enabled()                     # off until the training config says so
    plain = build_corpus([package_document()], assignment)
    assert not [row for row in plain.rows_by_split["train"] if row.get("read") == "lob_question"]

    built = build_corpus([document], assignment, with_lob_question_rows=True)
    questions = [row for row in built.rows_by_split["train"] if row.get("read") == "lob_question"]
    assert questions and all("epoch" in row and "mode_index" not in row for row in questions)
    assert built.target_counts["lob_question.rows"] == len(questions)

    monkeypatch.setattr(detectors, "detection_answer",
                        lambda lines, package, reasoning: _detection_answer(lines, package, reasoning * 100))
    over = build_corpus([package_document()], assignment, with_lob_question_rows=True)
    train = over.rows_by_split["train"]
    assert not [row for row in train if row.get("read") == "lob_question"]
    assert over.target_counts["lob_question.rows_left_out"] > 0
    assert {row["read"] for row in train} == {"package_common", "package_part:gl", "package_part:property"}


def test_the_old_classifier_question_stays_refused():
    with pytest.raises(CorpusBuildError, match="serving does not ask"):
        build_corpus([_single()], None, with_classify_rows=True)


def test_the_adapter_view_keeps_line_questions_under_the_document_s_line(detectors):
    from training.corpus_view import _filter_rows, _line_of

    rows = R.lob_question_rows(package_document(), "train", ("ocr_plus_image",))
    rows += R.lob_question_rows(_single(), "train", ("ocr_plus_image",))
    kept, dropped = _filter_rows("\n".join(json.dumps(row) for row in rows))
    assert dropped == 0
    assert sorted({_line_of(row) for _, row in kept}) == ["commercial_package", "gl"]


def test_the_batch_size_is_serving_s_and_the_spec_default_without_the_decision_chain(monkeypatch):
    from common.config import CONFIG_DIR, load_yaml

    monkeypatch.setitem(sys.modules, "serving.lob_detection.decide", None)       # not built: import fails
    serving = load_yaml(CONFIG_DIR / "inference" / "vllm_serving.yaml")
    configured = ((serving.get("routing") or {}).get("lob_detection") or {}).get("batch_pages")
    assert R.detection_batch_pages() == (int(configured) if configured else R.DEFAULT_BATCH_PAGES)
    assert R.DEFAULT_BATCH_PAGES == 4
