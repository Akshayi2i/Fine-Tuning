"""Per-template served accuracy (scripts/accuracy_by_template): a weak template
inside a healthy line of business must be visible, because the line average hides it."""

from __future__ import annotations

from scripts.accuracy_by_template import by_template, render

REPORT = {
    "per_document": {"served_field_match": {"a": 0.98, "b": 0.60, "c": 0.97, "d": 0.95}},
    "per_document_weights": {"served_field_match": {"a": 1, "b": 1, "c": 1, "d": 1}},
    "per_document_lines": {"a": "auto", "b": "auto", "c": "auto", "d": "gl"},
}
TEMPLATES = {"a": "auto_t1", "b": "auto_t2", "c": "auto_t1", "d": "gl_t1"}


def test_a_weak_template_is_separated_from_its_healthy_line():
    summary = by_template(REPORT, TEMPLATES)
    # auto has two templates: t1 (a, c) is strong, t2 (b) is weak. auto's line
    # average (~0.85) would hide t2; per template it stands out.
    assert summary["auto_t1"]["policies"] == 2
    assert summary["auto_t1"]["mean"] > 0.95
    assert summary["auto_t2"]["policies"] == 1
    assert summary["auto_t2"]["mean"] == 0.6
    assert summary["auto_t2"]["line"] == "auto"
    assert summary["gl_t1"]["line"] == "gl"
    # the pooled row keeps every real policy.
    assert summary["all"]["policies"] == 4


def test_documents_without_a_template_id_fall_under_unknown():
    summary = by_template(REPORT, {"a": "auto_t1"})  # b, c, d carry no template id
    assert summary["unknown"]["policies"] == 3
    text = render(summary, target=0.95)
    assert "BELOW TARGET" in text  # the unknown bucket (holds b=0.60) is under target
    assert "auto_t1" in text


def test_render_flags_a_thin_template():
    text = render(by_template(REPORT, TEMPLATES), target=0.95, min_docs=2)
    assert "THIN (<2)" in text  # auto_t2 and gl_t1 each have a single policy


def test_no_real_scores_gives_an_empty_breakdown():
    assert by_template({"per_document": {}}, {}) == {}
