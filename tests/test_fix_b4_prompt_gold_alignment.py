"""The prompt says what the golds teach (fixes approved 2026-12-04).

Each conflict found between the model's instructions and the label rules that
clean the golds (data_pipeline/ingestion/label_rules.py, contracts/label_rules.py)
is pinned here from both sides: what the prompt now says, and what the rule does.
Also: prompt text written in Python is part of the prompt hash.
"""

from __future__ import annotations

import pytest

from common.prompts import compact_fields_for_prompt, prompt_hash, render_system_prompt
from common.schemas import resolved_schema


def _description(definition: str, field: str | None = None, lob: str = "gl") -> str:
    node = resolved_schema("policy", None, lob)["$defs"][definition]
    return (node["properties"][field] if field else node)["description"]


# --------------------------------------------------------------------------
# 1) form_refs: the forms list's form_number, without the edition (R2)
# --------------------------------------------------------------------------


def test_form_refs_are_described_as_the_rule_writes_them():
    from data_pipeline.ingestion.label_rules import strip_form_ref_editions

    text = _description("Coverage", "form_refs")
    assert "without its edition" in text and "exactly as printed" not in text
    gold = {"forms_and_endorsements": [{"form_number": {"raw": "SP 30 18", "parsed": "SP 30 18", "page_ref": [2]},
                                        "edition_date": {"raw": "10 18", "parsed": "10/18", "page_ref": [2]}}],
            "coverages": [{"form_refs": ["SP 30 18 10 18"]}]}
    strip_form_ref_editions(gold)
    assert gold["coverages"][0]["form_refs"] == ["SP 30 18"]


# --------------------------------------------------------------------------
# 2) a coverage premium printed only as a word is left out (R3)
# --------------------------------------------------------------------------


def test_a_coverage_premium_printed_as_a_word_is_described_as_left_out():
    from data_pipeline.ingestion.label_rules import clear_premiums_without_amount

    text = _description("Coverage", "premium")
    assert "Left out" in text and "'Included'" in text
    gold = {"coverages": [{"premium": {"raw": "Included", "parsed": None, "page_ref": [2]}},
                          {"premium": {"raw": "$250", "parsed": 250, "page_ref": [2]}}]}
    clear_premiums_without_amount(gold)
    assert "premium" not in gold["coverages"][0] and gold["coverages"][1]["premium"]["parsed"] == 250


def test_r3_touches_coverage_premiums_only_so_the_money_kind_keeps_its_null():
    """R3 empties no other money field: a form's premium printed 'Included' stays as a null amount, as the money
    kind's text says."""
    from data_pipeline.ingestion.label_rules import clear_premiums_without_amount

    gold = {"forms_and_endorsements": [{"premium": {"raw": "Included", "parsed": None, "page_ref": [3]}}]}
    assert clear_premiums_without_amount(gold) == []
    assert "null when the printed wording is not an amount" in _description("MoneyValue")


# --------------------------------------------------------------------------
# 3) capitals of a value shown as text are never changed
# --------------------------------------------------------------------------


@pytest.mark.parametrize("path, printed", [
    (("named_insured", "entity_type"), "CORPORATION"),
    (("named_insured", "entity_type"), "LIMITED LIABILITY COMPANY"),
    (("policy", "policy_type"), "BUSINESSOWNERS POLICY"),
    (("carrier", "company_type"), "MUTUAL COMPANY"),
])
def test_a_text_value_in_capitals_keeps_its_capitals(path, printed):
    from data_pipeline.ingestion.label_rules import normalise_value_shapes

    gold = {path[0]: {path[1]: {"raw": printed, "parsed": printed, "page_ref": [1]}}}
    assert normalise_value_shapes(gold) == []
    assert gold[path[0]][path[1]]["parsed"] == printed


def test_entity_type_is_shown_as_text_and_the_prompt_says_keep_capitals():
    fields = "\n".join(compact_fields_for_prompt("policy", None, "gl", group)["fields"]
                       for group in ("decl", "arrays", "forms", "lineblk"))
    assert any(line.strip().startswith("entity_type: text") for line in fields.splitlines())
    assert "change capitalisation" in render_system_prompt("policy", "image_only", None, "gl", "decl")


def test_a_whole_amount_is_still_written_whole():
    from data_pipeline.ingestion.label_rules import normalise_value_shapes

    gold = {"coverages": [{"premium": {"raw": "$400.00", "parsed": 400.0, "page_ref": [2]}}]}
    assert [kind for kind, _ in normalise_value_shapes(gold)] == ["whole number written whole"]
    assert gold["coverages"][0]["premium"]["parsed"] == 400


# --------------------------------------------------------------------------
# 4) the money kind, the edition, application pages
# --------------------------------------------------------------------------


def test_the_money_kind_names_included_only_where_the_entry_has_one():
    text = _description("MoneyValue")
    assert "Where the entry has an `included` field" in text
    for definition in ("Form", "ParticipatingInsurer"):
        properties = resolved_schema("policy", None, "gl")["$defs"].get(definition, {}).get("properties", {})
        assert "included" not in properties          # the reason the sentence is conditional


def test_the_edition_is_described_as_the_golds_write_it():
    from contracts.label_rules import edition_mm_yy

    text = _description("Form", "edition_date")
    assert "MM/YY" in text and "'05 11' -> '05/11'" in text
    assert edition_mm_yy("05 11") == "05/11"         # the example is what the rule derives
    listing = compact_fields_for_prompt("policy", None, "gl", "forms")["fields"]
    assert "edition_date: text - Edition date of the form. `v` is its month and year as MM/YY" in listing


def test_the_application_rule_is_in_both_policy_prompts():
    rule = "never list a form or a coverage that only the application prints"
    assert rule in render_system_prompt("policy", "image_only", None, "gl", "forms")        # fast (shipped)


@pytest.mark.format_profile("standard")
def test_the_application_rule_is_in_the_standard_policy_prompt():
    rule = "never list a form or a coverage that only the application prints"
    assert rule in render_system_prompt("policy", "image_only", None, "gl", "forms")


# --------------------------------------------------------------------------
# 5) prompt text written in Python is hashed
# --------------------------------------------------------------------------


@pytest.mark.parametrize("module, name, value", [
    ("common.prompts", "SHORT_MEANING_CHARS", 120),
    ("common.prompts", "_COMPACT_WORDS", (("`raw`", "`R`"),)),
    ("common.prompts", "HINT_HEADER", "\n\n# About this file\n"),
    ("common.prompts", "GROUP_BLOCK_SEPARATOR", "\n"),
    ("contracts.page_text", "PAGE_MARKER", "[page {page} of {total}]"),
    ("contracts.page_text", "EMPTY_PAGE_TEXT", "(blank page)"),
])
def test_editing_python_prompt_text_changes_the_hash(monkeypatch, module, name, value):
    import importlib

    before = prompt_hash()
    monkeypatch.setattr(importlib.import_module(module), name, value)
    assert prompt_hash() != before


@pytest.mark.format_profile("standard")
@pytest.mark.parametrize("module, name, value, moves", [
    ("contracts.page_text", "PAGE_MARKER", "[page {page} of {total}]", True),
    ("common.prompts", "HINT_HEADER", "\n\n# About this file\n", True),
    ("common.prompts", "SHORT_MEANING_CHARS", 120, False),       # the fast field list's alone
    ("common.prompts", "GROUP_BLOCK_SEPARATOR", "\n", False),
])
def test_the_standard_hash_moves_only_with_text_its_requests_carry(monkeypatch, module, name, value, moves):
    import importlib

    before = prompt_hash()
    monkeypatch.setattr(importlib.import_module(module), name, value)
    assert (prompt_hash() != before) is moves
