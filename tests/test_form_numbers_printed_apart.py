"""A form number printed in pieces on the coverage's own page (decision 2026-12-09, form numbers printed apart).

The answer key writes "8E3560"; the endorsement's header prints "8-E-3560 Ed. 06-2020", its schedule
"BP 04 36 07 07" for "BP0436". Matched as words only, the number was printed on the forms list alone, and the
window reading the coverage on the endorsement's page was taught it without its form.
"""

from __future__ import annotations

from data_pipeline.dataset_builder.policy_windows import PolicyWindowPlan, printed_pages_in, window_target

PAGES = {1: "Forms: 8E3560 0620 Businessowners Extension Endorsement  BP0436 0106 Hired Auto",
         2: "8-E-3560  Ed. 06-2020  Debris Removal $25,000",
         3: "BUSINESSOWNERS  BP 04 36 07 07  Hired Auto Liability Included",
         4: "LS 50 limits  CAR RESERVE  40 01 rate"}


def test_a_form_number_is_found_where_its_pieces_spell_it():
    printed = printed_pages_in(PAGES)
    assert printed("8E3560") == {1}                       # as words: the forms list only
    assert printed.form("8E3560") == {1, 2}               # "8-E-3560"
    assert printed.form("BP0436") == {1, 3}               # "BP 04 36 07 07": its edition after it


def test_a_piece_is_never_part_of_a_longer_one():
    printed = printed_pages_in(PAGES)
    assert printed.form("LS5") == set()                   # "LS 50" is another number
    assert printed.form("LS50") == {4}
    assert printed.form("CARRES") == set()                # "CAR RESERVE" does not end where it would


def test_digits_alone_and_short_numbers_are_looked_up_as_words():
    printed = printed_pages_in(PAGES)
    assert printed.form("4001") == printed("4001")
    assert printed.form("B4") == printed("B4") == set()


def _v(raw, pages):
    return {"raw": raw, "parsed": raw, "page_ref": pages}


LABEL = {"coverages": [{"coverage_id": "cov_1", "coverage_code": "BOPPR_DEBRIS_REMOVAL",
                        "coverage_name": _v("Debris Removal", [2]), "form_refs": ["8E3560"]}],
         "forms_and_endorsements": [{"form_number": _v("8E3560", [1]),
                                     "title": _v("Businessowners Extension Endorsement", [1, 2])}]}


def _target(page, printed):
    plan = PolicyWindowPlan(group="arrays", window_index=0, pages=(page,), single=False)
    return window_target(LABEL, "boppr", plan, printed_pages=printed)


def test_the_coverage_is_taught_its_form_on_the_page_that_prints_it_in_pieces():
    assert _target(2, printed_pages_in(PAGES))["coverages"][0]["form_refs"] == ["8E3560"]


def test_a_page_that_prints_the_number_nowhere_still_teaches_none():
    pages = {**PAGES, 2: "Debris Removal $25,000"}
    assert "form_refs" not in _target(2, printed_pages_in(pages))["coverages"][0]


def test_a_forms_row_fragment_gets_its_number_from_a_header_that_prints_it_in_pieces():
    plan = PolicyWindowPlan(group="forms", window_index=0, pages=(2,), single=False)
    rows = window_target(LABEL, "boppr", plan, printed_pages=printed_pages_in(PAGES))["forms_and_endorsements"]
    assert rows[0]["form_number"]["raw"] == "8E3560" and rows[0]["form_number"]["page_ref"] == [2]


def test_another_lookup_is_used_as_it_is():
    """A lookup that is not :func:`printed_pages_in`'s (a test's, the ceiling's) keeps its own answer."""
    assert _target(2, lambda value: {1})["coverages"][0].get("form_refs") is None
