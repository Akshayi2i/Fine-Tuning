"""Printed-values check fixes approved 2026-12-04 (review of serving, items a-e).

Each fix keeps a value the page does print; each has a test beside it showing an invented look-alike is still
taken out (common.grounding, serving.printed_values).
"""

from __future__ import annotations

import pytest

from common.grounding import (
    NOT_PRINTED,
    ON_CITED_PAGE,
    UNCHECKED,
    MonthDate,
    ground,
    ground_tolerant,
    printed_forms,
)
from serving.printed_values import IMAGE_REGION_FLAG, REMOVED_FLAG, hold_to_printed


def _status(envelope: dict, page: str) -> str:
    """The verdict serving reaches: the first form a page prints, else the first form's verdict."""
    verdicts = [ground_tolerant(form, envelope.get("page_ref", [1]), {1: page}) for form in printed_forms(envelope)]
    return next((v for v in verdicts if v.printed), verdicts[0]).status


def _env(raw, parsed=None) -> dict:
    return {"raw": raw, "parsed": raw if parsed is None else parsed, "page_ref": [1]}


TITLE = "Additional Insured - Owners, Lessees Or Contractors - Scheduled Person Or Organization"
TABLE = ("<table><tr><td>CG 20 10</td><td>Additional Insured - Owners, Lessees Or</td></tr><tr><td></td>"
         "<td>Contractors - Scheduled Person Or Organiza-\ntion</td></tr></table>")


# --------------------------------------------------------------------------
# The review's inputs (g1-g4), each with the verdict it must now reach
# --------------------------------------------------------------------------

@pytest.mark.parametrize(("envelope", "page", "expected"), [
    (_env(".9400", 0.94), "Rate per $100 .9400", ON_CITED_PAGE),
    (_env(".0749", 0.0749), "Rate .0710", NOT_PRINTED),                                   # e: was on_cited_page
    (_env("04/01/26", "04/01/2026"), "Effective 4/1/26 to 4/1/27", ON_CITED_PAGE),        # b: was not_printed
    (_env("4/1/26", "04/01/2026"), "Effective 4/1/26 to 4/1/27", ON_CITED_PAGE),
    (_env("04/01/2026"), "Effective April 1, 2026", ON_CITED_PAGE),                       # b: was not_printed
    (_env("04/01/2026"), "Eff 01-APR-2026", ON_CITED_PAGE),                               # b: was not_printed
    (_env("$500", 500), "| Deductible ($) |\n| 500 |", ON_CITED_PAGE),                    # c: was not_printed
    (_env("1,000", 1000), "Deductible 1000", ON_CITED_PAGE),                              # c: was not_printed
    (_env(TITLE), TABLE, ON_CITED_PAGE),                                                  # a: was not_printed
    (_env("Contractors Equipment Floater"), "Contrac-\ntors Equip-\nment Floater", ON_CITED_PAGE),
    (_env("BOP1234567"), "Policy No. BOP12\n34567", ON_CITED_PAGE),
    (_env("1HGCM82633A004352"), "SCHEDULE OF COVERED AUTOS\n![](images/table.jpg)", NOT_PRINTED),  # d: see below
    (_env("$1,000,000", 1000000), "Each Occurrence $1M", NOT_PRINTED),
    (_env("2.5%", 2.5), "Deductible 2.5 % of TIV", ON_CITED_PAGE),
])
def test_the_review_inputs_reach_the_right_verdict(envelope, page, expected):
    assert _status(envelope, page) == expected


@pytest.mark.parametrize(("page", "expected"), [
    (TITLE, ON_CITED_PAGE),
    (f"{TITLE[:-4]}-\ntion", ON_CITED_PAGE),
    (TABLE.replace("Organiza-\ntion", "Organization"), ON_CITED_PAGE),
    (TABLE, ON_CITED_PAGE),                                                               # a: was not_printed
    # A form number between the two lines of the title is outside this fix: still not found.
    ("Additional Insured - Owners, Lessees Or\nCG 20 10 04 13\nContractors - Scheduled Person Or Organiza-\ntion",
     NOT_PRINTED),
])
def test_g2_title_pages(page, expected):
    assert ground_tolerant(TITLE, [1], {1: page}).status == expected


# --------------------------------------------------------------------------
# a) A word a table cell breaks with a hyphen
# --------------------------------------------------------------------------

def test_a_hyphen_broken_word_in_a_table_cell_is_printed():
    page = "<td>Northwestern Mu-\ntual</td><td>Contractors</td>"
    assert ground_tolerant("Northwestern Mutual Contractors", [1], {1: page}).status == ON_CITED_PAGE
    assert ground_tolerant("Northwestern Mutual Contractors", [1],
                           {1: '<table><tr><td colspan="2">Northwestern Mu-<br>tual</td></tr>'
                               "<tr><td>Contractors</td></tr></table>"}).printed


def test_a_table_does_not_make_an_invented_name_or_title_printed():
    page = "<td>Northwestern Mu-\ntual</td><td>Contractors</td>"
    # Not "Western Mutual Contractors": the letters-run-together rule finds it inside "Northwestern..." on plain text
    # too (so at HEAD before these fixes) - a separate, older gap, reported, not changed here.
    for invented in ("Northwestern National Contractors", "Northwestern Mutual Builders", "Eastern Mutual Contractors"):
        assert ground_tolerant(invented, [1], {1: page}).status == NOT_PRINTED, invented
    for invented in ("Additional Insured - Designated Person Or Organization",
                     "Additional Insured - Owners, Lessees Or Contractors - Completed Operations"):
        assert ground_tolerant(invented, [1], {1: TABLE}).status == NOT_PRINTED, invented
    # The tags are not printed words.
    assert ground_tolerant("td tr table", [1], {1: TABLE}).status == NOT_PRINTED


# --------------------------------------------------------------------------
# b) Dates: a two-digit year, the month as a word
# --------------------------------------------------------------------------

@pytest.mark.parametrize("page", [
    "Effective April 1, 2026", "Effective Apr. 1, 2026", "EFFECTIVE APRIL 01, 2026", "Eff 01-APR-2026",
    "Eff 1 April 2026", "Eff 01APR2026", "Effective April 1st, 2026", "Eff 01-Apr-26",
])
def test_a_date_is_printed_with_its_month_as_a_word(page):
    assert _status(_env("04/01/2026"), page) == ON_CITED_PAGE
    assert _status(_env("2026-04-01"), page) == ON_CITED_PAGE


def test_a_two_digit_year_is_looked_for_in_each_numeric_form():
    assert _status(_env("04/01/26"), "Effective 4/1/26") == ON_CITED_PAGE
    assert _status(_env("4/1/26"), "Effective 04/01/26") == ON_CITED_PAGE
    assert _status(_env("04/01/2026"), "Effective 4/1/26") == ON_CITED_PAGE


@pytest.mark.parametrize("page", [
    "Aug 1, 2020   Page 18 of 30   Printed 2022",        # the month, the day and the year scattered
    "Rate class 18\nAugust coverage term\nRenewal 2022",  # the same, in words
    "Effective Aug 18, 2021",                             # another year
    "Effective Aug 19, 2022",                             # another day
    "Effective Aug 1, 2022",                              # a day that is the start of 18
    "Effective Sep 18, 2022",                             # another month
    "Effective 18 2022 Aug",                              # the pieces out of order
    "Effective Aug 182022",                               # day and year run into one figure
])
def test_a_date_with_its_month_as_a_word_is_found_only_as_one_phrase(page):
    assert _status(_env("08/18/2022"), page) == NOT_PRINTED


def test_a_two_digit_year_date_invented_is_not_printed():
    assert _status(_env("04/01/26"), "Effective 4/1/27 to 4/1/28") == NOT_PRINTED
    assert _status(_env("04/01/26"), "Effective 4/11/26") == NOT_PRINTED


def test_a_month_date_is_never_matched_as_words_apart():
    """Even handed to the exact matcher (the audit's), the month-name form is one phrase."""
    form = MonthDate(8, 18, "2022")
    assert ground(form, [1], {1: "Aug 1, 2020 Page 18 Printed 2022"}).status == NOT_PRINTED
    assert ground(form, [1], {1: "Policy Period Aug. 18, 2022"}).status == ON_CITED_PAGE
    assert str(form) == "August 18, 2022"


def test_raw_stays_the_first_form_and_a_nameless_month_gets_no_word_form():
    assert printed_forms(_env("04/01/26"))[0] == "04/01/26"
    assert not any(isinstance(form, MonthDate) for form in printed_forms(_env("13/04/2026")))


# --------------------------------------------------------------------------
# c) Money: only the "$" and the thousands commas are ignored
# --------------------------------------------------------------------------

@pytest.mark.parametrize(("raw", "page"), [
    ("$500", "| Deductible ($) |\n| 500 |"),
    ("$500", "Deductible 500"),
    ("1,000", "Deductible 1000"),
    ("$1,250,000", "Limit 1250000"),
    ("1000", "Deductible 1,000"),
    ("$1,000", "Deductible 1,000"),
])
def test_an_amount_is_the_same_whole_number_printed_bare(raw, page):
    assert ground_tolerant(raw, [1], {1: page}).status == ON_CITED_PAGE


@pytest.mark.parametrize(("raw", "page"), [
    ("$500", "Limit 1500   Aggregate 5000"),     # never a piece of a longer number
    ("$500", "Class code 0500"),                 # a code led by a 0 is not 500
    ("$500", "Deductible 500.50"),               # cents are part of the amount
    ("$500.00", "Deductible 500"),               # written with cents: only an amount printed as one
    ("$2,019.00", "Year 2019"),                  # an amount with cents is never a year
    ("$1,000,000", "Each Occurrence $1M"),       # "$1M" is not looked for as 1,000,000
    ("$1M", "Each Occurrence 1,000,000"),
    ("$1,500", "Limit 15000"),
])
def test_an_invented_amount_is_still_not_printed(raw, page):
    assert ground_tolerant(raw, [1], {1: page}).status == NOT_PRINTED


# --------------------------------------------------------------------------
# e) A rate is compared at the decimals it is written with
# --------------------------------------------------------------------------

@pytest.mark.parametrize(("raw", "page", "expected"), [
    (".0749", "Rate .0710", NOT_PRINTED),
    ("0.0749", "Rate 0.0710", NOT_PRINTED),
    (".0749", "Rate .0749", ON_CITED_PAGE),
    (".9400", "Rate .94", ON_CITED_PAGE),
    (".9400", "Rate 0.94", ON_CITED_PAGE),
    ("0.0710", "Rate .0710", ON_CITED_PAGE),
    ("$7,579.67", "TOTAL 7579.67", ON_CITED_PAGE),
    ("$7,579.67", "TOTAL 7,579.76", NOT_PRINTED),
])
def test_a_rate_is_compared_at_its_written_precision(raw, page, expected):
    assert ground_tolerant(raw, [1], {1: page}).status == expected
    assert ground(raw, [1], {1: page}).status == expected


# --------------------------------------------------------------------------
# d) A page MinerU read in part, a region left as a picture
# --------------------------------------------------------------------------

@pytest.fixture
def picture_rule(monkeypatch):
    """The picture rule switched on with a limit for these tests: it ships off (``PICTURE_PAGE_MAX_WORDS`` None)
    until the limit is measured on real pages (code review of cb874b8, 2026-12-04)."""
    import common.grounding

    monkeypatch.setattr(common.grounding, "PICTURE_PAGE_MAX_WORDS", 50)


def _vehicles(vin: str, page: int = 1) -> dict:
    return {"vehicles": [{"vehicle_id": "veh_1", "vin": {"raw": vin, "parsed": vin, "page_ref": [page]},
                          "year": {"raw": "2019", "parsed": "2019", "page_ref": [page]}}]}


def test_a_value_in_a_picture_region_is_kept_and_flagged(picture_rule):
    page = "SCHEDULE OF COVERED AUTOS\n![](images/sched.jpg)"
    held = hold_to_printed(_vehicles("1HGCM82633A004352"), {}, {1: page}, lob="gl")
    assert held.extraction["vehicles"][0]["vin"]["raw"] == "1HGCM82633A004352"      # the row stays
    assert held.flags == [f"vehicles[0].vin:{IMAGE_REGION_FLAG}", f"vehicles[0].year:{IMAGE_REGION_FLAG}"]
    assert held.record["image_region"] == 2 and held.record["not_printed"] == []
    assert held.record["checked"] == 0 and held.record["unchecked"] == 2               # not in the invented rate


def test_without_a_picture_an_invented_value_is_still_removed():
    page = "SCHEDULE OF COVERED AUTOS\nVeh 1 2019 Honda Civic"
    held = hold_to_printed(_vehicles("1HGCM82633A004352"), {}, {1: page}, lob="gl")
    assert held.extraction["vehicles"][0]["vin"] is None
    assert held.flags == [f"vehicles[0].vin:{REMOVED_FLAG}"]
    assert held.record["image_region"] == 0


def test_a_picture_on_a_page_the_value_does_not_cite_keeps_nothing():
    pages = {1: "SCHEDULE OF COVERED AUTOS\nVeh 1 2019 Honda Civic", 2: "Endorsement\n![](images/logo.jpg)"}
    held = hold_to_printed(_vehicles("1HGCM82633A004352"), {}, pages, lob="gl")
    assert held.extraction["vehicles"][0]["vin"] is None
    assert f"vehicles[0].vin:{REMOVED_FLAG}" in held.flags


def test_the_review_g3_answer_keeps_every_printed_value(picture_rule):
    page = ("POLICY DECLARATIONS\nPolicy Period: From April 1, 2026 To April 1, 2027\n"
            "<table><tr><td>Form</td><td>Title</td></tr><tr><td>CG 20 10 04 13</td>"
            "<td>Additional Insured - Owners, Lessees Or</td></tr>"
            "<tr><td></td><td>Contractors - Scheduled Person Or Organiza-\ntion</td></tr></table>\n![](images/sched.jpg)")
    answer = {
        "policy": {"effective_date": _env("04/01/2026")},
        "forms_and_endorsements": [{"form_number": {"raw": "CG 20 10 04 13", "parsed": "CG 20 10", "page_ref": [1]},
                                    "title": _env(TITLE), "edition_date": _env("04/13")}],
        "vehicles": _vehicles("1HGCM82633A004352")["vehicles"],
    }
    held = hold_to_printed(answer, {}, {1: page}, lob="gl")
    assert held.record["not_printed"] == []
    assert held.extraction["policy"]["effective_date"]["raw"] == "04/01/2026"
    assert held.extraction["forms_and_endorsements"][0]["title"]["raw"] == TITLE
    assert held.flags == [f"vehicles[0].vin:{IMAGE_REGION_FLAG}", f"vehicles[0].year:{IMAGE_REGION_FLAG}"]


def test_the_review_g4_inventions_are_still_removed():
    page = "VEHICLE SCHEDULE 2019 Honda Civic VIN 1HGCM82633A0O4352\nFORMS: CG 20 1O 04 13 (scan smudge) Edition 04/13"
    answer = {"vehicles": _vehicles("1HGCM82633A004357")["vehicles"],
              "forms_and_endorsements": [{"form_number": _env("CG 20 18"), "edition_date": _env("04/13"),
                                          "title": None}]}
    held = hold_to_printed(answer, {}, {1: page}, lob="gl")
    assert held.extraction["vehicles"][0]["vin"] is None
    assert held.extraction["forms_and_endorsements"] == []
    assert held.flags == ["vehicles[0].vin:not_printed_removed", "forms_and_endorsements[#0].form_number:not_printed_removed"]


def test_a_page_that_is_only_a_picture_is_an_unread_page():
    """Its image reference is not text: the value is unverified on an unread page, as before for an empty page."""
    found = ground_tolerant("1HGCM82633A004352", [1], {1: "![](images/page.jpg)", 2: "Other page"})
    assert found.status == UNCHECKED and found.unread == (1,)
